"""Lightweight pure-Python GGUF header reader (zero external dependencies)."""
from __future__ import annotations

import struct
from pathlib import Path
from typing import Any

GGUF_MAGIC = b"GGUF"

# GGUF value types
_TYPE_UINT8 = 0
_TYPE_INT8 = 1
_TYPE_UINT16 = 2
_TYPE_INT16 = 3
_TYPE_UINT32 = 4
_TYPE_INT32 = 5
_TYPE_FLOAT32 = 6
_TYPE_BOOL = 7
_TYPE_STRING = 8
_TYPE_ARRAY = 9
_TYPE_UINT64 = 10
_TYPE_INT64 = 11
_TYPE_FLOAT64 = 12

_SCALAR_FORMATS = {
    _TYPE_UINT8: "<B",
    _TYPE_INT8: "<b",
    _TYPE_UINT16: "<H",
    _TYPE_INT16: "<h",
    _TYPE_UINT32: "<I",
    _TYPE_INT32: "<i",
    _TYPE_FLOAT32: "<f",
    _TYPE_BOOL: "<?",
    _TYPE_UINT64: "<Q",
    _TYPE_INT64: "<q",
    _TYPE_FLOAT64: "<d",
}


def _read_string(f) -> str:
    (length,) = struct.unpack("<Q", f.read(8))
    if length > 10_000_000:
        raise ValueError("Invalid GGUF string length")
    return f.read(length).decode("utf-8", errors="replace")


def _skip_or_read_value(f, vtype: int, keep: bool = True) -> Any:
    if vtype in _SCALAR_FORMATS:
        fmt = _SCALAR_FORMATS[vtype]
        val = struct.unpack(fmt, f.read(struct.calcsize(fmt)))[0]
        return val if keep else None
    if vtype == _TYPE_STRING:
        if keep:
            return _read_string(f)
        (length,) = struct.unpack("<Q", f.read(8))
        f.seek(length, 1)
        return None
    if vtype == _TYPE_ARRAY:
        elem_type, count = struct.unpack("<IQ", f.read(12))
        if elem_type in _SCALAR_FORMATS:
            elem_size = struct.calcsize(_SCALAR_FORMATS[elem_type])
            f.seek(elem_size * count, 1)
            return f"<array[{count}]>" if keep else None
        for _ in range(count):
            _skip_or_read_value(f, elem_type, keep=False)
        return f"<array[{count}]>" if keep else None
    raise ValueError(f"Unsupported GGUF type: {vtype}")


def read_gguf_metadata(path: Path) -> dict[str, Any]:
    """Read key architectural metadata from a GGUF file quickly."""
    wanted_suffixes = (
        "general.architecture",
        "general.name",
        "general.size_label",
        "general.file_type",
        ".block_count",
        ".context_length",
        ".embedding_length",
        ".attention.head_count",
        ".attention.head_count_kv",
        ".expert_count",
        ".expert_used_count",
    )
    meta: dict[str, Any] = {
        "file": path.name,
        "path": str(path),
        "size_gb": round(path.stat().st_size / (1024**3), 2),
    }
    try:
        with open(path, "rb") as f:
            magic = f.read(4)
            if magic != GGUF_MAGIC:
                return meta
            version, tensor_count, kv_count = struct.unpack("<IQQ", f.read(20))
            meta["gguf_version"] = version
            meta["tensor_count"] = tensor_count
            for _ in range(kv_count):
                key = _read_string(f)
                (vtype,) = struct.unpack("<I", f.read(4))
                keep = any(key == s or key.endswith(s) for s in wanted_suffixes)
                val = _skip_or_read_value(f, vtype, keep=keep)
                if keep:
                    meta[key] = val
    except Exception as exc:
        meta["parse_error"] = str(exc)

    arch = meta.get("general.architecture", "")
    meta["architecture"] = arch
    meta["layers"] = meta.get(f"{arch}.block_count")
    meta["context_length"] = meta.get(f"{arch}.context_length")
    meta["experts"] = meta.get(f"{arch}.expert_count")
    return meta
