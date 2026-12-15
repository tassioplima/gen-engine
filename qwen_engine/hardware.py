"""Hardware detection and VRAM/RAM budgeting tailored for NVIDIA + Ryzen systems."""
from __future__ import annotations

import ctypes
import json
import os
import platform
import shutil
import subprocess
import winreg
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Optional


@dataclass
class GPUInfo:
    name: str
    compute_cap: str
    vram_total_mb: int
    vram_free_mb: int
    power_limit_w: float
    temp_c: int
    driver_version: str
    pcie_gen: str
    pcie_width: str

    @property
    def vram_total_gb(self) -> float:
        return round(self.vram_total_mb / 1024.0, 2)

    @property
    def vram_free_gb(self) -> float:
        return round(self.vram_free_mb / 1024.0, 2)

    @property
    def usable_vram_gb(self) -> float:
        # Leave ~1.1 GB headroom for Windows DWM + CUDA context overhead
        return round(max(0.0, (self.vram_total_mb - 1150) / 1024.0), 2)

    @property
    def supports_flash_attn(self) -> bool:
        try:
            major = int(self.compute_cap.split(".")[0])
            return major >= 7
        except Exception:
            return False


@dataclass
class CPUInfo:
    name: str
    physical_cores: int
    logical_cores: int
    base_mhz: int


@dataclass
class SystemProfile:
    os_name: str
    arch: str
    cpu: CPUInfo
    ram_total_gb: float
    ram_free_gb: float
    disk_free_gb: float
    gpu: Optional[GPUInfo]

    def to_dict(self) -> dict:
        return asdict(self)

    def recommended_cpu_threads(self) -> int:
        # For LLM inference on Zen 3 / x86, physical cores usually beat SMT logical threads
        # because memory bandwidth saturates before SMT helps.
        return max(1, self.cpu.physical_cores)


class _MEMORYSTATUSEX(ctypes.Structure):
    _fields_ = [
        ("dwLength", ctypes.c_ulong),
        ("dwMemoryLoad", ctypes.c_ulong),
        ("ullTotalPhys", ctypes.c_ulonglong),
        ("ullAvailPhys", ctypes.c_ulonglong),
        ("ullTotalPageFile", ctypes.c_ulonglong),
        ("ullAvailPageFile", ctypes.c_ulonglong),
        ("ullTotalVirtual", ctypes.c_ulonglong),
        ("ullAvailVirtual", ctypes.c_ulonglong),
        ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
    ]


def _detect_ram() -> tuple[float, float]:
    m = _MEMORYSTATUSEX()
    m.dwLength = ctypes.sizeof(m)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
    return round(m.ullTotalPhys / (1024**3), 2), round(m.ullAvailPhys / (1024**3), 2)


def _detect_cpu() -> CPUInfo:
    name = platform.processor() or "Unknown CPU"
    mhz = 0
    try:
        with winreg.OpenKey(
            winreg.HKEY_LOCAL_MACHINE,
            r"HARDWARE\DESCRIPTION\System\CentralProcessor\0",
        ) as key:
            name = str(winreg.QueryValueEx(key, "ProcessorNameString")[0]).strip()
            mhz = int(winreg.QueryValueEx(key, "~MHz")[0])
    except Exception:
        pass

    logical = os.cpu_count() or 4
    # Heuristic for SMT/HT on Windows when WMI is restricted
    physical = logical // 2 if logical >= 8 else logical
    if "12-Core" in name:
        physical = 12
    elif "16-Core" in name:
        physical = 16
    elif "8-Core" in name:
        physical = 8
    elif "6-Core" in name:
        physical = 6
    return CPUInfo(name=name, physical_cores=physical, logical_cores=logical, base_mhz=mhz)


def detect_gpu() -> Optional[GPUInfo]:
    if not shutil.which("nvidia-smi"):
        return None
    try:
        cmd = [
            "nvidia-smi",
            "--query-gpu=name,compute_cap,memory.total,memory.free,power.limit,temperature.gpu,driver_version,pcie.link.gen.max,pcie.link.width.max",
            "--format=csv,noheader,nounits",
        ]
        out = subprocess.check_output(cmd, text=True, stderr=subprocess.DEVNULL, timeout=10).strip()
        if not out:
            return None
        line = out.splitlines()[0]
        parts = [p.strip() for p in line.split(",")]
        return GPUInfo(
            name=parts[0],
            compute_cap=parts[1],
            vram_total_mb=int(float(parts[2])),
            vram_free_mb=int(float(parts[3])),
            power_limit_w=float(parts[4]),
            temp_c=int(float(parts[5])),
            driver_version=parts[6],
            pcie_gen=parts[7],
            pcie_width=parts[8],
        )
    except Exception:
        return None


def detect_system(workdir: Optional[Path] = None) -> SystemProfile:
    ram_total, ram_free = _detect_ram()
    cpu = _detect_cpu()
    gpu = detect_gpu()
    target = str(workdir or Path.cwd())
    disk_free = round(shutil.disk_usage(target).free / (1024**3), 1)
    return SystemProfile(
        os_name=platform.platform(),
        arch=platform.machine(),
        cpu=cpu,
        ram_total_gb=ram_total,
        ram_free_gb=ram_free,
        disk_free_gb=disk_free,
        gpu=gpu,
    )


def classify_model_fit(size_gb: float, sys_prof: SystemProfile) -> dict:
    """Estimate how a GGUF file of `size_gb` fits on this hardware."""
    if not sys_prof.gpu:
        if size_gb <= sys_prof.ram_free_gb * 0.85:
            return {
                "tier": "CPU_ONLY",
                "label": "CPU + RAM",
                "recommended_ngl": 0,
                "kv_cache": "q8_0",
                "est_tok_s": "5-18 tok/s",
            }
        return {
            "tier": "TOO_LARGE",
            "label": "Grande demais para a RAM",
            "recommended_ngl": 0,
            "kv_cache": "q4_0",
            "est_tok_s": "<2 tok/s",
        }

    usable_vram = sys_prof.gpu.usable_vram_gb
    # Reserve ~1.2-2.0 GB for KV cache + compute buffer at 8k-16k context
    if size_gb <= usable_vram - 1.6:
        # RTX 4070 SUPER has ~504 GB/s bandwidth; decode tok/s ~= (0.75 * 504) / size_gb
        est = max(15, int(round(375.0 / max(size_gb, 0.8))))
        return {
            "tier": "FULL_VRAM_FAST",
            "label": "100% VRAM (Ultra Rapido + Contexto Longo)",
            "recommended_ngl": 999,
            "kv_cache": "q8_0",
            "est_tok_s": f"~{int(est*0.85)}-{est} tok/s",
        }
    if size_gb <= usable_vram - 0.5:
        est = max(15, int(round(360.0 / max(size_gb, 1.0))))
        return {
            "tier": "FULL_VRAM_TIGHT",
            "label": "100% VRAM (KV q8_0/q4_0 + Flash Attn)",
            "recommended_ngl": 999,
            "kv_cache": "q4_0",
            "est_tok_s": f"~{int(est*0.8)}-{est} tok/s",
        }
    if size_gb <= usable_vram + sys_prof.ram_total_gb * 0.65:
        gpu_ratio = min(0.85, (usable_vram - 1.2) / max(size_gb, 1.0))
        return {
            "tier": "HYBRID_GPU_CPU",
            "label": f"Hibrido GPU+CPU (~{int(gpu_ratio*100)}% GPU)",
            "recommended_ngl": -1,  # auto-tuned
            "kv_cache": "q8_0",
            "est_tok_s": "~8-25 tok/s",
        }
    return {
        "tier": "TOO_LARGE",
        "label": "Excede VRAM + RAM confortavel",
        "recommended_ngl": 0,
        "kv_cache": "q4_0",
        "est_tok_s": "<3 tok/s",
    }


def save_hardware_profile(path: Path, profile: SystemProfile) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(profile.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8")
