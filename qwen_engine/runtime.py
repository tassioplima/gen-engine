"""Manages the standalone llama.cpp CUDA runtime (100% independent of Ollama)."""
from __future__ import annotations

import json
import shutil
import urllib.request
import zipfile
from pathlib import Path
from typing import Optional

GITHUB_RELEASES_API = "https://api.github.com/repos/ggml-org/llama.cpp/releases?per_page=10"


def get_bin_dir(root: Path) -> Path:
    return root / "bin"


def find_exe(root: Path, name: str) -> Optional[Path]:
    bin_dir = get_bin_dir(root)
    direct = bin_dir / name
    if direct.exists():
        return direct
    for p in bin_dir.rglob(name):
        return p
    return None


def _http_get_json(url: str) -> dict:
    req = urllib.request.Request(url, headers={"User-Agent": "qwen-engine/0.1"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _download_file(url: str, dest: Path, label: str = "") -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(url, headers={"User-Agent": "qwen-engine/0.1"})
    with urllib.request.urlopen(req, timeout=120) as resp:
        total = int(resp.headers.get("Content-Length", "0") or 0)
        downloaded = 0
        chunk_size = 1024 * 1024
        with open(dest, "wb") as f:
            while True:
                chunk = resp.read(chunk_size)
                if not chunk:
                    break
                f.write(chunk)
                downloaded += len(chunk)
                if total > 0:
                    pct = downloaded * 100.0 / total
                    print(
                        f"\r  Baixando {label or dest.name}: {downloaded/1024**2:.1f}/{total/1024**2:.1f} MB ({pct:.1f}%)",
                        end="",
                        flush=True,
                    )
        print()


def _select_cuda_assets(assets: list[dict]) -> tuple[dict, Optional[dict]]:
    """Pick the best Windows x64 CUDA llama.cpp binary + matching cudart zip."""
    # Prefer CUDA 13.5 (native match for modern RTX 40/50 drivers) then CUDA 12.4
    preferred_tags = ["cuda-13.5", "cuda-13.", "cuda-12.4", "cuda-12."]
    bin_asset = None
    cudart_asset = None

    for tag in preferred_tags:
        for a in assets:
            n = a["name"].lower()
            if n.endswith(".zip") and "win" in n and tag in n and "x64" in n:
                if n.startswith("cudart-"):
                    cudart_asset = cudart_asset or a
                elif "llama-" in n and "bin-win" in n:
                    bin_asset = bin_asset or a
        if bin_asset:
            break

    if not bin_asset:
        raise RuntimeError("Nao foi possivel encontrar o release Windows x64 CUDA do llama.cpp.")
    return bin_asset, cudart_asset


def install_llama_cpp_cuda(root: Path, force: bool = False) -> dict:
    """Download and extract official llama.cpp CUDA binaries + cudart DLLs."""
    bin_dir = get_bin_dir(root)
    version_file = bin_dir / "version.json"

    if not force and find_exe(root, "llama-bench.exe") and find_exe(root, "llama-server.exe"):
        if version_file.exists():
            return json.loads(version_file.read_text(encoding="utf-8"))
        return {"status": "already_installed", "bin_dir": str(bin_dir)}

    print("Consultando ultima release CUDA do llama.cpp no GitHub...")
    releases = _http_get_json(GITHUB_RELEASES_API)
    rel = None
    bin_asset = None
    cudart_asset = None
    for candidate in releases:
        try:
            bin_asset, cudart_asset = _select_cuda_assets(candidate.get("assets", []))
            rel = candidate
            break
        except RuntimeError:
            continue
    if not rel or not bin_asset:
        raise RuntimeError("Nenhuma release recente do llama.cpp contem binarios Windows x64 CUDA.")
    tag = rel["tag_name"]

    tmp_dir = root / ".tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)

    if bin_dir.exists() and force:
        shutil.rmtree(bin_dir)
    bin_dir.mkdir(parents=True, exist_ok=True)

    bin_zip = tmp_dir / bin_asset["name"]
    _download_file(bin_asset["browser_download_url"], bin_zip, bin_asset["name"])
    print(f"  Extraindo {bin_asset['name']}...")
    with zipfile.ZipFile(bin_zip, "r") as zf:
        zf.extractall(bin_dir)

    if cudart_asset:
        cudart_zip = tmp_dir / cudart_asset["name"]
        _download_file(cudart_asset["browser_download_url"], cudart_zip, cudart_asset["name"])
        print(f"  Extraindo {cudart_asset['name']}...")
        with zipfile.ZipFile(cudart_zip, "r") as zf:
            zf.extractall(bin_dir)

    # Clean temp zips
    shutil.rmtree(tmp_dir, ignore_errors=True)

    info = {
        "tag": tag,
        "bin_asset": bin_asset["name"],
        "cudart_asset": cudart_asset["name"] if cudart_asset else None,
        "bin_dir": str(bin_dir),
    }
    version_file.write_text(json.dumps(info, indent=2), encoding="utf-8")
    return info
