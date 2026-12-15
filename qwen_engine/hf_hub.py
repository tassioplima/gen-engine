"""Hugging Face Hub client: search, hardware-aware recommendations, and resumable GGUF downloads."""
from __future__ import annotations

import json
import os
import time
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Optional

from .hardware import SystemProfile, classify_model_fit

HF_API = "https://huggingface.co/api"
HF_BASE = "https://huggingface.co"

# Curated high-ROI Qwen models on Hugging Face (public, no gated token required)
CURATED_CATALOG = [
    {
        "id": "qwen3-8b",
        "repo": "unsloth/Qwen3-8B-GGUF",
        "preferred_quant": "Q4_K_M",
        "approx_gb": 5.0,
        "use_case": "Uso geral + raciocinio (/think). Melhor equilibrio velocidade/qualidade na 4070 SUPER.",
        "roi_score": 9.6,
    },
    {
        "id": "qwen2.5-coder-7b",
        "repo": "Qwen/Qwen2.5-Coder-7B-Instruct-GGUF",
        "preferred_quant": "Q5_K_M",
        "approx_gb": 5.4,
        "use_case": "Programacao ultrarrapida (~70+ tok/s 100% VRAM) com folga para contexto longo.",
        "roi_score": 9.5,
    },
    {
        "id": "qwen3-14b",
        "repo": "unsloth/Qwen3-14B-GGUF",
        "preferred_quant": "Q4_K_M",
        "approx_gb": 9.0,
        "use_case": "Maxima inteligencia 100% na VRAM (12 GB) usando Flash Attention + KV q8_0/q4_0.",
        "roi_score": 9.7,
    },
    {
        "id": "qwen2.5-coder-14b",
        "repo": "Qwen/Qwen2.5-Coder-14B-Instruct-GGUF",
        "preferred_quant": "Q4_K_M",
        "approx_gb": 9.0,
        "use_case": "Codigo nivel senior 100% na VRAM da 4070 SUPER (~40-45 tok/s).",
        "roi_score": 9.4,
    },
    {
        "id": "qwen3-30b-a3b",
        "repo": "unsloth/Qwen3-30B-A3B-GGUF",
        "preferred_quant": "Q4_K_M",
        "approx_gb": 18.6,
        "use_case": "MoE 30B (so 3B ativos/token!). Roda hibrido GPU+Ryzen 5900X muito mais rapido que denso 27B.",
        "roi_score": 9.3,
    },
    {
        "id": "qwen2.5-3b",
        "repo": "Qwen/Qwen2.5-3B-Instruct-GGUF",
        "preferred_quant": "Q4_K_M",
        "approx_gb": 2.1,
        "use_case": "Latencia instantanea (>140 tok/s) e otimo como modelo draft para Speculative Decoding.",
        "roi_score": 8.8,
    },
    {
        "id": "deepseek-r1-14b",
        "repo": "bartowski/DeepSeek-R1-Distill-Qwen-14B-GGUF",
        "preferred_quant": "Q4_K_M",
        "approx_gb": 9.0,
        "use_case": "DeepSeek R1 raciocinio forte 100% na VRAM (12 GB) com Flash Attention + KV q8_0/q4_0.",
        "roi_score": 9.5,
    },
    {
        "id": "deepseek-r1-7b",
        "repo": "bartowski/DeepSeek-R1-Distill-Qwen-7B-GGUF",
        "preferred_quant": "Q5_K_M",
        "approx_gb": 5.4,
        "use_case": "DeepSeek R1 ultrarrapido (~65+ tok/s) com bastante VRAM livre para contexto longo.",
        "roi_score": 9.2,
    },
    {
        "id": "deepseek-coder-v2-lite",
        "repo": "bartowski/DeepSeek-Coder-V2-Lite-Instruct-GGUF",
        "preferred_quant": "Q4_K_M",
        "approx_gb": 9.6,
        "use_case": "DeepSeek MoE 16B (so 2.4B ativos/token!). Codigo muito rapido 100% na VRAM com KV q4_0.",
        "roi_score": 9.4,
    },
]


def _hf_headers() -> dict[str, str]:
    headers = {"User-Agent": "qwen-engine/0.1"}
    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if token:
        headers["Authorization"] = f"Bearer {token}"
    return headers


def _get_json(url: str) -> any:
    req = urllib.request.Request(url, headers=_hf_headers())
    with urllib.request.urlopen(req, timeout=30) as resp:
        return json.loads(resp.read().decode("utf-8"))


def search_gguf_repos(query: str, limit: int = 10) -> list[dict]:
    """Search Hugging Face Hub for GGUF repositories."""
    q = urllib.parse.quote(query)
    url = f"{HF_API}/models?search={q}&filter=gguf&sort=downloads&direction=-1&limit={limit}"
    data = _get_json(url)
    results = []
    for item in data:
        results.append(
            {
                "repo": item.get("id", ""),
                "downloads": item.get("downloads", 0),
                "likes": item.get("likes", 0),
                "gated": bool(item.get("gated", False)),
            }
        )
    return results


def list_repo_ggufs(repo_id: str, sys_prof: SystemProfile) -> list[dict]:
    """List all .gguf files in a Hugging Face repo with sizes and hardware fit."""
    url = f"{HF_API}/models/{repo_id}/tree/main"
    entries = _get_json(url)
    files = []
    for e in entries:
        path = e.get("path", "")
        if not path.lower().endswith(".gguf"):
            continue
        # Skip mmproj vision projectors from main model list unless explicitly requested
        if "mmproj" in path.lower():
            continue
        size_bytes = e.get("lfs", {}).get("size") or e.get("size") or 0
        size_gb = round(size_bytes / (1024**3), 2)
        fit = classify_model_fit(size_gb, sys_prof)
        files.append(
            {
                "filename": path,
                "size_bytes": size_bytes,
                "size_gb": size_gb,
                "fit": fit,
            }
        )
    files.sort(key=lambda x: x["size_gb"])
    return files


def pick_best_quant(files: list[dict], sys_prof: SystemProfile, preferred_quant: Optional[str] = None) -> Optional[dict]:
    """Pick the highest-ROI GGUF file that fits best on the user's hardware."""
    if not files:
        return None
    if preferred_quant:
        pq = preferred_quant.lower()
        for f in files:
            if pq in f["filename"].lower():
                return f

    # Prefer the largest file that still fits 100% in VRAM cleanly (best quality at max speed)
    full_fast = [f for f in files if f["fit"]["tier"] == "FULL_VRAM_FAST"]
    if full_fast:
        # Prefer Q4_K_M / Q5_K_M / Q6_K / Q8_0 over exotic quants if available
        for tag in ("q6_k", "q5_k_m", "q4_k_m", "ud-q4_k_xl", "q8_0"):
            matches = [f for f in full_fast if tag in f["filename"].lower()]
            if matches:
                return matches[-1]
        return full_fast[-1]

    full_tight = [f for f in files if f["fit"]["tier"] == "FULL_VRAM_TIGHT"]
    if full_tight:
        for tag in ("q4_k_m", "iq4_xs", "q4_k_s", "q3_k_m"):
            matches = [f for f in full_tight if tag in f["filename"].lower()]
            if matches:
                return matches[0]
        return full_tight[0]

    hybrid = [f for f in files if f["fit"]["tier"] == "HYBRID_GPU_CPU"]
    if hybrid:
        for tag in ("q4_k_m", "iq4_xs", "q3_k_m"):
            matches = [f for f in hybrid if tag in f["filename"].lower()]
            if matches:
                return matches[0]
        return hybrid[0]

    return files[0]


def get_recommendations(sys_prof: SystemProfile) -> list[dict]:
    """Return hardware-scored recommendations for the user's PC."""
    recs = []
    for item in CURATED_CATALOG:
        fit = classify_model_fit(item["approx_gb"], sys_prof)
        recs.append({**item, "fit": fit})
    recs.sort(key=lambda r: (r["fit"]["tier"] != "TOO_LARGE", r["roi_score"]), reverse=True)
    return recs


def download_gguf(
    repo_id: str,
    dest_dir: Path,
    sys_prof: SystemProfile,
    filename: Optional[str] = None,
    preferred_quant: Optional[str] = None,
) -> Path:
    """Download a GGUF file from Hugging Face Hub with HTTP Range resume."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    files = list_repo_ggufs(repo_id, sys_prof)
    if not files:
        raise RuntimeError(f"Nenhum arquivo .gguf encontrado em '{repo_id}'.")

    chosen = None
    if filename:
        for f in files:
            if f["filename"].lower() == filename.lower() or filename.lower() in f["filename"].lower():
                chosen = f
                break
        if not chosen:
            avail = ", ".join(f["filename"] for f in files[:10])
            raise RuntimeError(f"Arquivo '{filename}' nao encontrado em {repo_id}. Disponiveis: {avail}")
    else:
        chosen = pick_best_quant(files, sys_prof, preferred_quant=preferred_quant)

    assert chosen is not None
    fname = chosen["filename"]
    expected_bytes = chosen["size_bytes"]
    local_name = f"{repo_id.replace('/', '__')}__{Path(fname).name}"
    dest = dest_dir / local_name
    part = dest_dir / (local_name + ".part")

    if dest.exists() and (expected_bytes == 0 or dest.stat().st_size == expected_bytes):
        print(f"Modelo ja existe localmente: {dest}")
        return dest

    existing = part.stat().st_size if part.exists() else 0
    url = f"{HF_BASE}/{repo_id}/resolve/main/{urllib.parse.quote(fname)}"
    headers = _hf_headers()
    if existing > 0:
        headers["Range"] = f"bytes={existing}-"
        print(f"Retomando download de {fname} a partir de {existing/1024**2:.1f} MB...")
    else:
        print(f"Baixando {repo_id} / {fname} ({chosen['size_gb']} GB)...")
        print(f"  Encaixe no seu hardware: {chosen['fit']['label']} | Est: {chosen['fit']['est_tok_s']}")

    req = urllib.request.Request(url, headers=headers)
    t0 = time.time()
    downloaded_session = 0
    with urllib.request.urlopen(req, timeout=120) as resp:
        status = getattr(resp, "status", 200)
        mode = "ab" if (existing > 0 and status == 206) else "wb"
        if mode == "wb":
            existing = 0
        total = expected_bytes or (existing + int(resp.headers.get("Content-Length", "0") or 0))
        chunk_size = 4 * 1024 * 1024
        with open(part, mode) as out:
            while True:
                chunk = resp.read(chunk_size)
                if not chunk:
                    break
                out.write(chunk)
                downloaded_session += len(chunk)
                done = existing + downloaded_session
                elapsed = max(time.time() - t0, 0.001)
                speed = (downloaded_session / 1024**2) / elapsed
                if total > 0:
                    pct = done * 100.0 / total
                    print(
                        f"\r  {done/1024**3:.2f}/{total/1024**3:.2f} GB ({pct:.1f}%) | {speed:.1f} MB/s",
                        end="",
                        flush=True,
                    )
        print()

    part.replace(dest)
    print(f"Download concluido: {dest}")
    return dest
