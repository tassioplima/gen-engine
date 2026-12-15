"""Hardware-aware auto-tuner and benchmark suite using llama-bench.exe."""
from __future__ import annotations

import datetime
import json
import subprocess
from pathlib import Path
from typing import Optional

from .gguf_meta import read_gguf_metadata
from .hardware import SystemProfile, classify_model_fit, detect_gpu
from .runtime import find_exe


def _run_llama_bench(
    bench_exe: Path,
    model_path: Path,
    ngl: int,
    threads: int,
    flash_attn: int,
    batch_size: int,
    ubatch_size: int,
    ctk: str,
    ctv: str,
    pp: int = 512,
    tg: int = 128,
    reps: int = 2,
) -> Optional[dict]:
    cmd = [
        str(bench_exe),
        "-m",
        str(model_path),
        "-ngl",
        str(ngl),
        "-t",
        str(threads),
        "-fa",
        str(flash_attn),
        "-b",
        str(batch_size),
        "-ub",
        str(ubatch_size),
        "-ctk",
        ctk,
        "-ctv",
        ctv,
        "-p",
        str(pp),
        "-n",
        str(tg),
        "-r",
        str(reps),
        "-o",
        "json",
    ]
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=240,
            cwd=str(bench_exe.parent),
        )
    except subprocess.TimeoutExpired:
        return None

    if proc.returncode != 0:
        return None

    # llama-bench outputs a JSON array on stdout
    stdout = proc.stdout.strip()
    start = stdout.find("[")
    end = stdout.rfind("]")
    if start == -1 or end == -1:
        return None

    try:
        rows = json.loads(stdout[start : end + 1])
    except json.JSONDecodeError:
        return None

    pp_ts = 0.0
    tg_ts = 0.0
    for row in rows:
        if row.get("n_prompt", 0) > 0 and row.get("n_gen", 0) == 0:
            pp_ts = float(row.get("avg_ts", 0.0))
        elif row.get("n_gen", 0) > 0 and row.get("n_prompt", 0) == 0:
            tg_ts = float(row.get("avg_ts", 0.0))

    gpu_now = detect_gpu()
    return {
        "ngl": ngl,
        "threads": threads,
        "flash_attn": flash_attn,
        "batch_size": batch_size,
        "ubatch_size": ubatch_size,
        "ctk": ctk,
        "ctv": ctv,
        "pp_tok_s": round(pp_ts, 2),
        "tg_tok_s": round(tg_ts, 2),
        "gpu_temp_c": gpu_now.temp_c if gpu_now else None,
        "vram_free_mb": gpu_now.vram_free_mb if gpu_now else None,
    }


def _find_max_ngl(bench_exe: Path, model_path: Path, total_layers: int, threads: int) -> int:
    """Binary search maximum GPU layers that run without CUDA OOM."""
    lo, hi = 0, total_layers + 1
    best = 0
    while lo <= hi:
        mid = (lo + hi) // 2
        res = _run_llama_bench(
            bench_exe,
            model_path,
            ngl=mid,
            threads=threads,
            flash_attn=1,
            batch_size=512,
            ubatch_size=512,
            ctk="q8_0",
            ctv="q8_0",
            pp=64,
            tg=16,
            reps=1,
        )
        if res and res["tg_tok_s"] > 0:
            best = mid
            lo = mid + 1
        else:
            hi = mid - 1
    return best


def tune_model(root: Path, model_path: Path, sys_prof: SystemProfile, quick: bool = False) -> dict:
    """Run hardware-adapted tuning sweep and save the fastest profile."""
    bench_exe = find_exe(root, "llama-bench.exe")
    if not bench_exe:
        raise RuntimeError("llama-bench.exe nao encontrado. Rode 'python cli.py setup' primeiro.")

    meta = read_gguf_metadata(model_path)
    fit = classify_model_fit(meta["size_gb"], sys_prof)
    phys_threads = sys_prof.recommended_cpu_threads()
    total_layers = int(meta.get("layers") or 40)

    print(f"\n=== Auto-Tuning: {model_path.name} ({meta['size_gb']} GB | {meta.get('architecture', '?')} | {total_layers} camadas) ===")
    print(f"Hardware: {sys_prof.gpu.name if sys_prof.gpu else 'CPU'} + {sys_prof.cpu.name} ({phys_threads}C fisicos)")
    print(f"Classificacao: {fit['label']}")

    if not sys_prof.gpu:
        ngl = 0
    elif fit["tier"] in ("FULL_VRAM_FAST", "FULL_VRAM_TIGHT"):
        ngl = 999
    else:
        print("Modelo maior que a VRAM: buscando maximo de camadas na GPU sem OOM...")
        ngl = _find_max_ngl(bench_exe, model_path, total_layers, phys_threads)
        print(f"  Maximo ngl estavel encontrado: {ngl}/{total_layers}")

    # Build targeted tuning matrix for RTX 4070 SUPER (Ada SM 8.9) + Ryzen 9 5900X
    candidates = [
        # Baseline (FA off, f16 KV)
        {"name": "baseline_f16", "ngl": ngl, "threads": phys_threads, "fa": 0, "b": 512, "ub": 512, "kv": "f16"},
        # Flash Attention + f16 KV
        {"name": "fa_f16_b2048", "ngl": ngl, "threads": phys_threads, "fa": 1, "b": 2048, "ub": 512, "kv": "f16"},
        # Flash Attention + q8_0 KV (saves VRAM, often faster on Ada)
        {"name": "fa_q8kv_b2048", "ngl": ngl, "threads": phys_threads, "fa": 1, "b": 2048, "ub": 512, "kv": "q8_0"},
        # Flash Attention + q4_0 KV (max context headroom on 12GB VRAM)
        {"name": "fa_q4kv_b2048", "ngl": ngl, "threads": phys_threads, "fa": 1, "b": 2048, "ub": 512, "kv": "q4_0"},
    ]
    if not quick:
        candidates.append(
            {"name": "fa_q8kv_ub1024", "ngl": ngl, "threads": phys_threads, "fa": 1, "b": 2048, "ub": 1024, "kv": "q8_0"}
        )
        if ngl < total_layers:
            # Test thread counts on Ryzen 9 5900X for hybrid offload
            candidates.append(
                {"name": "hybrid_8t_q8kv", "ngl": ngl, "threads": max(4, phys_threads - 4), "fa": 1, "b": 1024, "ub": 512, "kv": "q8_0"}
            )
            candidates.append(
                {"name": "hybrid_16t_q8kv", "ngl": ngl, "threads": min(sys_prof.cpu.logical_cores, phys_threads + 4), "fa": 1, "b": 1024, "ub": 512, "kv": "q8_0"}
            )

    results = []
    reps = 1 if quick else 2
    for idx, c in enumerate(candidates, 1):
        print(f"  [{idx}/{len(candidates)}] Testando {c['name']} (ngl={c['ngl']}, t={c['threads']}, fa={c['fa']}, kv={c['kv']}, b={c['b']}/{c['ub']})...", end=" ", flush=True)
        res = _run_llama_bench(
            bench_exe,
            model_path,
            ngl=c["ngl"],
            threads=c["threads"],
            flash_attn=c["fa"],
            batch_size=c["b"],
            ubatch_size=c["ub"],
            ctk=c["kv"],
            ctv=c["kv"],
            pp=512,
            tg=128,
            reps=reps,
        )
        if res:
            res["config_name"] = c["name"]
            # Score prioritizes decode speed (75%) + prefill throughput (25%)
            res["score"] = round(res["tg_tok_s"] * 0.75 + (res["pp_tok_s"] / 20.0) * 0.25, 2)
            results.append(res)
            print(f"pp512={res['pp_tok_s']} tok/s | tg128={res['tg_tok_s']} tok/s | temp={res['gpu_temp_c']}C")
        else:
            print("FALHOU (OOM ou incompatibilidade)")

    if not results:
        raise RuntimeError("Nenhuma configuracao de benchmark completou com sucesso.")

    results.sort(key=lambda r: r["score"], reverse=True)
    best = results[0]

    # Recommend safe context size based on VRAM headroom
    ctx_size = 16384 if fit["tier"] == "FULL_VRAM_FAST" else 8192

    profile_entry = {
        "model_file": model_path.name,
        "model_path": str(model_path),
        "tuned_at": datetime.datetime.now().isoformat(timespec="seconds"),
        "hardware": sys_prof.gpu.name if sys_prof.gpu else sys_prof.cpu.name,
        "best_config": {
            "ngl": best["ngl"],
            "threads": best["threads"],
            "flash_attn": bool(best["flash_attn"]),
            "batch_size": best["batch_size"],
            "ubatch_size": best["ubatch_size"],
            "cache_type_k": best["ctk"],
            "cache_type_v": best["ctv"],
            "ctx_size": ctx_size,
        },
        "best_metrics": {
            "pp512_tok_s": best["pp_tok_s"],
            "tg128_tok_s": best["tg_tok_s"],
            "score": best["score"],
        },
        "all_runs": results,
    }

    # Persist to profiles.json
    profiles_file = root / "profiles.json"
    all_profiles = {}
    if profiles_file.exists():
        all_profiles = json.loads(profiles_file.read_text(encoding="utf-8"))
    all_profiles[model_path.name] = profile_entry
    profiles_file.write_text(json.dumps(all_profiles, indent=2, ensure_ascii=False), encoding="utf-8")

    # Also save markdown benchmark report
    bench_dir = root / "benchmarks"
    bench_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    report_path = bench_dir / f"bench_{model_path.stem}_{ts}.md"
    lines = [
        f"# Benchmark & Auto-Tuning: `{model_path.name}`",
        "",
        f"- **Data:** {profile_entry['tuned_at']}",
        f"- **GPU:** {sys_prof.gpu.name if sys_prof.gpu else 'N/A'} ({sys_prof.gpu.vram_total_gb if sys_prof.gpu else 0} GB VRAM)",
        f"- **CPU:** {sys_prof.cpu.name} ({sys_prof.cpu.physical_cores}C/{sys_prof.cpu.logical_cores}T)",
        f"- **Tamanho do modelo:** {meta['size_gb']} GB ({meta.get('architecture', '?')}, {total_layers} camadas)",
        "",
        "## Resultados",
        "",
        "| Config | ngl | Threads | FA | KV Cache | Batch/uBatch | Prefill (pp512) | Decode (tg128) | Score |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in results:
        lines.append(
            f"| `{r['config_name']}` | {r['ngl']} | {r['threads']} | {r['flash_attn']} | `{r['ctk']}` | {r['batch_size']}/{r['ubatch_size']} | **{r['pp_tok_s']} tok/s** | **{r['tg_tok_s']} tok/s** | {r['score']} |"
        )
    lines.extend(
        [
            "",
            "## Perfil Vencedor Salvo em `profiles.json`",
            "```json",
            json.dumps(profile_entry["best_config"], indent=2),
            "```",
        ]
    )
    report_path.write_text("\n".join(lines), encoding="utf-8")
    profile_entry["report_path"] = str(report_path)
    return profile_entry
