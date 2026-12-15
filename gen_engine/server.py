"""OpenAI-compatible server launcher and interactive chat client using tuned profiles."""
from __future__ import annotations

import json
import subprocess
import urllib.request
from pathlib import Path
from typing import Optional

from .hardware import SystemProfile
from .runtime import find_exe


def load_profile(root: Path, model_path: Path, sys_prof: SystemProfile) -> dict:
    profiles_file = root / "profiles.json"
    if profiles_file.exists():
        data = json.loads(profiles_file.read_text(encoding="utf-8"))
        if model_path.name in data:
            return data[model_path.name]["best_config"]
    # Fallback smart defaults for RTX 4070 SUPER + Ryzen 9 5900X
    return {
        "ngl": 999 if sys_prof.gpu else 0,
        "threads": sys_prof.recommended_cpu_threads(),
        "flash_attn": bool(sys_prof.gpu and sys_prof.gpu.supports_flash_attn),
        "batch_size": 2048,
        "ubatch_size": 512,
        "cache_type_k": "q8_0",
        "cache_type_v": "q8_0",
        "ctx_size": 8192,
    }


def build_server_command(
    root: Path,
    model_path: Path,
    sys_prof: SystemProfile,
    host: str = "127.0.0.1",
    port: int = 8080,
    ctx_override: Optional[int] = None,
    draft_model: Optional[Path] = None,
    kv_ram: bool = False,
    kv_quant: Optional[str] = None,
    cache_dir: Optional[Path] = None,
    deepseek_mode: bool = False,
    alias: Optional[str] = None,
) -> list[str]:
    server_exe = find_exe(root, "llama-server.exe")
    if not server_exe:
        raise RuntimeError("llama-server.exe nao encontrado. Rode 'python cli.py setup' primeiro.")

    cfg = load_profile(root, model_path, sys_prof)
    ctx = ctx_override or cfg.get("ctx_size", 8192)
    ctk = kv_quant or str(cfg["cache_type_k"])
    ctv = kv_quant or str(cfg["cache_type_v"])
    cmd = [
        str(server_exe),
        "-m",
        str(model_path),
        "--host",
        host,
        "--port",
        str(port),
        "-ngl",
        str(cfg["ngl"]),
        "-t",
        str(cfg["threads"]),
        "-c",
        str(ctx),
        "-b",
        str(cfg["batch_size"]),
        "-ub",
        str(cfg["ubatch_size"]),
        "-ctk",
        ctk,
        "-ctv",
        ctv,
        "--metrics",
    ]
    if cfg.get("flash_attn"):
        cmd.extend(["-fa", "on"])
    if kv_ram:
        # Keep KV cache in 32GB system RAM instead of VRAM (allows huge context without OOM)
        cmd.append("-nkvo")
    if cache_dir:
        cache_dir.mkdir(parents=True, exist_ok=True)
        cmd.extend(["--slot-save-path", str(cache_dir)])
    if deepseek_mode:
        # Expose <think> blocks as OpenAI/DeepSeek `reasoning_content` field + standard alias
        cmd.extend(["--reasoning-format", "deepseek", "--alias", alias or "deepseek-reasoner"])
    elif alias:
        cmd.extend(["--alias", alias])
    if draft_model:
        cmd.extend(["-md", str(draft_model), "-ngld", "999"])
    return cmd


def serve_model(
    root: Path,
    model_path: Path,
    sys_prof: SystemProfile,
    host: str = "127.0.0.1",
    port: int = 8080,
    ctx_override: Optional[int] = None,
    draft_model: Optional[Path] = None,
    kv_ram: bool = False,
    kv_quant: Optional[str] = None,
    cache_dir: Optional[Path] = None,
    deepseek_mode: bool = False,
    alias: Optional[str] = None,
) -> int:
    cmd = build_server_command(
        root,
        model_path,
        sys_prof,
        host,
        port,
        ctx_override,
        draft_model,
        kv_ram=kv_ram,
        kv_quant=kv_quant,
        cache_dir=cache_dir,
        deepseek_mode=deepseek_mode,
        alias=alias,
    )
    print(f"\nIniciando gen-engine server em http://{host}:{port}")
    print(f"  API OpenAI: http://{host}:{port}/v1/chat/completions")
    print(f"  Web UI:     http://{host}:{port}/")
    print(f"  Comando:    {' '.join(cmd)}\n")
    proc = subprocess.Popen(cmd, cwd=str(Path(cmd[0]).parent))
    try:
        return proc.wait()
    except KeyboardInterrupt:
        proc.terminate()
        return 0


def query_openai_chat(
    base_url: str,
    prompt: str,
    max_tokens: int = 128,
    temperature: float = 0.6,
) -> dict:
    payload = json.dumps(
        {
            "model": "local",
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens,
            "temperature": temperature,
        }
    ).encode("utf-8")
    req = urllib.request.Request(
        f"{base_url.rstrip('/')}/v1/chat/completions",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=120) as resp:
        return json.loads(resp.read().decode("utf-8"))
