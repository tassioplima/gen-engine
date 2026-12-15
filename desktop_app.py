"""Standalone Desktop App backend for gen-engine:
- Live GPU + RAM + llama-server TPS telemetry
- Model selector (local GGUFs + Hugging Face search/recommendations/downloads)
- Interactive Benchmark & Auto-Tuner runner
- Start/Stop llama-server with context controls (VRAM/KV quant/RAM/SSD cache)
- Harness-ready control & status API (/api/harness/status, /api/harness/start, etc.)
"""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
import urllib.parse
import urllib.request
from collections import deque
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Optional

from gen_engine.gguf_meta import read_gguf_metadata
from gen_engine.hardware import classify_model_fit, detect_gpu, detect_system
from gen_engine.hf_hub import (
    CURATED_CATALOG,
    HF_BASE,
    _hf_headers,
    get_recommendations,
    list_repo_ggufs,
    pick_best_quant,
    search_gguf_repos,
)
from gen_engine.runtime import find_exe, install_llama_cpp_cuda
from gen_engine.server import build_server_command, load_profile
from gen_engine.tuner import tune_model

ROOT = Path(__file__).resolve().parent
MODELS_DIR = ROOT / "models"
UI_DIR = ROOT / "ui"
UI_PORT = 7860


def _poll_nvidia_telemetry() -> Optional[dict]:
    if not shutil.which("nvidia-smi"):
        return None
    try:
        cmd = [
            "nvidia-smi",
            "--query-gpu=name,memory.used,memory.total,utilization.gpu,temperature.gpu,power.draw,power.limit,clocks.current.graphics",
            "--format=csv,noheader,nounits",
        ]
        out = subprocess.check_output(cmd, text=True, stderr=subprocess.DEVNULL, timeout=5).strip()
        if not out:
            return None
        p = [x.strip() for x in out.splitlines()[0].split(",")]
        return {
            "name": p[0],
            "vram_used_mb": int(float(p[1])),
            "vram_total_mb": int(float(p[2])),
            "gpu_util_pct": int(float(p[3])),
            "temp_c": int(float(p[4])),
            "power_draw_w": round(float(p[5]), 1),
            "power_limit_w": round(float(p[6]), 1),
            "clock_mhz": int(float(p[7])),
        }
    except Exception:
        return None


def _parse_prometheus_metrics(text: str) -> dict[str, float]:
    metrics: dict[str, float] = {}
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        m = re.match(r"^([a-zA-Z0-9_:]+)(?:\{[^}]*\})?\s+([-+0-9.eE]+)$", line)
        if m:
            try:
                metrics[m.group(1)] = float(m.group(2))
            except ValueError:
                pass
    return metrics


class EngineManager:
    """Thread-safe controller for llama-server, downloads, benchmarks, and live telemetry."""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.sys_prof = detect_system(ROOT)
        self.server_proc: Optional[subprocess.Popen] = None
        self.server_config: dict[str, Any] = {}
        self.server_logs: deque[str] = deque(maxlen=250)
        self.tps_history: deque[dict[str, Any]] = deque(maxlen=90)
        self.last_tps: dict[str, Any] = {
            "decode_tps": 0.0,
            "prefill_tps": 0.0,
            "predicted_tokens_total": 0,
            "prompt_tokens_total": 0,
            "kv_cache_usage_ratio": 0.0,
            "requests_processing": 0,
        }
        self._prev_pred_tokens = 0.0
        self._prev_pred_time = 0.0
        self._prev_prompt_tokens = 0.0
        self._prev_prompt_time = 0.0

        # Background download state
        self.download_state: dict[str, Any] = {
            "active": False,
            "repo": "",
            "filename": "",
            "pct": 0.0,
            "downloaded_gb": 0.0,
            "total_gb": 0.0,
            "speed_mb_s": 0.0,
            "error": None,
            "done": False,
        }

        # Background benchmark/tuning state
        self.bench_state: dict[str, Any] = {
            "active": False,
            "model": "",
            "status": "idle",
            "progress": "",
            "current_index": 0,
            "total_models": 0,
            "result": None,
            "error": None,
        }

        # Start telemetry sampler thread
        self._stop_event = threading.Event()
        self._tel_thread = threading.Thread(target=self._telemetry_loop, daemon=True)
        self._tel_thread.start()

    def _is_server_running_unlocked(self) -> bool:
        return self.server_proc is not None and self.server_proc.poll() is None

    def _poll_llama_metrics(self, host: str, port: int) -> Optional[dict[str, Any]]:
        try:
            url = f"http://{host}:{port}/metrics"
            with urllib.request.urlopen(url, timeout=1.2) as r:
                raw = r.read().decode("utf-8", errors="replace")
            m = _parse_prometheus_metrics(raw)
            pred_tok = m.get("llamacpp:tokens_predicted_total", 0.0)
            pred_sec = m.get("llamacpp:tokens_predicted_seconds_total", 0.0)
            prompt_tok = m.get("llamacpp:prompt_tokens_total", 0.0)
            prompt_sec = m.get("llamacpp:prompt_tokens_seconds_total", 0.0)

            # Instantaneous delta TPS if new tokens arrived, otherwise cumulative avg
            d_tok = pred_tok - self._prev_pred_tokens
            d_sec = pred_sec - self._prev_pred_time
            if d_tok > 0 and d_sec > 0.0001:
                decode_tps = d_tok / d_sec
            elif pred_sec > 0.0001:
                decode_tps = pred_tok / pred_sec
            else:
                decode_tps = m.get("llamacpp:predicted_tokens_seconds", 0.0)

            dp_tok = prompt_tok - self._prev_prompt_tokens
            dp_sec = prompt_sec - self._prev_prompt_time
            if dp_tok > 0 and dp_sec > 0.0001:
                prefill_tps = dp_tok / dp_sec
            elif prompt_sec > 0.0001:
                prefill_tps = prompt_tok / prompt_sec
            else:
                prefill_tps = m.get("llamacpp:prompt_tokens_seconds", 0.0)

            self._prev_pred_tokens = pred_tok
            self._prev_pred_time = pred_sec
            self._prev_prompt_tokens = prompt_tok
            self._prev_prompt_time = prompt_sec

            return {
                "decode_tps": round(decode_tps, 2),
                "prefill_tps": round(prefill_tps, 2),
                "predicted_tokens_total": int(pred_tok),
                "prompt_tokens_total": int(prompt_tok),
                "kv_cache_usage_ratio": round(m.get("llamacpp:kv_cache_usage_ratio", 0.0), 4),
                "requests_processing": int(m.get("llamacpp:requests_processing", 0)),
            }
        except Exception:
            return None

    def _telemetry_loop(self) -> None:
        while not self._stop_event.is_set():
            gpu = _poll_nvidia_telemetry()
            with self.lock:
                running = self._is_server_running_unlocked()
                host = self.server_config.get("host", "127.0.0.1")
                port = int(self.server_config.get("port", 8080))
            tps = self._poll_llama_metrics(host, port) if running else None
            with self.lock:
                if tps:
                    self.last_tps = tps
                elif not running:
                    self.last_tps["requests_processing"] = 0
                point = {
                    "ts": int(time.time()),
                    "decode_tps": self.last_tps["decode_tps"] if running else 0.0,
                    "prefill_tps": self.last_tps["prefill_tps"] if running else 0.0,
                    "gpu_util_pct": gpu["gpu_util_pct"] if gpu else 0,
                    "vram_used_mb": gpu["vram_used_mb"] if gpu else 0,
                    "temp_c": gpu["temp_c"] if gpu else 0,
                }
                self.tps_history.append(point)
            self._stop_event.wait(1.0)

    def get_telemetry(self) -> dict[str, Any]:
        sys_now = detect_system(ROOT)
        gpu = _poll_nvidia_telemetry()
        with self.lock:
            running = self._is_server_running_unlocked()
            cfg = dict(self.server_config)
            tps = dict(self.last_tps)
            history = list(self.tps_history)
            logs = list(self.server_logs)[-60:]
            dl = dict(self.download_state)
            bench = dict(self.bench_state)
        return {
            "hardware": {
                "cpu": sys_now.cpu.name,
                "cpu_cores": f"{sys_now.cpu.physical_cores}C / {sys_now.cpu.logical_cores}T",
                "ram_total_gb": sys_now.ram_total_gb,
                "ram_used_gb": round(sys_now.ram_total_gb - sys_now.ram_free_gb, 2),
                "disk_free_gb": sys_now.disk_free_gb,
                "gpu": gpu,
            },
            "server": {
                "running": running,
                "config": cfg,
                "openai_base_url": f"http://{cfg.get('host', '127.0.0.1')}:{cfg.get('port', 8080)}/v1" if running else None,
                "backend_installed": bool(find_exe(ROOT, "llama-server.exe")),
            },
            "tps": tps,
            "history": history,
            "logs": logs,
            "download": dl,
            "bench": bench,
        }

    def list_local_models(self) -> list[dict[str, Any]]:
        MODELS_DIR.mkdir(parents=True, exist_ok=True)
        profiles = {}
        pf = ROOT / "profiles.json"
        if pf.exists():
            try:
                profiles = json.loads(pf.read_text(encoding="utf-8"))
            except Exception:
                profiles = {}

        items = []
        for g in sorted(MODELS_DIR.glob("*.gguf")):
            meta = read_gguf_metadata(g)
            fit = classify_model_fit(meta["size_gb"], self.sys_prof)
            prof = profiles.get(g.name)
            items.append(
                {
                    "filename": g.name,
                    "path": str(g),
                    "size_gb": meta["size_gb"],
                    "architecture": meta.get("architecture", "?"),
                    "layers": meta.get("layers"),
                    "context_length": meta.get("context_length"),
                    "fit": fit,
                    "tuned": prof is not None,
                    "best_metrics": prof.get("best_metrics") if prof else None,
                    "best_config": prof.get("best_config") if prof else None,
                }
            )
        return items

    def start_server(self, params: dict[str, Any]) -> dict[str, Any]:
        model_name = params.get("model")
        if not model_name:
            raise ValueError("Campo 'model' obrigatorio.")
        model_path = MODELS_DIR / model_name
        if not model_path.exists():
            # Allow partial match
            matches = [g for g in MODELS_DIR.glob("*.gguf") if model_name.lower() in g.name.lower()]
            if not matches:
                raise FileNotFoundError(f"Modelo '{model_name}' nao encontrado em {MODELS_DIR}")
            model_path = matches[0]

        self.stop_server()

        host = str(params.get("host") or "127.0.0.1")
        port = int(params.get("port") or 8080)
        ctx = int(params.get("ctx") or 16384)
        kv_quant = params.get("kv_quant") or "q8_0"
        kv_ram = bool(params.get("kv_ram", False))
        use_ssd_cache = bool(params.get("ssd_cache", True))
        deepseek_mode = bool(params.get("deepseek_mode", True))
        alias = params.get("alias") or ("deepseek-reasoner" if deepseek_mode else None)
        cache_dir = (ROOT / "kv_cache") if use_ssd_cache else None
        draft_name = params.get("draft")
        draft_path = (MODELS_DIR / draft_name) if draft_name else None
        if draft_path and not draft_path.exists():
            draft_path = None

        cmd = build_server_command(
            ROOT,
            model_path,
            self.sys_prof,
            host=host,
            port=port,
            ctx_override=ctx,
            draft_model=draft_path,
            kv_ram=kv_ram,
            kv_quant=kv_quant,
            cache_dir=cache_dir,
            deepseek_mode=deepseek_mode,
            alias=alias,
        )

        with self.lock:
            self.server_logs.clear()
            self._prev_pred_tokens = 0.0
            self._prev_pred_time = 0.0
            self._prev_prompt_tokens = 0.0
            self._prev_prompt_time = 0.0
            self.last_tps = {
                "decode_tps": 0.0,
                "prefill_tps": 0.0,
                "predicted_tokens_total": 0,
                "prompt_tokens_total": 0,
                "kv_cache_usage_ratio": 0.0,
                "requests_processing": 0,
            }
            self.server_config = {
                "model": model_path.name,
                "alias": alias,
                "deepseek_mode": deepseek_mode,
                "host": host,
                "port": port,
                "ctx": ctx,
                "kv_quant": kv_quant,
                "kv_ram": kv_ram,
                "ssd_cache": use_ssd_cache,
                "draft": draft_path.name if draft_path else None,
                "cmd": " ".join(cmd),
            }
            self.server_proc = subprocess.Popen(
                cmd,
                cwd=str(Path(cmd[0]).parent),
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
            )
            proc = self.server_proc

        def _reader() -> None:
            assert proc.stdout is not None
            for line in proc.stdout:
                with self.lock:
                    self.server_logs.append(line.rstrip())

        threading.Thread(target=_reader, daemon=True).start()
        try:
            (ROOT / "last_session.json").write_text(
                json.dumps(self.server_config, indent=2, ensure_ascii=False), encoding="utf-8"
            )
        except Exception:
            pass
        return {"started": True, "config": self.server_config}

    def auto_start_last_model(self) -> None:
        """Auto-connect / auto-boot last used model (or first local GGUF) on Desktop launch."""
        if not find_exe(ROOT, "llama-server.exe"):
            return
        with self.lock:
            if self._is_server_running_unlocked():
                return
        last_file = ROOT / "last_session.json"
        if last_file.exists():
            try:
                cfg = json.loads(last_file.read_text(encoding="utf-8"))
                if cfg.get("model") and (MODELS_DIR / cfg["model"]).exists():
                    print(f"Auto-iniciando ultimo modelo: {cfg['model']}...")
                    self.start_server(cfg)
                    return
            except Exception:
                pass
        local_models = self.list_local_models()
        if local_models:
            first = local_models[0]["filename"]
            print(f"Auto-iniciando modelo local: {first}...")
            self.start_server({"model": first, "ctx": 32768, "kv_quant": "q8_0", "deepseek_mode": True, "ssd_cache": True})

    def stop_server(self) -> dict[str, Any]:
        with self.lock:
            proc = self.server_proc
            self.server_proc = None
        if proc and proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
        return {"stopped": True}

    def start_download(self, repo_id: str, filename: Optional[str] = None, quant: Optional[str] = None) -> dict[str, Any]:
        with self.lock:
            if self.download_state["active"]:
                raise RuntimeError("Ja existe um download em andamento.")
            # Resolve curated shorthand IDs
            for item in CURATED_CATALOG:
                if item["id"].lower() == repo_id.lower():
                    repo_id = item["repo"]
                    quant = quant or item["preferred_quant"]
                    break
            self.download_state = {
                "active": True,
                "repo": repo_id,
                "filename": filename or "auto",
                "pct": 0.0,
                "downloaded_gb": 0.0,
                "total_gb": 0.0,
                "speed_mb_s": 0.0,
                "error": None,
                "done": False,
            }

        def _worker() -> None:
            try:
                MODELS_DIR.mkdir(parents=True, exist_ok=True)
                files = list_repo_ggufs(repo_id, self.sys_prof)
                if not files:
                    raise RuntimeError(f"Nenhum .gguf encontrado em {repo_id}")
                chosen = None
                if filename:
                    for f in files:
                        if f["filename"].lower() == filename.lower() or filename.lower() in f["filename"].lower():
                            chosen = f
                            break
                if not chosen:
                    chosen = pick_best_quant(files, self.sys_prof, preferred_quant=quant)
                assert chosen is not None
                fname = chosen["filename"]
                expected_bytes = chosen["size_bytes"]
                local_name = f"{repo_id.replace('/', '__')}__{Path(fname).name}"
                dest = MODELS_DIR / local_name
                part = MODELS_DIR / (local_name + ".part")

                with self.lock:
                    self.download_state["filename"] = fname
                    self.download_state["total_gb"] = round(expected_bytes / (1024**3), 2)

                if dest.exists() and (expected_bytes == 0 or dest.stat().st_size == expected_bytes):
                    with self.lock:
                        self.download_state.update({"active": False, "pct": 100.0, "done": True})
                    return

                existing = part.stat().st_size if part.exists() else 0
                url = f"{HF_BASE}/{repo_id}/resolve/main/{urllib.parse.quote(fname)}"
                headers = _hf_headers()
                if existing > 0:
                    headers["Range"] = f"bytes={existing}-"

                req = urllib.request.Request(url, headers=headers)
                t0 = time.time()
                session_bytes = 0
                with urllib.request.urlopen(req, timeout=120) as resp:
                    status = getattr(resp, "status", 200)
                    mode = "ab" if (existing > 0 and status == 206) else "wb"
                    if mode == "wb":
                        existing = 0
                    total = expected_bytes or (existing + int(resp.headers.get("Content-Length", "0") or 0))
                    with open(part, mode) as out:
                        while True:
                            chunk = resp.read(2 * 1024 * 1024)
                            if not chunk:
                                break
                            out.write(chunk)
                            session_bytes += len(chunk)
                            done_b = existing + session_bytes
                            elapsed = max(time.time() - t0, 0.001)
                            speed = (session_bytes / (1024**2)) / elapsed
                            pct = (done_b * 100.0 / total) if total > 0 else 0.0
                            with self.lock:
                                self.download_state.update(
                                    {
                                        "pct": round(pct, 1),
                                        "downloaded_gb": round(done_b / (1024**3), 2),
                                        "total_gb": round(total / (1024**3), 2),
                                        "speed_mb_s": round(speed, 1),
                                    }
                                )
                part.replace(dest)
                with self.lock:
                    self.download_state.update({"active": False, "pct": 100.0, "done": True})
            except Exception as exc:
                with self.lock:
                    self.download_state.update({"active": False, "error": str(exc)})

        threading.Thread(target=_worker, daemon=True).start()
        return {"started": True, "repo": repo_id}

    def get_bench_leaderboard(self) -> list[dict[str, Any]]:
        """Return all installed local models merged with saved benchmark results, sorted by Decode TPS."""
        local = self.list_local_models()
        profiles: dict[str, Any] = {}
        pf = ROOT / "profiles.json"
        if pf.exists():
            try:
                profiles = json.loads(pf.read_text(encoding="utf-8"))
            except Exception:
                profiles = {}

        rows = []
        for m in local:
            prof = profiles.get(m["filename"])
            bm = prof.get("best_metrics") if prof else None
            bc = prof.get("best_config") if prof else None
            rows.append(
                {
                    "filename": m["filename"],
                    "size_gb": m["size_gb"],
                    "architecture": m["architecture"],
                    "layers": m["layers"],
                    "fit_label": m["fit"]["label"],
                    "tested": prof is not None,
                    "tuned_at": prof.get("tuned_at") if prof else None,
                    "tg128_tok_s": bm.get("tg128_tok_s", 0.0) if bm else 0.0,
                    "pp512_tok_s": bm.get("pp512_tok_s", 0.0) if bm else 0.0,
                    "score": bm.get("score", 0.0) if bm else 0.0,
                    "best_config": bc,
                    "all_runs": prof.get("all_runs", []) if prof else [],
                }
            )
        rows.sort(key=lambda r: (r["tested"], r["tg128_tok_s"]), reverse=True)
        return rows

    def start_benchmark_all(self, quick: bool = True) -> dict[str, Any]:
        """Sequentially benchmark & auto-tune ALL installed GGUF models in models/."""
        MODELS_DIR.mkdir(parents=True, exist_ok=True)
        ggufs = sorted(MODELS_DIR.glob("*.gguf"))
        if not ggufs:
            raise FileNotFoundError(f"Nenhum modelo .gguf instalado em {MODELS_DIR}.")
        with self.lock:
            if self.bench_state["active"]:
                raise RuntimeError("Ja existe um benchmark em andamento.")
            self.bench_state = {
                "active": True,
                "model": ggufs[0].name,
                "status": "running",
                "progress": f"0/{len(ggufs)}",
                "current_index": 0,
                "total_models": len(ggufs),
                "result": None,
                "error": None,
            }

        def _worker() -> None:
            last_res = None
            try:
                self.stop_server()
                for idx, path in enumerate(ggufs, 1):
                    with self.lock:
                        self.bench_state.update(
                            {
                                "model": path.name,
                                "progress": f"{idx}/{len(ggufs)}",
                                "current_index": idx,
                                "total_models": len(ggufs),
                            }
                        )
                    last_res = tune_model(ROOT, path, self.sys_prof, quick=quick)
                with self.lock:
                    self.bench_state = {
                        "active": False,
                        "model": f"Todos ({len(ggufs)} modelos)",
                        "status": "done",
                        "progress": f"{len(ggufs)}/{len(ggufs)}",
                        "current_index": len(ggufs),
                        "total_models": len(ggufs),
                        "result": last_res,
                        "error": None,
                    }
            except Exception as exc:
                with self.lock:
                    self.bench_state.update({"active": False, "status": "error", "error": str(exc)})

        threading.Thread(target=_worker, daemon=True).start()
        return {"started": True, "total_models": len(ggufs)}

    def start_benchmark(self, model_name: str, quick: bool = False) -> dict[str, Any]:
        model_path = MODELS_DIR / model_name
        if not model_path.exists():
            raise FileNotFoundError(f"Modelo '{model_name}' nao encontrado.")
        with self.lock:
            if self.bench_state["active"]:
                raise RuntimeError("Ja existe um benchmark em andamento.")
            self.bench_state = {
                "active": True,
                "model": model_name,
                "status": "running",
                "result": None,
                "error": None,
            }

        def _worker() -> None:
            try:
                # Stop server temporarily so benchmark has full 12 GB VRAM
                self.stop_server()
                res = tune_model(ROOT, model_path, self.sys_prof, quick=quick)
                with self.lock:
                    self.bench_state = {
                        "active": False,
                        "model": model_name,
                        "status": "done",
                        "result": res,
                        "error": None,
                    }
            except Exception as exc:
                with self.lock:
                    self.bench_state = {
                        "active": False,
                        "model": model_name,
                        "status": "error",
                        "result": None,
                        "error": str(exc),
                    }

        threading.Thread(target=_worker, daemon=True).start()
        return {"started": True, "model": model_name}

    def harness_status(self) -> dict[str, Any]:
        """Clean machine-readable endpoint designed for eval harnesses & agents."""
        tel = self.get_telemetry()
        srv = tel["server"]
        ready = False
        if srv["running"]:
            try:
                host = srv["config"].get("host", "127.0.0.1")
                port = srv["config"].get("port", 8080)
                with urllib.request.urlopen(f"http://{host}:{port}/health", timeout=1.0) as r:
                    data = json.loads(r.read().decode("utf-8"))
                    ready = data.get("status") == "ok"
            except Exception:
                ready = False
        gpu = tel["hardware"]["gpu"] or {}
        return {
            "ready": ready,
            "running": srv["running"],
            "openai_base_url": srv["openai_base_url"],
            "chat_completions_url": f"{srv['openai_base_url']}/chat/completions" if srv["openai_base_url"] else None,
            "completions_url": f"{srv['openai_base_url']}/completions" if srv["openai_base_url"] else None,
            "models_url": f"{srv['openai_base_url']}/models" if srv["openai_base_url"] else None,
            "model": srv["config"].get("model"),
            "ctx_size": srv["config"].get("ctx"),
            "kv_quant": srv["config"].get("kv_quant"),
            "telemetry": {
                "decode_tps": tel["tps"]["decode_tps"],
                "prefill_tps": tel["tps"]["prefill_tps"],
                "kv_cache_usage_ratio": tel["tps"]["kv_cache_usage_ratio"],
                "vram_used_mb": gpu.get("vram_used_mb"),
                "vram_total_mb": gpu.get("vram_total_mb"),
                "gpu_temp_c": gpu.get("temp_c"),
                "gpu_util_pct": gpu.get("gpu_util_pct"),
            },
        }


MANAGER = EngineManager()


class DesktopRequestHandler(BaseHTTPRequestHandler):
    def log_message(self, format: str, *args: Any) -> None:
        return  # keep console clean

    def _send_json(self, data: Any, status: int = 200) -> None:
        raw = json.dumps(data, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()
        self.wfile.write(raw)

    def _send_file(self, path: Path, content_type: str) -> None:
        raw = path.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Cache-Control", "no-store, no-cache, must-revalidate")
        self.end_headers()
        self.wfile.write(raw)

    def _read_json_body(self) -> dict[str, Any]:
        length = int(self.headers.get("Content-Length", "0") or 0)
        if length <= 0:
            return {}
        return json.loads(self.rfile.read(length).decode("utf-8"))

    def do_OPTIONS(self) -> None:
        self.send_response(204)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.end_headers()

    def do_GET(self) -> None:
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path
        qs = urllib.parse.parse_qs(parsed.query)
        try:
            if path in ("/", "/index.html"):
                self._send_file(UI_DIR / "index.html", "text/html; charset=utf-8")
                return
            if path == "/api/telemetry":
                self._send_json(MANAGER.get_telemetry())
                return
            if path == "/api/models":
                self._send_json({"models": MANAGER.list_local_models()})
                return
            if path == "/api/bench/leaderboard":
                self._send_json({"leaderboard": MANAGER.get_bench_leaderboard()})
                return
            if path == "/api/recommend":
                self._send_json({"recommendations": get_recommendations(MANAGER.sys_prof)})
                return
            if path == "/api/hf/search":
                q = qs.get("q", ["qwen3"])[0]
                self._send_json({"repos": search_gguf_repos(q, limit=12)})
                return
            if path == "/api/hf/files":
                repo = qs.get("repo", [""])[0]
                self._send_json({"files": list_repo_ggufs(repo, MANAGER.sys_prof)})
                return
            if path == "/api/harness/status":
                self._send_json(MANAGER.harness_status())
                return
            if path == "/api/harness/export":
                hs = MANAGER.harness_status()
                base = hs["openai_base_url"] or "http://127.0.0.1:8080/v1"
                model = hs["model"] or "local"
                self._send_json(
                    {
                        "openai_env": {"OPENAI_BASE_URL": base, "OPENAI_API_KEY": "local", "OPENAI_MODEL": model},
                        "lm_eval_cmd": f'lm_eval --model local-completions --model_args model={model},base_url={base}/completions,num_concurrent=1,tokenized_requests=False --tasks gsm8k --limit 50',
                        "continue_json": {
                            "title": f"gen-engine ({model})",
                            "provider": "openai",
                            "model": model,
                            "apiBase": base,
                            "apiKey": "local",
                        },
                    }
                )
                return
            self.send_error(HTTPStatus.NOT_FOUND)
        except Exception as exc:
            self._send_json({"error": str(exc)}, status=500)

    def do_POST(self) -> None:
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path
        try:
            body = self._read_json_body()
            if path == "/api/server/start" or path == "/api/harness/start":
                self._send_json(MANAGER.start_server(body))
                return
            if path == "/api/server/stop" or path == "/api/harness/stop":
                self._send_json(MANAGER.stop_server())
                return
            if path == "/api/hf/pull":
                self._send_json(
                    MANAGER.start_download(
                        repo_id=body["repo"],
                        filename=body.get("filename"),
                        quant=body.get("quant"),
                    )
                )
                return
            if path == "/api/bench/start":
                self._send_json(MANAGER.start_benchmark(body["model"], quick=bool(body.get("quick", False))))
                return
            if path == "/api/bench/all":
                self._send_json(MANAGER.start_benchmark_all(quick=bool(body.get("quick", True))))
                return
            if path == "/api/setup":
                info = install_llama_cpp_cuda(ROOT, force=bool(body.get("force", False)))
                self._send_json(info)
                return
            if path == "/api/chat/stream":
                # Real-time SSE token streaming proxy with live TTFT & TPS
                with MANAGER.lock:
                    if not MANAGER._is_server_running_unlocked():
                        raise RuntimeError("Servidor nao esta rodando. Inicie um modelo primeiro.")
                    host = MANAGER.server_config.get("host", "127.0.0.1")
                    port = MANAGER.server_config.get("port", 8080)
                payload = json.dumps(
                    {
                        "model": "local",
                        "messages": body.get("messages", [{"role": "user", "content": body.get("prompt", "Oi")}]),
                        "max_tokens": int(body.get("max_tokens", 512)),
                        "temperature": float(body.get("temperature", 0.6)),
                        "stream": True,
                    }
                ).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Access-Control-Allow-Origin", "*")
                self.end_headers()

                t0 = time.perf_counter()
                first_tok_t: Optional[float] = None
                tok_count = 0
                req = urllib.request.Request(
                    f"http://{host}:{port}/v1/chat/completions",
                    data=payload,
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=300) as r:
                    for raw_line in r:
                        line = raw_line.decode("utf-8", errors="replace").strip()
                        if not line.startswith("data: "):
                            continue
                        data_str = line[6:].strip()
                        if data_str == "[DONE]":
                            break
                        try:
                            chunk = json.loads(data_str)
                            delta = chunk["choices"][0].get("delta", {}).get("content")
                            if delta:
                                now = time.perf_counter()
                                if first_tok_t is None:
                                    first_tok_t = now
                                tok_count += 1
                                gen_dt = max(now - first_tok_t, 0.001)
                                live_tps = round(tok_count / gen_dt, 1) if tok_count > 1 else 0.0
                                ttft_ms = round((first_tok_t - t0) * 1000, 1)
                                ev = json.dumps({"token": delta, "tokens": tok_count, "tps": live_tps, "ttft_ms": ttft_ms})
                                self.wfile.write(f"data: {ev}\n\n".encode("utf-8"))
                                self.wfile.flush()
                        except Exception:
                            continue
                total_dt = round(time.perf_counter() - t0, 2)
                done_ev = json.dumps({"done": True, "tokens": tok_count, "elapsed_s": total_dt})
                self.wfile.write(f"data: {done_ev}\n\n".encode("utf-8"))
                self.wfile.flush()
                return
            if path == "/api/chat":
                # Proxy to running llama-server and measure exact client-side TPS
                with MANAGER.lock:
                    if not MANAGER._is_server_running_unlocked():
                        raise RuntimeError("Servidor nao esta rodando. Inicie um modelo primeiro.")
                    host = MANAGER.server_config.get("host", "127.0.0.1")
                    port = MANAGER.server_config.get("port", 8080)
                payload = json.dumps(
                    {
                        "model": "local",
                        "messages": body.get("messages", [{"role": "user", "content": body.get("prompt", "Oi")}]),
                        "max_tokens": int(body.get("max_tokens", 256)),
                        "temperature": float(body.get("temperature", 0.6)),
                    }
                ).encode("utf-8")
                t0 = time.perf_counter()
                req = urllib.request.Request(
                    f"http://{host}:{port}/v1/chat/completions",
                    data=payload,
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=180) as r:
                    resp = json.loads(r.read().decode("utf-8"))
                dt = max(time.perf_counter() - t0, 0.001)
                timings = resp.get("timings") or {}
                usage = resp.get("usage") or {}
                out_tps = timings.get("predicted_per_second") or round(usage.get("completion_tokens", 0) / dt, 2)
                pp_tps = timings.get("prompt_per_second") or 0.0
                self._send_json(
                    {
                        "reply": resp["choices"][0]["message"]["content"],
                        "decode_tps": round(float(out_tps), 2),
                        "prefill_tps": round(float(pp_tps), 2),
                        "completion_tokens": usage.get("completion_tokens", 0),
                        "prompt_tokens": usage.get("prompt_tokens", 0),
                        "elapsed_s": round(dt, 2),
                    }
                )
                return
            self.send_error(HTTPStatus.NOT_FOUND)
        except Exception as exc:
            self._send_json({"error": str(exc)}, status=500)


def _open_desktop_window(url: str) -> None:
    """Open native app-mode window via Edge/Chrome (frameless desktop feel)."""
    candidates = [
        Path(os.environ.get("ProgramFiles(x86)", "")) / "Microsoft/Edge/Application/msedge.exe",
        Path(os.environ.get("ProgramFiles", "")) / "Microsoft/Edge/Application/msedge.exe",
        Path(os.environ.get("ProgramFiles", "")) / "Google/Chrome/Application/chrome.exe",
        Path(os.environ.get("LocalAppData", "")) / "Google/Chrome/Application/chrome.exe",
    ]
    for exe in candidates:
        if exe.exists():
            subprocess.Popen([str(exe), f"--app={url}", "--window-size=1380,880"])
            return
    import webbrowser
    webbrowser.open(url)


def run_desktop(port: int = UI_PORT, no_browser: bool = False) -> None:
    server = ThreadingHTTPServer(("127.0.0.1", port), DesktopRequestHandler)
    url = f"http://127.0.0.1:{port}"
    print(f"\n=== gen-engine Desktop App ===")
    print(f"  Desktop UI:      {url}")
    print(f"  Harness Status:  {url}/api/harness/status")
    print(f"  Pressione Ctrl+C para encerrar.\n")
    threading.Thread(target=MANAGER.auto_start_last_model, daemon=True).start()
    if not no_browser:
        threading.Timer(0.6, _open_desktop_window, args=(url,)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        MANAGER.stop_server()
        server.server_close()


if __name__ == "__main__":
    no_ui = "--no-browser" in sys.argv
    run_desktop(no_browser=no_ui)
