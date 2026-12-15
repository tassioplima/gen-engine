"""Plug-and-play Python client for any Eval Harness, Agent, or benchmark script.
Zero external dependencies (pure Python stdlib).

Example:
    from harness_client import GenHarnessClient
    hc = GenHarnessClient()
    hc.ensure_model("Qwen3-8B", ctx=16384, kv_quant="q8_0")
    res = hc.chat("Explique quicksort em 3 linhas.")
    print(res["reply"], f"| {res['decode_tps']} tok/s | TTFT {res['ttft_ms']}ms")
"""
from __future__ import annotations

import json
import time
import urllib.request
from typing import Any, Generator, Optional


class GenHarnessClient:
    """High-fluidity client for controlling gen-engine Desktop + consuming OpenAI API."""

    def __init__(
        self,
        control_url: str = "http://127.0.0.1:7860",
        openai_base_url: str = "http://127.0.0.1:8080/v1",
        api_key: str = "local",
    ) -> None:
        self.control_url = control_url.rstrip("/")
        self.openai_base_url = openai_base_url.rstrip("/")
        self.api_key = api_key

    def _req_json(self, url: str, payload: Optional[dict] = None, timeout: float = 60.0) -> dict[str, Any]:
        data = json.dumps(payload).encode("utf-8") if payload is not None else None
        headers = {"Content-Type": "application/json", "Authorization": f"Bearer {self.api_key}"}
        req = urllib.request.Request(url, data=data, headers=headers, method="POST" if data else "GET")
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))

    # --- Control & Telemetry ---
    def get_status(self) -> dict[str, Any]:
        return self._req_json(f"{self.control_url}/api/harness/status", timeout=5.0)

    def list_models(self) -> list[dict[str, Any]]:
        return self._req_json(f"{self.control_url}/api/models", timeout=10.0).get("models", [])

    def switch_model(
        self,
        model: str,
        ctx: int = 16384,
        kv_quant: str = "q8_0",
        kv_ram: bool = False,
        ssd_cache: bool = True,
        deepseek_mode: bool = True,
        alias: str = "deepseek-reasoner",
        port: int = 8080,
        draft: Optional[str] = None,
        wait_timeout: float = 90.0,
    ) -> dict[str, Any]:
        """Hot-swap the active model on the GPU and wait until /health is ready."""
        self.openai_base_url = f"http://127.0.0.1:{port}/v1"
        self._req_json(
            f"{self.control_url}/api/harness/start",
            payload={
                "model": model,
                "ctx": ctx,
                "kv_quant": kv_quant,
                "kv_ram": kv_ram,
                "ssd_cache": ssd_cache,
                "deepseek_mode": deepseek_mode,
                "alias": alias,
                "port": port,
                "draft": draft,
            },
            timeout=15.0,
        )
        return self.wait_for_ready(timeout=wait_timeout)

    def start_deepseek_harness(
        self,
        model: str = "DeepSeek",
        ctx: int = 32768,
        kv_quant: str = "q8_0",
        port: int = 8080,
    ) -> dict[str, Any]:
        """1-line boot for DeepSeek-compatible harnesses (exposes `reasoning_content` + `deepseek-reasoner` alias)."""
        return self.ensure_model(
            model,
            ctx=ctx,
            kv_quant=kv_quant,
            deepseek_mode=True,
            alias="deepseek-reasoner",
            port=port,
        )

    def ensure_model(self, model: str, **kwargs: Any) -> dict[str, Any]:
        """Ensure `model` is loaded and ready; no-op if already active."""
        try:
            st = self.get_status()
            if st.get("ready") and st.get("model") and model.lower() in st["model"].lower():
                if st.get("openai_base_url"):
                    self.openai_base_url = st["openai_base_url"].rstrip("/")
                return st
        except Exception:
            pass
        return self.switch_model(model, **kwargs)

    def wait_for_ready(self, timeout: float = 90.0, poll_interval: float = 0.5) -> dict[str, Any]:
        deadline = time.time() + timeout
        while time.time() < deadline:
            try:
                st = self.get_status()
                if st.get("ready"):
                    if st.get("openai_base_url"):
                        self.openai_base_url = st["openai_base_url"].rstrip("/")
                    return st
            except Exception:
                pass
            time.sleep(poll_interval)
        raise TimeoutError(f"gen-engine nao ficou pronto em {timeout}s.")

    def stop(self) -> dict[str, Any]:
        return self._req_json(f"{self.control_url}/api/harness/stop", payload={}, timeout=10.0)

    # --- Inference with exact TTFT + Decode TPS ---
    def chat(
        self,
        prompt: str,
        system: Optional[str] = None,
        max_tokens: int = 512,
        temperature: float = 0.2,
    ) -> dict[str, Any]:
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})

        t0 = time.perf_counter()
        resp = self._req_json(
            f"{self.openai_base_url}/chat/completions",
            payload={
                "model": "local",
                "messages": messages,
                "max_tokens": max_tokens,
                "temperature": temperature,
            },
            timeout=300.0,
        )
        dt = max(time.perf_counter() - t0, 0.001)
        timings = resp.get("timings") or {}
        usage = resp.get("usage") or {}
        decode_tps = timings.get("predicted_per_second") or round(usage.get("completion_tokens", 0) / dt, 2)
        prefill_tps = timings.get("prompt_per_second") or 0.0
        ttft_ms = timings.get("prompt_ms") or round(dt * 1000, 1)
        return {
            "reply": resp["choices"][0]["message"]["content"],
            "decode_tps": round(float(decode_tps), 2),
            "prefill_tps": round(float(prefill_tps), 2),
            "ttft_ms": round(float(ttft_ms), 1),
            "prompt_tokens": usage.get("prompt_tokens", 0),
            "completion_tokens": usage.get("completion_tokens", 0),
            "elapsed_s": round(dt, 2),
        }

    def chat_stream(
        self,
        prompt: str,
        system: Optional[str] = None,
        max_tokens: int = 512,
        temperature: float = 0.6,
    ) -> Generator[str, None, None]:
        """Yield tokens in real-time via OpenAI SSE streaming."""
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})

        payload = json.dumps(
            {
                "model": "local",
                "messages": messages,
                "max_tokens": max_tokens,
                "temperature": temperature,
                "stream": True,
            }
        ).encode("utf-8")
        req = urllib.request.Request(
            f"{self.openai_base_url}/chat/completions",
            data=payload,
            headers={"Content-Type": "application/json", "Authorization": f"Bearer {self.api_key}"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=300.0) as resp:
            for raw_line in resp:
                line = raw_line.decode("utf-8", errors="replace").strip()
                if not line.startswith("data: "):
                    continue
                body = line[6:].strip()
                if body == "[DONE]":
                    break
                try:
                    chunk = json.loads(body)
                    delta = chunk["choices"][0].get("delta", {}).get("content")
                    if delta:
                        yield delta
                except Exception:
                    continue


# Backwards-compatible alias
QwenHarnessClient = GenHarnessClient

