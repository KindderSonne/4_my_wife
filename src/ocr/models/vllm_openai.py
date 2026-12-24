"""Adapter gọi vLLM qua OpenAI-compatible /chat/completions (không cần thư viện openai)."""
from __future__ import annotations

import base64
import json
import logging
import mimetypes
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

from ..prompts import attach_image, build_messages
from .base import GenerateRequest, GenerateResponse, ModelAdapter

log = logging.getLogger(__name__)


class VLLMOpenAIAdapter(ModelAdapter):
    backend = "vllm_openai"

    def __init__(self, model_id: str, config: dict[str, Any]):
        super().__init__(model_id, config)
        self.base_url = str(self.config.get("base_url", "http://127.0.0.1:8000/v1")).rstrip("/")
        self.model_name = self.config.get("model_name", model_id)
        self.api_key = self.config.get("api_key", "EMPTY")
        self.max_tokens = int(self.config.get("max_tokens", 4096))
        self.temperature = float(self.config.get("temperature", 0.0))
        self.top_p = self.config.get("top_p")
        self.timeout_s = float(self.config.get("timeout_s", 900))
        self.max_retries = int(self.config.get("max_retries", 3))
        self.extra_body = self.config.get("extra_body") or {}

    # -- helpers ---------------------------------------------------------
    @staticmethod
    def image_to_data_url(path: Path) -> str:
        path = Path(path)
        mime = mimetypes.guess_type(path.name)[0] or "image/png"
        data = base64.b64encode(path.read_bytes()).decode("ascii")
        return f"data:{mime};base64,{data}"

    def build_payload(self, req: GenerateRequest) -> dict[str, Any]:
        messages = build_messages(req.prompt_name, req.text_hint, req.input_mode)
        messages = attach_image(messages, self.image_to_data_url(req.image_path))
        payload: dict[str, Any] = {
            "model": self.model_name,
            "messages": messages,
            "max_tokens": self.max_tokens,
            "temperature": self.temperature,
        }
        if self.top_p is not None:
            payload["top_p"] = float(self.top_p)
        payload.update(self.extra_body)
        return payload

    def _post(self, payload: dict[str, Any]) -> dict[str, Any]:
        url = f"{self.base_url}/chat/completions"
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_key}",
        }
        last_err: Exception | None = None
        for attempt in range(1, self.max_retries + 1):
            req = urllib.request.Request(url, data=body, headers=headers, method="POST")
            try:
                with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                    return json.loads(resp.read().decode("utf-8"))
            except urllib.error.HTTPError as e:
                detail = ""
                try:
                    detail = e.read().decode("utf-8", errors="replace")[:500]
                except Exception:
                    pass
                last_err = RuntimeError(f"HTTP {e.code} từ vLLM: {detail}")
                # 4xx (trừ 429) là lỗi payload/model, retry vô ích
                if 400 <= e.code < 500 and e.code != 429:
                    raise last_err
            except (urllib.error.URLError, TimeoutError, ConnectionError, OSError) as e:
                last_err = RuntimeError(f"Không gọi được vLLM tại {url}: {e}")
            if attempt < self.max_retries:
                wait = min(2 ** attempt, 15)
                log.warning("Lỗi gọi vLLM (lần %d/%d): %s. Thử lại sau %ds", attempt, self.max_retries, last_err, wait)
                time.sleep(wait)
        raise RuntimeError(f"Gọi vLLM thất bại sau {self.max_retries} lần: {last_err}")

    # -- main ------------------------------------------------------------
    def generate(self, req: GenerateRequest) -> GenerateResponse:
        payload = self.build_payload(req)
        t0 = time.perf_counter()
        data = self._post(payload)
        latency_ms = int((time.perf_counter() - t0) * 1000)
        try:
            choice = data["choices"][0]
            content = choice["message"]["content"]
        except (KeyError, IndexError, TypeError) as e:
            raise RuntimeError(f"Response vLLM không hợp lệ: {str(data)[:500]}") from e
        if isinstance(content, list):
            # Một số server trả content dạng list parts
            content = "\n".join(p.get("text", "") for p in content if isinstance(p, dict))
        finish_reason = choice.get("finish_reason")
        if finish_reason == "length":
            log.warning(
                "vLLM dừng vì hết max_tokens (model=%s, max_tokens=%s) — output có thể bị cắt",
                self.model_name,
                self.max_tokens,
            )
        usage = data.get("usage") or {}
        meta = {
            "latency_ms": latency_ms,
            "backend": self.backend,
            "served_model": data.get("model", self.model_name),
            "finish_reason": finish_reason,
            "max_tokens": self.max_tokens,
            "usage": {
                "prompt_tokens": usage.get("prompt_tokens"),
                "completion_tokens": usage.get("completion_tokens"),
                "total_tokens": usage.get("total_tokens"),
            },
        }
        return GenerateResponse(raw_text=content or "", meta=meta)


def list_server_models(base_url: str, timeout: float = 10.0) -> list[str]:
    """GET /models để kiểm tra server vLLM đã sẵn sàng chưa."""
    url = base_url.rstrip("/") + "/models"
    with urllib.request.urlopen(url, timeout=timeout) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    return [m.get("id", "") for m in data.get("data", [])]
