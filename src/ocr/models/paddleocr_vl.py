"""Adapter cho PaddleOCR-VL 1.5 phục vụ qua vLLM.

PaddleOCR-VL dùng prompt tác vụ ngắn ("OCR:") và trả về markdown/HTML.
Phần chuyển đổi markdown table -> HTML và parse rows_json nằm ở postprocess.
"""
from __future__ import annotations

from typing import Any

from .vllm_openai import VLLMOpenAIAdapter


class PaddleOCRVLAdapter(VLLMOpenAIAdapter):
    backend = "paddleocr_vl"

    def __init__(self, model_id: str, config: dict[str, Any]):
        merged = dict(config or {})
        merged.setdefault("temperature", 0.0)
        merged.setdefault("max_tokens", 6144)
        super().__init__(model_id, merged)
