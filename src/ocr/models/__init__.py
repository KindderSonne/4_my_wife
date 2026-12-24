"""Model registry: khởi tạo adapter từ config/models.yaml."""
from __future__ import annotations

from typing import Any

from .base import GenerateRequest, GenerateResponse, ModelAdapter
from .mock import MockAdapter
from .paddleocr_vl import PaddleOCRVLAdapter
from .vllm_openai import VLLMOpenAIAdapter, list_server_models

BACKENDS: dict[str, type[ModelAdapter]] = {
    "vllm_openai": VLLMOpenAIAdapter,
    "paddleocr_vl": PaddleOCRVLAdapter,
    "mock": MockAdapter,
}


def build_adapter(model_id: str, models_config: dict[str, dict[str, Any]]) -> ModelAdapter:
    if model_id not in models_config:
        raise KeyError(f"Model '{model_id}' không có trong config/models.yaml. Có: {sorted(models_config)}")
    cfg = models_config[model_id]
    backend = cfg.get("backend")
    if backend not in BACKENDS:
        raise KeyError(f"Backend '{backend}' không hỗ trợ. Có: {sorted(BACKENDS)}")
    return BACKENDS[backend](model_id, cfg)


__all__ = [
    "GenerateRequest",
    "GenerateResponse",
    "ModelAdapter",
    "build_adapter",
    "list_server_models",
]
