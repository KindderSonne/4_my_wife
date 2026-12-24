"""Interface chung cho các model adapter."""
from __future__ import annotations

import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class GenerateRequest:
    doc_id: str
    page_no: int
    image_path: Path
    prompt_name: str
    text_hint: str = ""
    input_mode: str = "image"
    page_info: dict[str, Any] = field(default_factory=dict)


@dataclass
class GenerateResponse:
    raw_text: str
    meta: dict[str, Any] = field(default_factory=dict)


class ModelAdapter(ABC):
    def __init__(self, model_id: str, config: dict[str, Any]):
        self.model_id = model_id
        self.config = config or {}

    @abstractmethod
    def generate(self, req: GenerateRequest) -> GenerateResponse:
        raise NotImplementedError

    def _timed(self, fn, *args, **kwargs):
        t0 = time.perf_counter()
        res = fn(*args, **kwargs)
        res.meta.setdefault("latency_ms", int((time.perf_counter() - t0) * 1000))
        return res
