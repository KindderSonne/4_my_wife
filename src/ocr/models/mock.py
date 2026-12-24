"""Adapter giả để test pipeline trên CPU, không cần GPU/vLLM."""
from __future__ import annotations

import html as html_lib
from typing import Any

from .base import GenerateRequest, GenerateResponse, ModelAdapter


class MockAdapter(ModelAdapter):
    backend = "mock"

    def __init__(self, model_id: str, config: dict[str, Any]):
        super().__init__(model_id, config)
        self.calls: list[tuple[str, int]] = []

    def generate(self, req: GenerateRequest) -> GenerateResponse:
        self.calls.append((req.doc_id, req.page_no))
        title = html_lib.escape((req.text_hint or "").strip().splitlines()[0][:80] if req.text_hint and req.text_hint.strip() else f"Trang {req.page_no}")
        raw = f"""```html
<h1>HÓA ĐƠN GIÁ TRỊ GIA TĂNG</h1>
<p>Số: 000{req.page_no} - Ngày 24/12/2026</p>
<p>{title}</p>
<table data-bbox="[100, 300, 900, 700]">
  <thead>
    <tr><th>STT</th><th>Tên hàng hóa</th><th>Đơn vị</th><th>Số lượng</th><th>Đơn giá</th><th>Thành tiền</th></tr>
  </thead>
  <tbody>
    <tr><td>1</td><td>Dịch vụ OCR tài liệu</td><td>Gói</td><td>2</td><td>1.500.000</td><td>3.000.000</td></tr>
    <tr><td>2</td><td>Hỗ trợ kỹ thuật</td><td>Tháng</td><td>1</td><td>500.000</td><td>500.000</td></tr>
    <tr><td colspan="5"><b>Cộng tiền hàng</b></td><td>3.500.000</td></tr>
    <tr><td rowspan="2" colspan="4"></td><td>Thuế GTGT (10%)</td><td>350.000</td></tr>
    <tr><td>Tổng cộng</td><td>3.850.000</td></tr>
  </tbody>
</table>
```"""
        return GenerateResponse(
            raw_text=raw,
            meta={"latency_ms": 0, "backend": "mock", "served_model": self.model_id, "usage": {}},
        )
