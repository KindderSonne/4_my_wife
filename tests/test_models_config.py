from ocr.config import load_models_config, load_routing_config
from ocr.models import build_adapter
from ocr.models.paddleocr_vl import PaddleOCRVLAdapter
from ocr.models.vllm_openai import VLLMOpenAIAdapter
from ocr.postprocess import extract_rows_json, normalize_html
from ocr.prompts import build_messages, get_prompt


def test_all_model_options_declared():
    models = load_models_config()
    for name in ("paddleocr-vl-1.5", "paddleocr-vl-1.8", "qwen3-vl-8b-int4", "ovisocr3", "mock"):
        assert name in models, name
    assert models["ovisocr3"]["model_name"] == "ovisocr3"
    assert models["ovisocr3"]["prompt"] == "ovisocr3_document_markdown_v1"
    assert models["ovisocr3"]["extra_body"]["chat_template_kwargs"]["enable_thinking"] is False
    assert models["paddleocr-vl-1.8"]["model_name"] == "paddleocr-vl-1.8"
    assert models["paddleocr-vl-1.8"]["backend"] == "paddleocr_vl"
    assert models["paddleocr-vl-1.8"]["prompt"] == "paddle_ocr_v1"
    # Cả PaddleOCR-VL 1.5 và 1.8 dùng chung prompt có yêu cầu bảng HTML, đủ token cho bảng
    for mid in ("paddleocr-vl-1.5", "paddleocr-vl-1.8"):
        assert models[mid]["prompt"] == "paddle_ocr_v1"
        assert models[mid]["max_tokens"] >= 8192
    paddle_prompt = get_prompt("paddle_ocr_v1").user_template
    assert paddle_prompt.startswith("OCR:")
    assert "<table>" in paddle_prompt and "rowspan" in paddle_prompt
    # Mọi prompt khai báo cho model đều tồn tại
    for mid, cfg in models.items():
        if cfg.get("prompt"):
            get_prompt(cfg["prompt"])


def test_adapter_builders_for_new_models():
    models = load_models_config()
    a18 = build_adapter("paddleocr-vl-1.8", models)
    assert isinstance(a18, PaddleOCRVLAdapter)
    assert a18.model_name == "paddleocr-vl-1.8"
    ov = build_adapter("ovisocr3", models)
    assert isinstance(ov, VLLMOpenAIAdapter)
    assert ov.model_name == "ovisocr3"
    assert ov.config["prompt"] == "ovisocr3_document_markdown_v1"


def test_routing_config_still_valid():
    cfg = load_routing_config()
    models = load_models_config()
    assert cfg["routes"]
    for r in cfg["routes"]:
        assert r["model"] in models
        assert r["prompt"] in ("full_page_html_v1", "paddle_ocr_v1", "ovisocr3_document_markdown_v1")
        assert int(r["dpi"]) in (150, 200, 250, 300)


def test_ovisocr3_prompt_messages():
    msgs = build_messages("ovisocr3_document_markdown_v1", text_hint="KHÔNG ĐƯỢC CHÈN", input_mode="image+text")
    assert len(msgs) == 1 and msgs[0]["role"] == "user"
    text = msgs[0]["content"][0]["text"]
    assert text.startswith("Extract all readable content from the image in natural human reading order")
    assert "Format tables as HTML: <table>...</table>" in text
    assert "KHÔNG ĐƯỢC CHÈN" not in text


def test_ovisocr3_markdown_output_to_rows_json():
    raw = (
        "# HÓA ĐƠN GIÁ TRỊ GIA TĂNG\n\n"
        "Số: 0001 — Ngày 24/12/2026\n\n"
        '<img src="images/bbox_100_100_900_300.jpg" />\n\n'
        "| STT | Tên hàng | Thành tiền |\n|---|---|---|\n| 1 | Dịch vụ OCR | 3.000.000 |\n\n"
        "<table><tr><th>Thuế</th><th>Tiền</th></tr><tr><td>GTGT 10%</td><td>300.000</td></tr></table>\n"
    )
    html = normalize_html(raw)
    assert "<h1>HÓA ĐƠN GIÁ TRỊ GIA TĂNG</h1>" in html
    rows, warnings = extract_rows_json(html, page_no=1)
    assert len(rows) == 2
    assert rows[0]["headers"] == ["STT", "Tên hàng", "Thành tiền"]
    assert rows[0]["rows"] == [["1", "Dịch vụ OCR", "3.000.000"]]
    assert rows[1]["headers"] == ["Thuế", "Tiền"]
    assert rows[1]["rows"] == [["GTGT 10%", "300.000"]]
    assert warnings == []
