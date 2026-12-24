import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from ocr.models import GenerateRequest, build_adapter, list_server_models
from ocr.models.vllm_openai import VLLMOpenAIAdapter


class _Handler(BaseHTTPRequestHandler):
    requests_seen = []
    responses = []

    def log_message(self, *args):  # silence
        pass

    def do_GET(self):
        if self.path == "/v1/models":
            body = json.dumps({"data": [{"id": "qwen3-vl-8b-int4"}]}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(body)
        else:
            self.send_response(404)
            self.end_headers()

    def do_POST(self):
        length = int(self.headers.get("Content-Length", "0"))
        body = json.loads(self.rfile.read(length).decode("utf-8"))
        type(self).requests_seen.append({"path": self.path, "auth": self.headers.get("Authorization"), "body": body})
        code, resp = type(self).responses.pop(0)
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(json.dumps(resp).encode())


@pytest.fixture()
def server():
    _Handler.requests_seen = []
    _Handler.responses = []
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    port = httpd.server_address[1]
    t = threading.Thread(target=httpd.serve_forever, daemon=True)
    t.start()
    try:
        yield f"http://127.0.0.1:{port}/v1"
    finally:
        httpd.shutdown()
        httpd.server_close()


def _req(tmp_path: Path, prompt: str = "full_page_html_v1", text_hint: str = "", mode: str = "image") -> GenerateRequest:
    img = tmp_path / "page.png"
    if not img.exists():
        from PIL import Image

        Image.new("RGB", (20, 20), "white").save(img)
    return GenerateRequest(doc_id="d" * 64, page_no=1, image_path=img, prompt_name=prompt, text_hint=text_hint, input_mode=mode)


def test_vllm_payload_and_response(server, tmp_path):
    _Handler.responses = [(200, {"model": "qwen3-vl-8b-int4", "choices": [{"message": {"content": "<p>Xin chào</p>"}, "finish_reason": "stop"}], "usage": {"prompt_tokens": 100, "completion_tokens": 5, "total_tokens": 105}})]
    models_cfg = {"qwen3-vl-8b-int4": {"backend": "vllm_openai", "model_name": "qwen3-vl-8b-int4", "base_url": server, "max_tokens": 512, "temperature": 0, "extra_body": {"chat_template_kwargs": {"enable_thinking": False}}}}
    adapter = build_adapter("qwen3-vl-8b-int4", models_cfg)
    resp = adapter.generate(_req(tmp_path, text_hint="HÓA ĐƠN SỐ 1", mode="image+text"))
    assert resp.raw_text == "<p>Xin chào</p>"
    assert resp.meta["usage"]["total_tokens"] == 105
    assert resp.meta["finish_reason"] == "stop"
    assert resp.meta["max_tokens"] == 512
    assert "latency_ms" in resp.meta

    seen = _Handler.requests_seen[0]
    assert seen["path"] == "/v1/chat/completions"
    assert seen["auth"] == "Bearer EMPTY"
    body = seen["body"]
    assert body["model"] == "qwen3-vl-8b-int4"
    assert body["max_tokens"] == 512
    assert body["chat_template_kwargs"] == {"enable_thinking": False}
    user = [m for m in body["messages"] if m["role"] == "user"][0]
    assert user["content"][0]["type"] == "image_url"
    assert user["content"][0]["image_url"]["url"].startswith("data:image/png;base64,")
    text = "".join(p.get("text", "") for p in user["content"] if p["type"] == "text")
    assert "HÓA ĐƠN SỐ 1" in text and "<reference>" in text


def test_paddle_prompt_has_no_reference_block(server, tmp_path):
    _Handler.responses = [(200, {"model": "paddleocr-vl-1.5", "choices": [{"message": {"content": "<table><tr><td>A</td></tr></table>"}}]})]
    models_cfg = {"paddleocr-vl-1.5": {"backend": "paddleocr_vl", "model_name": "paddleocr-vl-1.5", "base_url": server}}
    adapter = build_adapter("paddleocr-vl-1.5", models_cfg)
    resp = adapter.generate(_req(tmp_path, prompt="paddle_ocr_v1", text_hint="ignored", mode="image+text"))
    assert "<table>" in resp.raw_text
    body = _Handler.requests_seen[0]["body"]
    # PaddleOCR-VL: ảnh đứng trước, text prompt bắt đầu bằng "OCR:" kèm yêu cầu bảng HTML
    parts = body["messages"][0]["content"]
    assert parts[0]["type"] == "image_url"
    assert parts[1]["type"] == "text"
    assert parts[1]["text"].startswith("OCR:")
    assert "<table>" in parts[1]["text"]
    assert len(body["messages"]) == 1


def test_retry_then_success(server, tmp_path, monkeypatch):
    import ocr.models.vllm_openai as mod

    monkeypatch.setattr(mod.time, "sleep", lambda s: None)
    _Handler.responses = [
        (500, {"error": "busy"}),
        (200, {"model": "m", "choices": [{"message": {"content": "<p>ok</p>"}}]}),
    ]
    cfg = {"backend": "vllm_openai", "model_name": "m", "base_url": server, "max_retries": 3}
    adapter = build_adapter("m", {"m": cfg})
    resp = adapter.generate(_req(tmp_path))
    assert resp.raw_text == "<p>ok</p>"
    assert len(_Handler.requests_seen) == 2


def test_400_not_retried(server, tmp_path):
    _Handler.responses = [(400, {"error": "bad payload"})]
    cfg = {"backend": "vllm_openai", "model_name": "m", "base_url": server, "max_retries": 3}
    adapter = build_adapter("m", {"m": cfg})
    with pytest.raises(RuntimeError, match="HTTP 400"):
        adapter.generate(_req(tmp_path))
    assert len(_Handler.requests_seen) == 1


def test_list_server_models(server):
    assert list_server_models(server) == ["qwen3-vl-8b-int4"]


def test_image_data_url(tmp_path):
    from PIL import Image

    p = tmp_path / "x.png"
    Image.new("RGB", (4, 4), "white").save(p)
    url = VLLMOpenAIAdapter.image_to_data_url(p)
    assert url.startswith("data:image/png;base64,")


def test_finish_reason_length_is_exposed_in_meta(server, tmp_path):
    _Handler.responses = [
        (
            200,
            {
                "model": "m",
                "choices": [{"message": {"content": "<p>đang viết dở"}, "finish_reason": "length"}],
                "usage": {"completion_tokens": 128, "total_tokens": 150},
            },
        )
    ]
    cfg = {"backend": "vllm_openai", "model_name": "m", "base_url": server, "max_tokens": 128}
    adapter = build_adapter("m", {"m": cfg})
    resp = adapter.generate(_req(tmp_path))
    assert resp.meta["finish_reason"] == "length"
    assert resp.meta["max_tokens"] == 128
    assert resp.meta["usage"]["completion_tokens"] == 128
