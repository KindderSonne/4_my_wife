from pathlib import Path

from ocr.classify import classify_document
from ocr.router import Router
from ocr.config import load_routing_config


def _make_scan_pdf(path: Path) -> None:
    from PIL import Image, ImageDraw

    img = Image.new("RGB", (800, 1000), "white")
    d = ImageDraw.Draw(img)
    d.text((40, 40), "HOA DON SCAN", fill="black")
    d.rectangle([40, 100, 700, 400], outline="black")
    img.save(path, "PDF", resolution=150.0)


def _make_native_pdf(path: Path) -> None:
    import pymupdf

    doc = pymupdf.open()
    page = doc.new_page(width=595, height=842)
    page.insert_text((60, 70), "CONTRACT NATIVE TEXT LAYER 2026", fontsize=14)
    page.insert_text((60, 100), "This page has selectable text and a vector ruled table below.", fontsize=10)
    x0, y0, w, h = 60, 140, 400, 60
    for i in range(4):
        page.draw_line((x0, y0 + i * 20), (x0 + w, y0 + i * 20))
    for i in range(6):
        page.draw_line((x0 + i * (w / 5), y0), (x0 + i * (w / 5), y0 + h))
    page.insert_text((70, 156), "A   B   C   D   E   F", fontsize=9)
    doc.save(str(path))
    doc.close()


def _make_hybrid_pdf(path: Path) -> None:
    """Native text + ảnh lớn phủ gần hết trang (bản scan đã OCR sẵn)."""
    from PIL import Image, ImageDraw
    import pymupdf, io

    img = Image.new("RGB", (600, 800), "white")
    d = ImageDraw.Draw(img)
    d.rectangle([20, 20, 580, 780], outline="gray")
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    doc = pymupdf.open()
    page = doc.new_page(width=595, height=842)
    page.insert_image(page.rect, stream=buf.getvalue())
    text = " ".join(["Noi dung van ban da OCR san tren anh scan cua hop dong nay."] * 4)
    page.insert_text((40, 60), text[:120], fontsize=8, render_mode=3)
    page.insert_text((40, 80), text[120:240], fontsize=8, render_mode=3)
    page.insert_text((40, 100), "Them mot dong chu de du 100 ky tu tren trang hybrid nay nua nhe.", fontsize=8, render_mode=3)
    doc.save(str(path))
    doc.close()


def test_classify_scan_native_hybrid(tmp_path: Path):
    scan = tmp_path / "scan.pdf"
    native = tmp_path / "native.pdf"
    hybrid = tmp_path / "hybrid.pdf"
    _make_scan_pdf(scan)
    _make_native_pdf(native)
    _make_hybrid_pdf(hybrid)

    s = classify_document(scan)
    assert len(s) == 1 and s[0].source_type == "scan"
    assert s[0].image_coverage >= 0.9
    assert s[0].text_hint == ""

    n = classify_document(native)
    assert len(n) == 1 and n[0].source_type == "native"
    assert n[0].has_text_layer
    assert n[0].has_table_hint
    assert "CONTRACT" in n[0].text_hint

    h = classify_document(hybrid)
    assert len(h) == 1 and h[0].source_type == "hybrid"


def test_classify_image(tmp_path: Path):
    from PIL import Image

    p = tmp_path / "a.png"
    Image.new("RGB", (300, 400), "white").save(p)
    infos = classify_document(p)
    assert infos[0].source_type == "scan"
    assert infos[0].width_pt == 300 and infos[0].height_pt == 400


def test_router_matches():
    router = Router(load_routing_config())
    from ocr.classify import PageInfo

    def mk(src):
        return PageInfo(1, src, src != "scan", False, 0, 1, 1.0 if src == "scan" else 0.1, 0, 595, 842)

    assert router.route(mk("scan")).model == "paddleocr-vl-1.5"
    assert router.route(mk("scan")).prompt == "paddle_ocr_v1"
    assert router.route(mk("scan")).dpi == 300
    r_native = router.route(mk("native"))
    assert r_native.model == "qwen3-vl-8b-int4"
    assert r_native.input_mode == "image+text"
    assert r_native.dpi == 200
    r_hybrid = router.route(mk("hybrid"))
    assert r_hybrid.model == "qwen3-vl-8b-int4" and r_hybrid.dpi == 250
    # override model/dpi
    r_ov = router.route(mk("scan"), model_override="qwen3-vl-8b-int4", dpi_override=150)
    assert r_ov.model == "qwen3-vl-8b-int4" and r_ov.dpi == 150
