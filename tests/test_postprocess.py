from ocr.postprocess import (
    build_page_output,
    clean_raw_output,
    extract_rows_json,
    html_plain_text,
    markdown_tables_to_html,
    normalize_html,
    parse_table_html,
    strip_data_uri_images,
)


def test_clean_fence_and_think():
    raw = "```html\n<p>Xin chào</p>\n```"
    out = clean_raw_output(raw)
    assert out == "<p>Xin chào</p>"


def test_clean_leading_commentary():
    raw = "Here is the HTML:\n<table><tr><td>A</td></tr></table>"
    out = normalize_html(raw)
    assert out.startswith("<table")
    assert "Here is" not in out


def test_markdown_table_to_html_and_rows():
    md = "| STT | Ten | So tien |\n|---|:---:|---:|\n| 1 | Goi A | 100 |\n| 2 | Goi B | 200 |"
    html = normalize_html(md)
    assert "<table>" in html and "<th>STT</th>" in html
    rows, warnings = extract_rows_json(html, page_no=2)
    assert len(rows) == 1
    t = rows[0]
    assert t["table_id"] == "p2_t1"
    assert t["headers"] == ["STT", "Ten", "So tien"]
    assert t["rows"] == [["1", "Goi A", "100"], ["2", "Goi B", "200"]]
    assert warnings == []


def test_rows_json_rowspan_colspan():
    html = """
    <table data-bbox="[10, 20, 300, 400]">
      <thead><tr><th>STT</th><th>Mat hang</th><th>SL</th><th>Tien</th></tr></thead>
      <tbody>
        <tr><td>1</td><td>A</td><td>2</td><td>100</td></tr>
        <tr><td colspan="3">Cong</td><td>200</td></tr>
        <tr><td rowspan="2">2</td><td>B</td><td rowspan="2">1</td><td>300</td></tr>
        <tr><td>C</td><td>400</td></tr>
      </tbody>
    </table>
    """
    rows, warnings = extract_rows_json(html, page_no=1)
    assert len(rows) == 1
    t = rows[0]
    assert t["n_rows"] == 5
    assert t["n_cols"] == 4
    assert t["bbox"] == [10, 20, 300, 400]
    assert t["headers"] == ["STT", "Mat hang", "SL", "Tien"]
    # colspan expanded
    assert t["rows"][1] == ["Cong", "", "", "200"]
    # rowspan: ô "2" giữ ở dòng dưới, ô SL "1" giữ ở dòng dưới
    assert t["rows"][2] == ["2", "B", "1", "300"]
    assert t["rows"][3] == ["", "C", "", "400"]
    cells = {(c["r"], c["c"]): c for c in t["cells"]}
    assert cells[(3, 0)]["rowspan"] == 2 and cells[(3, 0)]["colspan"] == 1
    assert cells[(2, 0)]["colspan"] == 3
    assert warnings == []


def test_ragged_table_warning():
    html = '<table><tr><th>A</th><th>B</th><th>C</th></tr><tr><td>1</td><td>2</td></tr></table>'
    rows, warnings = extract_rows_json(html, page_no=1)
    assert rows[0]["n_cols"] == 3
    assert rows[0]["rows"] == [["1", "2", ""]]
    assert any("không đều" in w for w in warnings)


def test_script_style_removed():
    raw = "<style>td{color:red}</style><script>alert(1)</script><p>OK</p>"
    out = normalize_html(raw)
    assert "<script" not in out and "<style" not in out
    assert "<p>OK</p>" in out


def test_nfc_normalization():
    decomposed = "Ho\u0301a \u0111\u01a1n"  # "Hóa đơn" dạng NFD
    html = f"<p>{decomposed}</p>"
    out = normalize_html(html)
    assert "Hóa đơn" in out


def test_plain_markdown_to_paragraphs():
    out = normalize_html("Dòng một\nDòng hai\n\nĐoạn hai")
    assert out == "<p>Dòng một Dòng hai</p>\n<p>Đoạn hai</p>"


def test_build_page_output_empty_warns():
    res = build_page_output(
        "   ",
        doc_id="d" * 64,
        page_no=1,
        source_type="scan",
        model="m",
        prompt="p",
        dpi=200,
        width=100,
        height=100,
    )
    assert res["rows_json"] == []
    assert res["schema_version"] == 1
    assert any("rỗng" in w for w in res["warnings"])


def test_pipe_not_confused_by_leading_commentary():
    raw = "Here is the result:\n<p>Hello</p>"
    assert normalize_html(raw) == "<p>Hello</p>"
    md_out = markdown_tables_to_html("| a | b |\n|---|---|\n| 1 | 2 |")
    assert "<td>1</td>" in md_out


def test_markdown_table_with_blank_lines_inside_is_fully_parsed():
    # Đúng kiểu raw PaddleOCR-VL 1.5 trên sales_contract_mixed.pdf p1:
    # có dòng trống giữa "Package 01" và các dòng 1, 2, 3; dòng cuối thiếu "|".
    raw = (
        "SALES CONTRACT\n\n"
        "| No | Description of Goods | Quantity | Unit | Unit Price (USD) | Amount (USD) |\n"
        "|-------------------|------------------|------------------|------------------|------------------|------------------|\n"
        "| Package 01  |  |  |  |  |  |\n"
        "\n"
        "| 1 | Industrial Air Compressor Model: AC-750X | 4 | set | 12,500.00 | 50,000.00 |\n"
        "| 2 | Refrigerated Air Dryer Model: RD-200 | 2 | set | 3,250.00 | 6,500.00 |\n"
        "| 3 | Spare Filter Kit Model: FK-12 | 20 | pcs | 75.00 | 1,500.00\n"
        "\n"
        "Total CIP Hanoi, Incoterms 2020\n"
    )
    html = normalize_html(raw)
    assert "| 1 |" not in html and "| 2 |" not in html
    rows, warnings = extract_rows_json(html, page_no=1)
    assert warnings == []
    assert len(rows) == 1
    t = rows[0]
    assert t["headers"] == ["No", "Description of Goods", "Quantity", "Unit", "Unit Price (USD)", "Amount (USD)"]
    assert t["n_rows"] == 5  # Package 01 + 3 mặt hàng (dòng thiếu | cuối vẫn parse)
    assert t["rows"][1] == ["1", "Industrial Air Compressor Model: AC-750X", "4", "set", "12,500.00", "50,000.00"]
    assert t["rows"][3][1] == "Spare Filter Kit Model: FK-12"
    assert "<p>Total CIP Hanoi, Incoterms 2020</p>" in html


def test_markdown_two_tables_separated_by_blank_line_stay_separate():
    raw = (
        "| A | B |\n|---|---|\n| 1 | 2 |\n\n"
        "| X | Y |\n|---|---|\n| 3 | 4 |\n"
    )
    rows, warnings = extract_rows_json(normalize_html(raw), page_no=1)
    assert warnings == []
    assert len(rows) == 2
    assert rows[0]["headers"] == ["A", "B"] and rows[0]["rows"] == [["1", "2"]]
    assert rows[1]["headers"] == ["X", "Y"] and rows[1]["rows"] == [["3", "4"]]


def test_paddle_style_markdown_plus_html_table():
    raw = (
        "### HÓA ĐƠN GIÁ TRỊ GIA TĂNG\n"
        "Số: 0001\n\n"
        "- Dịch vụ OCR\n"
        "- Hỗ trợ kỹ thuật\n\n"
        "<table><tr><th>Tên</th><th>Tiền</th></tr><tr><td>OCR</td><td>100</td></tr></table>\n"
        "Cảm ơn quý khách."
    )
    out = normalize_html(raw)
    assert "<h3>HÓA ĐƠN GIÁ TRỊ GIA TĂNG</h3>" in out
    assert "<p>Số: 0001</p>" in out
    assert "<ul>" in out and "<li>Dịch vụ OCR</li>" in out
    assert "<table><tr><th>Tên</th>" in out
    assert "<p>Cảm ơn quý khách.</p>" in out
    rows, warnings = extract_rows_json(out, 1)
    assert len(rows) == 1
    assert rows[0]["headers"] == ["Tên", "Tiền"]
    assert rows[0]["rows"] == [["OCR", "100"]]
    assert warnings == []


def test_plain_text_before_table_is_kept():
    raw = "HÓA ĐƠN\n<table><tr><td>A</td></tr></table>"
    out = normalize_html(raw)
    assert "<p>HÓA ĐƠN</p>" in out
    assert "Here is" not in out


def _page(raw: str, source_type: str = "scan", meta: dict | None = None) -> dict:
    return build_page_output(
        raw,
        doc_id="d" * 64,
        page_no=1,
        source_type=source_type,
        model="qwen3-vl-8b-int4",
        prompt="full_page_html_v1",
        dpi=300,
        width=2550,
        height=3300,
        meta=meta or {},
    )


def test_truncated_base64_img_output_is_stripped_and_warned():
    # Tái hiện đúng lỗi Qwen3-VL: chèn logo base64 rồi bị cắt vì hết max_tokens.
    payload = "iVBORw0KGgoAAAANSUhEUg" * 400
    raw = '<div class="document-header">\n  <div class="logo">\n    <img src="data:image/png;base64,' + payload
    res = _page(
        raw,
        source_type="scan",
        meta={
            "finish_reason": "length",
            "max_tokens": 6144,
            "usage": {"completion_tokens": 6144, "total_tokens": 14627},
        },
    )
    assert res["rows_json"] == []
    assert "iVBOR" not in res["html"] and "base64" not in res["html"]
    warnings = " | ".join(res["warnings"])
    assert "rỗng" in warnings
    assert "data URI" in warnings
    assert "thẻ HTML bị cắt" in warnings
    assert "max_tokens" in warnings


def test_complete_data_uri_img_removed_without_truncation_warning():
    raw = (
        "<p>HÓA ĐƠN GIÁ TRỊ GIA TĂNG số 0001 ngày 24/12/2026, tổng tiền 3.850.000 VNĐ.</p>"
        '<img src="data:image/png;base64,AAAA" alt="logo">'
        "<p>Cảm ơn quý khách.</p>"
    )
    res = _page(
        raw,
        meta={"finish_reason": "stop", "max_tokens": 6144, "usage": {"completion_tokens": 40}},
    )
    assert "data:image" not in res["html"] and "AAAA" not in res["html"]
    assert "HÓA ĐƠN" in res["html"]
    assert any("data URI" in w for w in res["warnings"])
    assert not any("bị cắt" in w for w in res["warnings"])
    assert not any("rỗng" in w for w in res["warnings"])


def test_valid_page_has_no_warnings():
    raw = "<h1>HÓA ĐƠN</h1><p>Số 0001 ngày 24/12/2026, tổng tiền 3.850.000 VNĐ.</p>"
    res = _page(
        raw,
        source_type="native",
        meta={"finish_reason": "stop", "max_tokens": 6144, "usage": {"completion_tokens": 35}},
    )
    assert res["warnings"] == []


def test_dangling_table_and_token_budget_warn():
    raw = "<p>HÓA ĐƠN GIÁ TRỊ GIA TĂNG</p><table><tr><td"
    res = _page(raw, source_type="native", meta={"finish_reason": "length"})
    joined = " | ".join(res["warnings"])
    assert "thẻ HTML bị cắt" in joined
    assert "hết max_tokens" in joined
    assert "không parse được bảng" in joined
    # Không bị payload thẻ dở dang đánh lừa thành "có chữ"
    assert html_plain_text("abc <div " + "A" * 5000) == "abc"


def test_completion_tokens_at_limit_without_finish_reason_warns():
    res = _page(
        "<p>Nội dung trang scan đủ dài để không bị cảnh báo quá ngắn.</p>",
        meta={"max_tokens": 100, "usage": {"completion_tokens": 100}},
    )
    assert any("có thể bị cắt" in w for w in res["warnings"])


def test_strip_data_uri_images_variants():
    assert strip_data_uri_images('<img src="data:image/png;base64,QUJD">x') == "x"
    assert strip_data_uri_images("![logo](data:image/png;base64,QUJD)abc") == "abc"
    assert strip_data_uri_images('<p>ok</p><img src="data:image/jpeg;base64,AAAA') == "<p>ok</p>"
    # Ảnh tham chiếu đường dẫn bình thường (OvisOCR3) không bị xoá
    kep = '<img src="images/bbox_100_100_900_300.jpg" />'
    assert strip_data_uri_images(kep) == kep
