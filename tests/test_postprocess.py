from ocr.postprocess import (
    build_page_output,
    clean_raw_output,
    extract_rows_json,
    markdown_tables_to_html,
    normalize_html,
    parse_table_html,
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
