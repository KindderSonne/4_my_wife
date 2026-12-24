from bench.metrics import cell_f1, cer, html_to_text, normalize_text, row_exact, score_document, wer


def test_cer_wer_basic():
    assert cer("hóa đơn", "hóa đơn") == 0
    assert cer("hóa đơn", "") == 1
    assert 0 < cer("hóa đơn giá trị", "hoa don gia tri") < 0.5  # mất dấu
    assert wer("dịch vụ ocr", "dịch vụ ocr") == 0
    # "Hóa" NFD vs NFC phải bằng nhau sau chuẩn hoá
    assert cer("Ho\u0301a \u0111\u01a1n", "Hóa đơn") == 0


def test_html_to_text():
    t = html_to_text("<h1>Hóa đơn</h1><table><tr><td>A</td><td>B</td></tr></table>")
    assert "Hóa đơn" in t and "A" in t and "B" in t
    assert "<" not in t


def test_table_metrics():
    gt = {"headers": ["STT", "Tên"], "rows": [["1", "Gói A"], ["2", "Gói B"]]}
    pred = {"headers": ["STT", "Tên"], "rows": [["1", "Gói A"], ["2", "Gói B"]]}
    assert cell_f1(gt, pred) == 1.0
    assert row_exact(gt, pred) == 1.0
    pred2 = {"headers": ["STT", "Tên"], "rows": [["1", "Gói A"], ["2", "Gói C"]]}
    assert 0 < cell_f1(gt, pred2) < 1
    assert cell_f1(gt, pred2) > 0.5
    assert row_exact(gt, pred2) == 2 / 3  # khớp header + 1/2 dòng dữ liệu
    assert cell_f1(gt, {}) == 0.0


def test_score_document_end_to_end():
    gt = {
        "pages": [
            {"page": 1, "text": "Hóa đơn số 1 Dịch vụ OCR 3.000.000", "tables": [{"headers": ["Tên", "Tiền"], "rows": [["OCR", "3.000.000"]]}]}
        ]
    }
    pred = {
        "pages": [
            {
                "page": 1,
                "html": "<h1>Hóa đơn số 1</h1><p>Dịch vụ OCR 3.000.000</p><table><tr><th>Tên</th><th>Tiền</th></tr><tr><td>OCR</td><td>3.000.000</td></tr></table>",
                "rows_json": [{"headers": ["Tên", "Tiền"], "rows": [["OCR", "3.000.000"]]}],
            }
        ]
    }
    sc = score_document(pred, gt)
    assert sc["cer"] < 0.2
    assert sc["table_cell_f1"] == 1.0
    assert sc["table_row_exact"] == 1.0
    assert sc["pages_done"] == 1
