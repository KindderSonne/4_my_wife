import json
import re
import shutil
from pathlib import Path

import pytest

from ocr.config import load_models_config, load_routing_config
from ocr.pipeline import Pipeline, RunOptions
from ocr.storage import Storage
from scripts.make_samples import make_contract_native, make_invoice_image, make_scan_pdf


@pytest.fixture()
def samples(tmp_path: Path) -> Path:
    out = tmp_path / "samples"
    out.mkdir()
    make_invoice_image(out / "invoice_image.png")
    make_scan_pdf(out / "invoice_scan.pdf", out / "invoice_image.png")
    make_contract_native(out / "contract_native.pdf")
    return out


def _run(data_dir: Path, inputs, run_id: str, force: bool = False, model: str = "mock"):
    storage = Storage(data_dir, data_dir / "index.db")
    opts = RunOptions(run_id=run_id, model=model, workers=1, force=force)
    pipe = Pipeline(storage, load_models_config(), load_routing_config(), opts)
    return storage, pipe.run(inputs, progress=lambda *a, **k: None)


def test_pipeline_mock_end_to_end(tmp_path: Path, samples: Path):
    data = tmp_path / "data"
    storage, stats = _run(data, [samples], "mock-run")
    assert stats["files"] == 3
    assert stats["pages_done"] == 4  # scan pdf 1 + native pdf 2 + image 1
    assert stats["pages_failed"] == 0
    assert stats["tables"] == 4
    assert stats["pages_skipped"] == 0

    # Cấu trúc thư mục trên đĩa
    run_dir = data / "runs" / "mock-run"
    assert (run_dir / "meta.json").exists()
    docs = storage.list_run_docs("mock-run")
    assert len(docs) == 3
    for d in docs:
        dd = run_dir / "docs" / d["doc_id"]
        assert (dd / "document.html").exists()
        assert (dd / "document.json").exists()
        for p in range(1, d["page_count"] + 1):
            assert (dd / "pages" / f"p{p:04d}.html").exists()
            assert (dd / "pages" / f"p{p:04d}.json").exists()
            assert (dd / "raw" / f"p{p:04d}.txt").exists()

    # Kiểm tra schema + rows_json của 1 trang
    all_docs = {}
    for d in docs:
        doc = storage.load_document("mock-run", d["doc_id"])
        all_docs[d["filename"]] = doc
    inv = all_docs["invoice_scan.pdf"]
    assert inv["pages_done"] == 1 and inv["page_count"] == 1
    page = inv["pages"][0]
    assert page["schema_version"] == 1
    assert page["source_type"] == "scan"
    assert page["model"] == "mock"
    assert page["prompt_version"] == "full_page_html_v1"
    assert page["render"]["dpi"] == 300  # route scan dpi 300; model override lấy prompt của mock
    assert "<table" in page["html"] and "HÓA ĐƠN" in page["html"]
    t = page["rows_json"][0]
    assert t["table_id"] == "p1_t1"
    assert t["n_cols"] == 6
    assert t["n_rows"] == 6
    assert t["headers"][1] == "Tên hàng hóa"
    assert t["rows"][0][5] == "3.000.000"
    assert t["rows"][2][0] == "Cộng tiền hàng"
    assert t["rows"][3][4] == "Thuế GTGT (10%)"
    assert t["rows"][4][4] == "Tổng cộng"
    assert t["bbox"] == [100, 300, 900, 700]

    contract = all_docs["contract_native.pdf"]
    assert contract["page_count"] == 2 and contract["pages_done"] == 2
    assert [p["page"] for p in contract["pages"]] == [1, 2]

    # SQLite index có dữ liệu
    c = storage._connect()
    assert c.execute("SELECT COUNT(*) FROM documents").fetchone()[0] == 3
    assert c.execute("SELECT COUNT(*) FROM pages WHERE run_id='mock-run'").fetchone()[0] == 4
    assert c.execute("SELECT COUNT(*) FROM tables WHERE run_id='mock-run'").fetchone()[0] == 4
    storage.close()


def test_resume_and_partial_heal(tmp_path: Path, samples: Path):
    data = tmp_path / "data"
    storage, stats1 = _run(data, [samples / "contract_native.pdf"], "resume-run")
    assert stats1["pages_done"] == 2
    doc_id = storage.list_run_docs("resume-run")[0]["doc_id"]

    # Chạy lại: bỏ qua toàn bộ
    storage2, stats2 = _run(data, [samples / "contract_native.pdf"], "resume-run")
    assert stats2["pages_done"] == 0
    assert stats2["pages_skipped"] == 2
    storage2.close()

    # Xoá kết quả trang 2 (giả lập Colab ngắt giữa chừng) -> chỉ làm lại trang 2
    p2 = data / "runs" / "resume-run" / "docs" / doc_id / "pages" / "p0002.json"
    p2.unlink()
    storage3, stats3 = _run(data, [samples / "contract_native.pdf"], "resume-run")
    assert stats3["pages_done"] == 1
    assert stats3["pages_skipped"] == 1
    assert p2.exists()
    storage3.close()


def test_model_change_in_same_run_rejected(tmp_path: Path, samples: Path):
    data = tmp_path / "data"
    storage, _ = _run(data, [samples / "invoice_image.png"], "same-run")
    storage.close()
    with pytest.raises(ValueError):
        _run(data, [samples / "invoice_image.png"], "same-run", model="paddleocr-vl-1.5")


def test_rebuild_index_and_export(tmp_path: Path, samples: Path):
    data = tmp_path / "data"
    storage, _ = _run(data, [samples], "export-run")
    (data / "index.db").unlink(missing_ok=True)
    storage.close()

    storage = Storage(data, data / "index.db")
    counts = storage.rebuild_index()
    assert counts["documents"] == 3
    assert counts["runs"] == 1
    assert counts["pages"] == 4
    assert counts["tables"] == 4

    out = tmp_path / "out"
    res = storage.export_run("export-run", out, formats=["html", "json", "jsonl", "csv"])
    assert len(res["files"]["html"]) == 3
    assert len(res["files"]["json"]) == 3
    assert len(res["files"]["jsonl"]) == 1
    assert len(res["files"]["csv"]) == 4
    # Tên file xuất = tên file gốc, KHÔNG có tiền tố doc_id/run_id
    assert sorted(Path(p).name for p in res["files"]["html"]) == [
        "contract_native.html",
        "invoice_image.html",
        "invoice_scan.html",
    ]
    assert sorted(Path(p).name for p in res["files"]["json"]) == [
        "contract_native.document.json",
        "invoice_image.document.json",
        "invoice_scan.document.json",
    ]
    csv_names = sorted(Path(p).name for p in res["files"]["csv"])
    assert "invoice_scan.pdf_p1_p1_t1.csv" in csv_names
    assert all(not re.match(r"^[0-9a-f]{12}_", n) for n in csv_names)
    jsonl = Path(res["files"]["jsonl"][0]).read_text(encoding="utf-8").strip().splitlines()
    rows = [json.loads(x) for x in jsonl]
    assert len(rows) == 4
    assert rows[0]["headers"][0] == "STT"
    html_file = Path(res["files"]["html"][0]).read_text(encoding="utf-8")
    assert "<!DOCTYPE html>" in html_file and "<table" in html_file

    # status phản ánh đúng
    st = storage.status("export-run")
    assert len(st) == 1
    assert sum(d["pages_done"] for d in st[0]["docs"]) == 4
    storage.close()


def test_export_same_original_filename_gets_unique_suffix(tmp_path: Path):
    a = tmp_path / "a"
    b = tmp_path / "b"
    a.mkdir()
    b.mkdir()
    make_invoice_image(a / "hoa_don.png", width=1240, height=1754)
    make_invoice_image(b / "hoa_don.png", width=1000, height=1400)

    data = tmp_path / "data"
    storage, stats = _run(data, [a / "hoa_don.png", b / "hoa_don.png"], "dup-run")
    assert stats["pages_done"] == 2
    out = tmp_path / "out"
    res = storage.export_run("dup-run", out, formats=["html", "json", "csv"])
    assert sorted(Path(p).name for p in res["files"]["html"]) == ["hoa_don.html", "hoa_don_2.html"]
    assert sorted(Path(p).name for p in res["files"]["json"]) == [
        "hoa_don.document.json",
        "hoa_don_2.document.json",
    ]
    assert sorted(Path(p).name for p in res["files"]["csv"]) == [
        "hoa_don.png_p1_p1_t1.csv",
        "hoa_don_2.png_p1_p1_t1.csv",
    ]
    storage.close()


def test_cli_run_status_export(tmp_path: Path, samples: Path, monkeypatch, capsys):
    from ocr.cli import main

    data = tmp_path / "data"
    monkeypatch.setenv("OCR_DATA_DIR", str(data))
    monkeypatch.setenv("OCR_DB_PATH", str(data / "index.db"))

    rc = main(["run", str(samples), "--run-id", "cli-run", "--model", "mock", "--workers", "2"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "TỔNG KẾT" in out and "trang mới=4" in out

    rc = main(["status", "--run-id", "cli-run"])
    assert rc == 0
    assert "cli-run" in capsys.readouterr().out

    rc = main(["export", "--run-id", "cli-run", "--out", str(tmp_path / "exp"), "--formats", "jsonl"])
    assert rc == 0
    exp = capsys.readouterr().out
    assert "jsonl" in exp

    rc = main(["classify", str(samples / "invoice_scan.pdf")])
    assert rc == 0
    assert "scan" in capsys.readouterr().out

    rc = main(["run", str(samples / "invoice_image.png"), "--run-id", "bad-model-run", "--model", "khong-co"])
    assert rc == 2


def test_missing_input_returns_error(tmp_path: Path, monkeypatch, capsys):
    from ocr.cli import main

    data = tmp_path / "data"
    monkeypatch.setenv("OCR_DATA_DIR", str(data))
    monkeypatch.setenv("OCR_DB_PATH", str(data / "index.db"))
    rc = main(["run", str(tmp_path / "nothing_here"), "--run-id", "x", "--model", "mock"])
    assert rc == 2
