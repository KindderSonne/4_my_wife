"""Lưu trữ bền vững, bất biến, có version cho tài liệu OCR.

Nguyên tắc:
- Manifest JSON trên đĩa (raw/, pages/, runs/) là NGUỒN SỰ THẬT.
- SQLite index.db chỉ là chỉ mục tra cứu, luôn rebuild được từ manifests.
- Kết quả các lần chạy khác nhau (model/prompt) không ghi đè nhau.
- Mọi file ghi qua file tạm rồi os.replace để tránh hỏng khi Colab bị ngắt.
"""
from __future__ import annotations

import csv
import html as html_lib
import json
import logging
import re
import shutil
import sqlite3
import threading
from pathlib import Path
from typing import Any, Iterable

from .classify import SUPPORTED_SUFFIXES
from .ingest import copy_input, page_count
from .utils import atomic_write_text, read_json, sha256_file, utc_now, write_json

log = logging.getLogger(__name__)

_RUN_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,80}$")
_UNSAFE_FILENAME_RE = re.compile(r'[\\/:*?"<>|\x00-\x1f]+')


def _safe_filename(name: str) -> str:
    """Làm sạch tên file để ghi được trên mọi hệ điều hành (giữ chữ có dấu)."""
    cleaned = _UNSAFE_FILENAME_RE.sub("_", name or "")
    cleaned = re.sub(r"\s+", "_", cleaned).strip(" ._")
    return cleaned or "file"


def validate_run_id(run_id: str) -> str:
    if not _RUN_ID_RE.match(run_id or ""):
        raise ValueError(
            "run_id chỉ được gồm chữ, số, dấu . _ - (tối đa 81 ký tự), ví dụ: qwen3-vl-8b-int4"
        )
    return run_id


def page_stem(page_no: int) -> str:
    return f"p{page_no:04d}"


class Storage:
    def __init__(self, data_dir: Path | str, db_path: Path | str | None = None):
        self.data_dir = Path(data_dir).expanduser()
        self.raw_dir = self.data_dir / "raw"
        self.pages_dir = self.data_dir / "pages"
        self.runs_dir = self.data_dir / "runs"
        for d in (self.data_dir, self.raw_dir, self.pages_dir, self.runs_dir):
            d.mkdir(parents=True, exist_ok=True)
        self.db_path = Path(db_path).expanduser() if db_path else self.data_dir / "index.db"
        self._lock = threading.Lock()
        self._conn: sqlite3.Connection | None = None
        self._init_db()

    # ------------------------------------------------------------------ db
    def _connect(self) -> sqlite3.Connection:
        if self._conn is None:
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
            self._conn = sqlite3.connect(str(self.db_path), timeout=30.0, check_same_thread=False)
            self._conn.execute("PRAGMA journal_mode=WAL")
            self._conn.execute("PRAGMA synchronous=NORMAL")
        return self._conn

    def _init_db(self) -> None:
        try:
            with self._lock:
                c = self._connect()
                c.executescript(
                    """
                    CREATE TABLE IF NOT EXISTS documents (
                        doc_id TEXT PRIMARY KEY,
                        sha256 TEXT,
                        filename TEXT,
                        stored_path TEXT,
                        page_count INTEGER,
                        size_bytes INTEGER,
                        registered_at TEXT
                    );
                    CREATE TABLE IF NOT EXISTS runs (
                        run_id TEXT PRIMARY KEY,
                        model TEXT,
                        prompt TEXT,
                        dpi INTEGER,
                        input_mode TEXT,
                        created_at TEXT,
                        updated_at TEXT
                    );
                    CREATE TABLE IF NOT EXISTS pages (
                        run_id TEXT,
                        doc_id TEXT,
                        page_no INTEGER,
                        source_type TEXT,
                        has_table INTEGER,
                        model TEXT,
                        prompt_version TEXT,
                        dpi INTEGER,
                        n_tables INTEGER,
                        n_warnings INTEGER,
                        html_path TEXT,
                        json_path TEXT,
                        updated_at TEXT,
                        PRIMARY KEY (run_id, doc_id, page_no)
                    );
                    CREATE TABLE IF NOT EXISTS tables (
                        run_id TEXT,
                        doc_id TEXT,
                        page_no INTEGER,
                        table_id TEXT,
                        n_rows INTEGER,
                        n_cols INTEGER,
                        PRIMARY KEY (run_id, doc_id, page_no, table_id)
                    );
                    """
                )
                c.commit()
        except sqlite3.Error as e:
            # Index chỉ là phụ; dữ liệu chính vẫn nằm trong manifests
            log.warning("Không khởi tạo được SQLite index tại %s: %s", self.db_path, e)

    def close(self) -> None:
        with self._lock:
            if self._conn is not None:
                try:
                    self._conn.close()
                finally:
                    self._conn = None

    def _idx(self, sql: str, params: tuple = ()) -> None:
        try:
            with self._lock:
                c = self._connect()
                c.execute(sql, params)
                c.commit()
        except sqlite3.Error as e:
            log.warning("Lỗi cập nhật index SQLite: %s", e)

    def rebuild_index(self) -> dict[str, int]:
        """Xoá index và dựng lại từ manifests trên đĩa."""
        with self._lock:
            c = self._connect()
            c.execute("DELETE FROM tables")
            c.execute("DELETE FROM pages")
            c.execute("DELETE FROM runs")
            c.execute("DELETE FROM documents")
            c.commit()

        counts = {"documents": 0, "runs": 0, "pages": 0, "tables": 0}
        for meta_path in sorted(self.raw_dir.glob("*/meta.json")):
            meta = read_json(meta_path)
            self._index_document(meta)
            counts["documents"] += 1
        for run_meta_path in sorted(self.runs_dir.glob("*/meta.json")):
            run_meta = read_json(run_meta_path)
            self._index_run(run_meta)
            counts["runs"] += 1
            run_id = run_meta["run_id"]
            for page_json in sorted((run_meta_path.parent / "docs").glob("*/pages/*.json")):
                result = read_json(page_json)
                self._index_page(run_id, result)
                counts["pages"] += 1
                counts["tables"] += len(result.get("rows_json") or [])
        return counts

    # ------------------------------------------------------------ documents
    def register_document(self, path: Path | str) -> dict[str, Any]:
        path = Path(path).expanduser().resolve()
        if not path.exists():
            raise FileNotFoundError(path)
        if path.suffix.lower() not in SUPPORTED_SUFFIXES:
            raise ValueError(f"Định dạng không hỗ trợ: {path.suffix} ({path.name})")
        doc_id = sha256_file(path)
        raw_dir = self.raw_dir / doc_id
        stored = copy_input(path, raw_dir)
        meta_path = raw_dir / "meta.json"
        if meta_path.exists():
            meta = read_json(meta_path)
        else:
            meta = {
                "doc_id": doc_id,
                "sha256": doc_id,
                "filename": path.name,
                "stored_path": str(stored.relative_to(self.data_dir)),
                "page_count": page_count(path),
                "size_bytes": path.stat().st_size,
                "registered_at": utc_now(),
            }
            write_json(meta_path, meta)
        self._index_document(meta)
        return meta

    def get_document_meta(self, doc_id: str) -> dict[str, Any]:
        return read_json(self.raw_dir / doc_id / "meta.json")

    def source_path(self, doc_id: str) -> Path:
        meta = self.get_document_meta(doc_id)
        return self.data_dir / meta["stored_path"]

    def _index_document(self, meta: dict[str, Any]) -> None:
        self._idx(
            "INSERT OR REPLACE INTO documents(doc_id, sha256, filename, stored_path, page_count, size_bytes, registered_at) "
            "VALUES (?,?,?,?,?,?,?)",
            (
                meta["doc_id"],
                meta.get("sha256", meta["doc_id"]),
                meta.get("filename"),
                meta.get("stored_path"),
                meta.get("page_count", 0),
                meta.get("size_bytes", 0),
                meta.get("registered_at"),
            ),
        )

    # ----------------------------------------------------------------- runs
    def run_dir(self, run_id: str) -> Path:
        return self.runs_dir / validate_run_id(run_id)

    def run_meta_path(self, run_id: str) -> Path:
        return self.run_dir(run_id) / "meta.json"

    def ensure_run(self, run_id: str, meta: dict[str, Any]) -> dict[str, Any]:
        """Tạo run mới hoặc mở run cũ (resume). Không cho đổi model trong cùng run."""
        validate_run_id(run_id)
        path = self.run_meta_path(run_id)
        now = utc_now()
        if path.exists():
            existing = read_json(path)
            if meta.get("model") and existing.get("model") and meta["model"] != existing["model"] and existing["model"] != "auto":
                raise ValueError(
                    f"Run '{run_id}' đã tồn tại với model '{existing['model']}'. "
                    f"Dùng --run-id khác cho model '{meta['model']}'."
                )
            existing.update({k: v for k, v in meta.items() if k not in ("created_at", "model", "prompt") or not existing.get(k)})
            existing["updated_at"] = now
            write_json(path, existing)
            self._index_run(existing)
            return existing
        run_meta = {
            "run_id": run_id,
            "created_at": now,
            "updated_at": now,
            "status": "running",
            **meta,
        }
        write_json(path, run_meta)
        self._index_run(run_meta)
        return run_meta

    def update_run_meta(self, run_id: str, **updates: Any) -> dict[str, Any]:
        path = self.run_meta_path(run_id)
        meta = read_json(path)
        meta.update(updates)
        meta["updated_at"] = utc_now()
        write_json(path, meta)
        self._index_run(meta)
        return meta

    def get_run_meta(self, run_id: str) -> dict[str, Any]:
        return read_json(self.run_meta_path(run_id))

    def list_runs(self) -> list[dict[str, Any]]:
        runs = []
        for p in sorted(self.runs_dir.glob("*/meta.json")):
            try:
                runs.append(read_json(p))
            except Exception:
                continue
        return runs

    def _index_run(self, meta: dict[str, Any]) -> None:
        self._idx(
            "INSERT OR REPLACE INTO runs(run_id, model, prompt, dpi, input_mode, created_at, updated_at) VALUES (?,?,?,?,?,?,?)",
            (
                meta.get("run_id"),
                meta.get("model"),
                meta.get("prompt"),
                meta.get("dpi"),
                meta.get("input_mode"),
                meta.get("created_at"),
                meta.get("updated_at"),
            ),
        )

    # ------------------------------------------------------- run documents
    def doc_dir(self, run_id: str, doc_id: str) -> Path:
        return self.run_dir(run_id) / "docs" / doc_id

    def ensure_run_doc(self, run_id: str, doc_id: str) -> dict[str, Any]:
        doc_meta_src = self.get_document_meta(doc_id)
        d = self.doc_dir(run_id, doc_id)
        for sub in ("raw", "pages"):
            (d / sub).mkdir(parents=True, exist_ok=True)
        meta_path = d / "meta.json"
        if meta_path.exists():
            meta = read_json(meta_path)
        else:
            meta = {
                "doc_id": doc_id,
                "filename": doc_meta_src.get("filename"),
                "page_count": doc_meta_src.get("page_count", 0),
                "source_path": str(self.source_path(doc_id)),
                "created_at": utc_now(),
            }
            write_json(meta_path, meta)
        return meta

    def list_run_docs(self, run_id: str) -> list[dict[str, Any]]:
        docs = []
        for p in sorted((self.run_dir(run_id) / "docs").glob("*/meta.json")):
            try:
                docs.append(read_json(p))
            except Exception:
                continue
        return docs

    # ----------------------------------------------------------------- pages
    def page_json_path(self, run_id: str, doc_id: str, page_no: int) -> Path:
        return self.doc_dir(run_id, doc_id) / "pages" / f"{page_stem(page_no)}.json"

    def page_html_path(self, run_id: str, doc_id: str, page_no: int) -> Path:
        return self.doc_dir(run_id, doc_id) / "pages" / f"{page_stem(page_no)}.html"

    def page_raw_path(self, run_id: str, doc_id: str, page_no: int) -> Path:
        return self.doc_dir(run_id, doc_id) / "raw" / f"{page_stem(page_no)}.txt"

    def load_page_result(self, run_id: str, doc_id: str, page_no: int) -> dict[str, Any] | None:
        p = self.page_json_path(run_id, doc_id, page_no)
        if not p.exists():
            return None
        try:
            return read_json(p)
        except Exception:
            return None

    def save_page_result(self, run_id: str, doc_id: str, page_no: int, result: dict[str, Any], raw_text: str) -> None:
        self.ensure_run_doc(run_id, doc_id)
        atomic_write_text(self.page_raw_path(run_id, doc_id, page_no), raw_text or "")
        atomic_write_text(self.page_html_path(run_id, doc_id, page_no), result.get("html", ""))
        write_json(self.page_json_path(run_id, doc_id, page_no), result)
        self._index_page(run_id, result)

    def _index_page(self, run_id: str, result: dict[str, Any]) -> None:
        doc_id = result["doc_id"]
        page_no = int(result["page"])
        pjson = str(self.page_json_path(run_id, doc_id, page_no))
        phtml = str(self.page_html_path(run_id, doc_id, page_no))
        tables = result.get("rows_json") or []
        self._idx(
            "INSERT OR REPLACE INTO pages(run_id, doc_id, page_no, source_type, has_table, model, prompt_version, dpi, n_tables, n_warnings, html_path, json_path, updated_at) "
            "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (
                run_id,
                doc_id,
                page_no,
                result.get("source_type"),
                int(bool(tables)),
                result.get("model"),
                result.get("prompt_version"),
                (result.get("render") or {}).get("dpi"),
                len(tables),
                len(result.get("warnings") or []),
                phtml,
                pjson,
                utc_now(),
            ),
        )
        try:
            with self._lock:
                c = self._connect()
                c.execute("DELETE FROM tables WHERE run_id=? AND doc_id=? AND page_no=?", (run_id, doc_id, page_no))
                for t in tables:
                    c.execute(
                        "INSERT OR REPLACE INTO tables(run_id, doc_id, page_no, table_id, n_rows, n_cols) VALUES (?,?,?,?,?,?)",
                        (run_id, doc_id, page_no, t.get("table_id"), t.get("n_rows"), t.get("n_cols")),
                    )
                c.commit()
        except sqlite3.Error as e:
            log.warning("Lỗi cập nhật bảng vào index: %s", e)

    def append_error(self, run_id: str, doc_id: str, page_no: int | None, error: str) -> None:
        d = self.doc_dir(run_id, doc_id)
        d.mkdir(parents=True, exist_ok=True)
        line = json.dumps(
            {"ts": utc_now(), "doc_id": doc_id, "page": page_no, "error": error[:4000]},
            ensure_ascii=False,
        )
        with open(d / "errors.jsonl", "a", encoding="utf-8") as f:
            f.write(line + "\n")

    def read_errors(self, run_id: str, doc_id: str) -> list[dict[str, Any]]:
        p = self.doc_dir(run_id, doc_id) / "errors.jsonl"
        if not p.exists():
            return []
        out = []
        with open(p, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    try:
                        out.append(json.loads(line))
                    except Exception:
                        pass
        return out

    def clear_errors(self, run_id: str, doc_id: str) -> None:
        p = self.doc_dir(run_id, doc_id) / "errors.jsonl"
        if p.exists():
            p.unlink()

    # ------------------------------------------------------------ aggregate
    def build_document(self, run_id: str, doc_id: str) -> dict[str, Any]:
        """Ghép các trang đã xong thành document.html + document.json."""
        doc_meta = self.ensure_run_doc(run_id, doc_id)
        run_meta = self.get_run_meta(run_id)
        total = int(doc_meta.get("page_count") or 0)
        pages = []
        for page_no in range(1, total + 1):
            res = self.load_page_result(run_id, doc_id, page_no)
            if res is not None:
                pages.append(res)
        pages.sort(key=lambda r: r["page"])

        doc_json = {
            "schema_version": 1,
            "doc_id": doc_id,
            "run_id": run_id,
            "filename": doc_meta.get("filename"),
            "model": run_meta.get("model"),
            "page_count": total,
            "pages_done": len(pages),
            "updated_at": utc_now(),
            "pages": pages,
        }
        d = self.doc_dir(run_id, doc_id)
        write_json(d / "document.json", doc_json)
        atomic_write_text(d / "document.html", render_document_html(doc_json))
        return doc_json

    def load_document(self, run_id: str, doc_id: str) -> dict[str, Any]:
        return read_json(self.doc_dir(run_id, doc_id) / "document.json")

    def status(self, run_id: str | None = None) -> list[dict[str, Any]]:
        runs = [self.get_run_meta(run_id)] if run_id else self.list_runs()
        out = []
        for rm in runs:
            rid = rm["run_id"]
            docs_info = []
            for dm in self.list_run_docs(rid):
                total = int(dm.get("page_count") or 0)
                done = 0
                tables = 0
                warnings = 0
                for page_no in range(1, total + 1):
                    res = self.load_page_result(rid, dm["doc_id"], page_no)
                    if res is not None:
                        done += 1
                        tables += len(res.get("rows_json") or [])
                        warnings += len(res.get("warnings") or [])
                errors = self.read_errors(rid, dm["doc_id"])
                docs_info.append(
                    {
                        "doc_id": dm["doc_id"],
                        "filename": dm.get("filename"),
                        "pages_done": done,
                        "pages_total": total,
                        "tables": tables,
                        "warnings": warnings,
                        "errors": len(errors),
                    }
                )
            out.append({"run": rm, "docs": docs_info})
        return out

    # --------------------------------------------------------------- export
    def iter_tables(self, run_id: str, doc_ids: Iterable[str] | None = None) -> Iterable[dict[str, Any]]:
        docs = list(doc_ids) if doc_ids is not None else [d["doc_id"] for d in self.list_run_docs(run_id)]
        for doc_id in docs:
            dm = self.ensure_run_doc(run_id, doc_id)
            total = int(dm.get("page_count") or 0)
            for page_no in range(1, total + 1):
                res = self.load_page_result(run_id, doc_id, page_no)
                if res is None:
                    continue
                for t in res.get("rows_json") or []:
                    yield {
                        "run_id": run_id,
                        "doc_id": doc_id,
                        "filename": dm.get("filename"),
                        "page": page_no,
                        "table_id": t.get("table_id"),
                        "n_rows": t.get("n_rows"),
                        "n_cols": t.get("n_cols"),
                        "headers": t.get("headers") or [],
                        "rows": t.get("rows") or [],
                    }

    def export_run(self, run_id: str, out_dir: Path | str, formats: Iterable[str] = ("html", "json", "jsonl")) -> dict[str, Any]:
        out = Path(out_dir).expanduser()
        out.mkdir(parents=True, exist_ok=True)
        formats = {f.strip().lower() for f in formats if f.strip()}
        written: dict[str, list[str]] = {"html": [], "json": [], "jsonl": [], "csv": []}
        doc_ids = [d["doc_id"] for d in self.list_run_docs(run_id)]

        # Tên file xuất = tên file gốc (bỏ tiền tố doc_id/run_id).
        # Nếu 2 tài liệu trong cùng run trùng tên gốc (ở thư mục con khác nhau) thì thêm _2, _3...
        used_bases: set[str] = set()
        entries: list[tuple[str, str, str]] = []  # (doc_id, base, raw_filename)
        for doc_id in doc_ids:
            doc = self.build_document(run_id, doc_id)
            raw_name = Path(doc.get("filename") or doc_id).name
            stem = Path(raw_name).stem or doc_id[:12]
            base = stem
            n = 2
            while base in used_bases:
                base = f"{stem}_{n}"
                n += 1
            used_bases.add(base)
            entries.append((doc_id, base, raw_name))

        for doc_id, base, _raw_name in entries:
            d = self.doc_dir(run_id, doc_id)
            if "html" in formats:
                dst = out / f"{base}.html"
                shutil.copy2(d / "document.html", dst)
                written["html"].append(str(dst))
            if "json" in formats:
                dst = out / f"{base}.document.json"
                shutil.copy2(d / "document.json", dst)
                written["json"].append(str(dst))

        if "jsonl" in formats:
            dst = out / f"{run_id}.tables.jsonl"
            with open(dst, "w", encoding="utf-8") as f:
                for row in self.iter_tables(run_id):
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")
            written["jsonl"].append(str(dst))

        if "csv" in formats:
            csv_dir = out / "csv"
            csv_dir.mkdir(parents=True, exist_ok=True)
            # Giữ tên gốc kèm đuôi file (vd purchase_order_vi.pdf_p1_p1_t1.csv)
            prefix_by_doc = {
                doc_id: f"{base}{Path(raw_name).suffix}" for doc_id, base, raw_name in entries
            }
            for row in self.iter_tables(run_id):
                prefix = prefix_by_doc.get(row["doc_id"], row["doc_id"][:12])
                name = f"{prefix}_p{row['page']}_{row['table_id']}.csv"
                path = csv_dir / _safe_filename(name)
                with open(path, "w", encoding="utf-8-sig", newline="") as f:
                    w = csv.writer(f)
                    w.writerow(row["headers"])
                    w.writerows(row["rows"])
                written["csv"].append(str(path))

        return {"run_id": run_id, "out_dir": str(out), "files": written}


def render_document_html(doc: dict[str, Any]) -> str:
    """Tạo HTML standalone cho toàn tài liệu."""
    title = html_lib.escape(doc.get("filename") or doc.get("doc_id") or "Document")
    sections = []
    for page in doc.get("pages", []):
        body = page.get("html") or ""
        sections.append(
            f'<section class="ocr-page" id="page-{page["page"]}" data-page="{page["page"]}" '
            f'data-source-type="{html_lib.escape(str(page.get("source_type", "")))}">\n{body}\n</section>'
        )
    style = """
body{font-family:Georgia,'Times New Roman',serif;line-height:1.55;max-width:1000px;margin:24px auto;padding:0 16px;color:#111}
.ocr-page{padding:16px 0;border-bottom:2px dashed #ccc}
table{border-collapse:collapse;margin:12px 0;width:100%;font-size:0.95em}
th,td{border:1px solid #666;padding:6px 8px;vertical-align:top;text-align:left}
th{background:#f2f2f2}
.meta{color:#666;font-size:12px;font-family:monospace}
"""
    return (
        "<!DOCTYPE html>\n<html lang=\"vi\">\n<head>\n<meta charset=\"utf-8\">\n"
        f"<title>{title}</title>\n<style>{style}</style>\n</head>\n<body>\n"
        f'<header><h1>{title}</h1>'
        f'<p class="meta">run: {html_lib.escape(str(doc.get("run_id")))} | model: {html_lib.escape(str(doc.get("model")))} '
        f'| pages: {doc.get("pages_done")}/{doc.get("page_count")}</p></header>\n'
        + "\n".join(sections)
        + "\n</body>\n</html>\n"
    )
