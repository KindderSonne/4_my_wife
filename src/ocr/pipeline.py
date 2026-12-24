"""Pipeline OCR: phân loại trang -> routing -> render -> gọi VLM -> postprocess -> lưu trữ."""
from __future__ import annotations

import logging
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .classify import SUPPORTED_SUFFIXES, PageInfo, classify_document
from .ingest import render_pages
from .models import GenerateRequest, ModelAdapter, build_adapter
from .postprocess import build_page_output
from .router import Route, Router
from .storage import Storage
from .utils import read_json, utc_now, write_json

log = logging.getLogger(__name__)


@dataclass
class RunOptions:
    run_id: str
    model: str | None = None  # None/"auto": dùng routing từng trang
    prompt: str | None = None
    dpi: int | None = None
    input_mode: str | None = None
    workers: int = 1
    force: bool = False
    recurse: bool = True
    tag: str = ""

    @property
    def auto_model(self) -> bool:
        return not self.model or self.model == "auto"


def collect_inputs(paths: list[Path | str], recurse: bool = True) -> list[Path]:
    out: list[Path] = []
    seen: set[Path] = set()
    for raw in paths:
        p = Path(raw).expanduser().resolve()
        if p.is_dir():
            it = p.rglob("*") if recurse else p.glob("*")
            for f in sorted(it):
                if f.is_file() and f.suffix.lower() in SUPPORTED_SUFFIXES and f.name not in seen:
                    if any(part.startswith(".") for part in f.relative_to(p).parts):
                        continue
                    seen.add(f.name)
                    out.append(f)
        elif p.is_file():
            if p.suffix.lower() not in SUPPORTED_SUFFIXES:
                raise ValueError(f"Định dạng không hỗ trợ: {p}")
            if p not in seen:
                seen.add(p)
                out.append(p)
        else:
            raise FileNotFoundError(p)
    return out


class Pipeline:
    def __init__(
        self,
        storage: Storage,
        models_config: dict[str, dict[str, Any]],
        routing_config: dict[str, Any],
        options: RunOptions,
    ):
        self.storage = storage
        self.models_config = models_config
        self.router = Router(routing_config)
        self.options = options
        self._adapters: dict[str, ModelAdapter] = {}

    # ------------------------------------------------------------- adapters
    def get_adapter(self, model_id: str) -> ModelAdapter:
        if model_id not in self._adapters:
            self._adapters[model_id] = build_adapter(model_id, self.models_config)
        return self._adapters[model_id]

    # -------------------------------------------------------------- helpers
    def pages_info(self, doc_id: str, source: Path, force: bool = False) -> list[PageInfo]:
        cache = self.storage.raw_dir / doc_id / "pages_info.json"
        if cache.exists() and not force:
            try:
                raw = read_json(cache)
                return [PageInfo(**item) for item in raw]
            except Exception:
                pass
        infos = classify_document(source)
        write_json(cache, [i.to_dict() for i in infos])
        return infos

    def _route_for(self, info: PageInfo) -> Route:
        o = self.options
        route = self.router.route(
            info,
            model_override=None if o.auto_model else o.model,
            prompt_override=o.prompt,
            dpi_override=o.dpi,
            input_mode_override=o.input_mode,
        )
        # Khi ép model từ CLI mà không ép prompt: lấy prompt mặc định của model đó
        if not o.auto_model and not o.prompt and route.model in self.models_config:
            cfg_prompt = self.models_config[route.model].get("prompt")
            if cfg_prompt:
                route.prompt = cfg_prompt
        if not route.prompt:
            route.prompt = self.models_config.get(route.model, {}).get("prompt", "full_page_html_v1")
        if route.model not in self.models_config:
            raise KeyError(f"Route '{route.name}' dùng model '{route.model}' chưa khai báo trong config/models.yaml")
        # Kiểm tra sớm prompt tồn tại
        from .prompts import get_prompt

        get_prompt(route.prompt)
        return route

    def _clear_page_error(self, run_id: str, doc_id: str, page_no: int) -> None:
        errs = self.storage.read_errors(run_id, doc_id)
        if not errs:
            return
        keep = [e for e in errs if e.get("page") != page_no]
        if len(keep) == len(errs):
            return
        p = self.storage.doc_dir(run_id, doc_id) / "errors.jsonl"
        with open(p, "w", encoding="utf-8") as f:
            for e in keep:
                import json

                f.write(json.dumps(e, ensure_ascii=False) + "\n")

    # ------------------------------------------------------------------ run
    def run(self, inputs: list[Path | str], progress: Any = print) -> dict[str, Any]:
        o = self.options
        run_meta_in = {
            "model": "auto" if o.auto_model else o.model,
            "prompt": o.prompt or "routing" if o.auto_model else (o.prompt or self.models_config.get(o.model or "", {}).get("prompt", "routing")),
            "dpi": o.dpi,
            "input_mode": o.input_mode or "routing",
            "tag": o.tag,
            "options": {"workers": o.workers, "recurse": o.recurse},
        }
        self.storage.ensure_run(o.run_id, run_meta_in)
        files = collect_inputs(inputs, recurse=o.recurse)
        if not files:
            raise FileNotFoundError("Không tìm thấy file PDF/ảnh nào trong đường dẫn đã cho")

        stats: dict[str, Any] = {
            "run_id": o.run_id,
            "files": len(files),
            "docs_processed": 0,
            "pages_done": 0,
            "pages_skipped": 0,
            "pages_failed": 0,
            "tables": 0,
            "warnings": 0,
            "errors": [],
        }
        t_start = time.perf_counter()
        for file_idx, path in enumerate(files, start=1):
            self._run_file(path, file_idx, len(files), stats, progress)
        stats["elapsed_s"] = round(time.perf_counter() - t_start, 2)
        try:
            self.storage.update_run_meta(
                o.run_id,
                status="completed_with_errors" if stats["pages_failed"] else "completed",
                last_run_at=utc_now(),
                last_stats={k: v for k, v in stats.items() if k != "errors"},
            )
        except Exception:
            pass
        return stats

    def _run_file(self, path: Path, file_idx: int, file_total: int, stats: dict[str, Any], progress: Any) -> None:
        o = self.options
        doc_meta = self.storage.register_document(path)
        doc_id = doc_meta["doc_id"]
        filename = doc_meta.get("filename", path.name)
        total_pages = int(doc_meta.get("page_count") or 0)
        self.storage.ensure_run_doc(o.run_id, doc_id)
        source = self.storage.source_path(doc_id)
        prefix = f"[{file_idx}/{file_total}] {filename} ({doc_id[:10]})"

        try:
            infos = self.pages_info(doc_id, source)
        except Exception as e:
            msg = f"Không phân loại được tài liệu: {e}"
            log.exception(msg)
            self.storage.append_error(o.run_id, doc_id, None, msg)
            stats["pages_failed"] += max(total_pages, 1)
            stats["errors"].append({"doc": filename, "page": None, "error": msg})
            return

        # Xác định route cho từng trang (dùng cache nếu có)
        routes: dict[int, Route] = {}
        for info in infos:
            routes[info.page_no] = self._route_for(info)

        # Trang đã xong -> bỏ qua (resume)
        pending: list[int] = []
        for info in infos:
            if not o.force and self.storage.load_page_result(o.run_id, doc_id, info.page_no) is not None:
                stats["pages_skipped"] += 1
            else:
                pending.append(info.page_no)
        if not pending:
            doc = self.storage.build_document(o.run_id, doc_id)
            stats["docs_processed"] += 1
            progress(f"{prefix}: đã xong từ trước ({doc['pages_done']}/{total_pages} trang) — bỏ qua")
            return

        # Render ảnh cho các trang cần xử lý
        dpi_by_page = {p: routes[p].dpi for p in pending}
        try:
            rendered = render_pages(source, doc_id, self.storage.data_dir, dpi_by_page, force=o.force)
        except Exception as e:
            msg = f"Không render được trang: {e}"
            log.exception(msg)
            self.storage.append_error(o.run_id, doc_id, None, msg)
            stats["pages_failed"] += len(pending)
            stats["errors"].append({"doc": filename, "page": None, "error": msg})
            return

        info_by_page = {i.page_no: i for i in infos}
        workers = max(1, int(o.workers))

        def do_call(page_no: int) -> tuple[int, Any, Route, Any, int]:
            info = info_by_page[page_no]
            route = routes[page_no]
            rp = rendered[page_no]
            adapter = self.get_adapter(route.model)
            text_hint = info.text_hint if "text" in route.input_mode else ""
            req = GenerateRequest(
                doc_id=doc_id,
                page_no=page_no,
                image_path=rp.image_path,
                prompt_name=route.prompt,
                text_hint=text_hint,
                input_mode=route.input_mode,
                page_info=info.to_dict(),
            )
            resp = adapter.generate(req)
            return page_no, resp, route, rp, len(text_hint)

        if workers == 1:
            for p in sorted(pending):
                try:
                    page_no, resp, route, rp, _ = do_call(p)
                except Exception as e:
                    msg = f"Trang {p}: {type(e).__name__}: {e}"
                    log.error("%s | %s", prefix, msg)
                    self.storage.append_error(o.run_id, doc_id, p, msg)
                    stats["pages_failed"] += 1
                    stats["errors"].append({"doc": filename, "page": p, "error": str(e)[:500]})
                    continue
                self._handle_result(doc_id, filename, prefix, total_pages, page_no, info_by_page, resp, route, rp, stats, progress)
        else:
            with ThreadPoolExecutor(max_workers=workers) as ex:
                futures = {ex.submit(do_call, p): p for p in sorted(pending)}
                for fut in as_completed(futures):
                    page_no = futures[fut]
                    try:
                        pno, resp, route, rp, _ = fut.result()
                    except Exception as e:
                        msg = f"Trang {page_no}: {type(e).__name__}: {e}"
                        log.error("%s | %s", prefix, msg)
                        self.storage.append_error(o.run_id, doc_id, page_no, msg)
                        stats["pages_failed"] += 1
                        stats["errors"].append({"doc": filename, "page": page_no, "error": str(e)[:500]})
                        continue
                    self._handle_result(doc_id, filename, prefix, total_pages, pno, info_by_page, resp, route, rp, stats, progress)

        doc = self.storage.build_document(o.run_id, doc_id)
        stats["docs_processed"] += 1
        progress(f"{prefix}: hoàn tất {doc['pages_done']}/{total_pages} trang")

    def _handle_result(self, doc_id, filename, prefix, total_pages, page_no, info_by_page, resp, route, rp, stats, progress) -> None:
        o = self.options
        try:
            info = info_by_page[page_no]
            result = build_page_output(
                resp.raw_text,
                doc_id=doc_id,
                page_no=page_no,
                source_type=info.source_type,
                model=route.model,
                prompt=route.prompt,
                dpi=rp.dpi,
                width=rp.width,
                height=rp.height,
                input_mode=route.input_mode,
                meta={**resp.meta, "route": route.name},
            )
            self.storage.save_page_result(o.run_id, doc_id, page_no, result, resp.raw_text)
            self._clear_page_error(o.run_id, doc_id, page_no)
            n_tables = len(result["rows_json"])
            n_warn = len(result["warnings"])
            stats["pages_done"] += 1
            stats["tables"] += n_tables
            stats["warnings"] += n_warn
            progress(
                f"{prefix} trang {page_no}/{total_pages} OK [{route.model} dpi={rp.dpi}] "
                f"{n_tables} bảng, {n_warn} cảnh báo, {resp.meta.get('latency_ms', '?')}ms"
            )
        except Exception as e:
            msg = f"Trang {page_no}: {type(e).__name__}: {e}"
            log.exception("%s | %s", prefix, msg)
            self.storage.append_error(o.run_id, doc_id, page_no, msg)
            stats["pages_failed"] += 1
            stats["errors"].append({"doc": filename, "page": page_no, "error": str(e)[:500]})
