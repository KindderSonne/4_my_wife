"""CLI cho pipeline OCR.

Ví dụ:
  PYTHONPATH=src python -m ocr.cli run inbox/ --run-id qwen3-vl-8b-int4 --model mock --workers 2
  PYTHONPATH=src python -m ocr.cli run inbox/ --run-id auto-run            # dùng routing theo từng trang
  PYTHONPATH=src python -m ocr.cli status
  PYTHONPATH=src python -m ocr.cli export --run-id qwen3-vl-8b-int4 --out exports/qwen --formats html,json,jsonl
  PYTHONPATH=src python -m ocr.cli rebuild-index
  PYTHONPATH=src python -m ocr.cli classify sample.pdf
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

from .classify import classify_document
from .config import data_dir, db_path, load_models_config, load_routing_config
from .pipeline import Pipeline, RunOptions, collect_inputs
from .storage import Storage
from .utils import slugify


def _storage() -> Storage:
    return Storage(data_dir(), db_path())


def cmd_run(args: argparse.Namespace) -> int:
    storage = _storage()
    models_cfg = load_models_config()
    routing_cfg = load_routing_config()
    model = args.model
    if model and model != "auto" and model not in models_cfg:
        print(f"LỖI: model '{model}' chưa khai báo trong config/models.yaml. Có: {sorted(models_cfg)}", file=sys.stderr)
        return 2
    run_id = args.run_id or f"{slugify(model or 'auto')}-{slugify(args.prompt or 'routing')}"
    opts = RunOptions(
        run_id=run_id,
        model=None if model == "auto" else model,
        prompt=args.prompt,
        dpi=args.dpi,
        input_mode=args.input_mode,
        workers=args.workers,
        force=args.force,
        recurse=not args.no_recurse,
        tag=args.tag or "",
    )
    pipeline = Pipeline(storage, models_cfg, routing_cfg, opts)
    try:
        stats = pipeline.run(args.inputs)
    except (FileNotFoundError, ValueError, KeyError) as e:
        print(f"LỖI: {e}", file=sys.stderr)
        return 2
    finally:
        storage.close()
    print("\n=== TỔNG KẾT ===")
    print(
        f"run_id={stats['run_id']} | file={stats['files']} | trang mới={stats['pages_done']} | "
        f"bỏ qua={stats['pages_skipped']} | lỗi={stats['pages_failed']} | bảng={stats['tables']} | "
        f"cảnh báo={stats['warnings']} | {stats['elapsed_s']}s"
    )
    if stats["errors"]:
        print("Một số trang lỗi (chạy lại cùng lệnh để thử tiếp các trang còn thiếu):")
        for e in stats["errors"][:10]:
            print(f"  - {e['doc']} trang {e['page']}: {e['error'][:160]}")
    return 0 if stats["pages_failed"] == 0 else 1


def cmd_status(args: argparse.Namespace) -> int:
    storage = _storage()
    try:
        statuses = storage.status(args.run_id)
    finally:
        storage.close()
    if args.json:
        print(json.dumps(statuses, ensure_ascii=False, indent=2))
        return 0
    if not statuses:
        print("Chưa có run nào.")
        return 0
    for s in statuses:
        rm = s["run"]
        print(f"\nRUN {rm['run_id']} | model={rm.get('model')} | prompt={rm.get('prompt')} | trạng thái={rm.get('status')}")
        if not s["docs"]:
            print("  (chưa có tài liệu)")
        for d in s["docs"]:
            flag = "OK" if d["pages_done"] == d["pages_total"] and d["errors"] == 0 else ("DỞ DANG" if d["pages_done"] < d["pages_total"] else "CÓ LỖI")
            print(
                f"  [{flag}] {d['filename']} ({d['doc_id'][:10]}): {d['pages_done']}/{d['pages_total']} trang, "
                f"{d['tables']} bảng, {d['warnings']} cảnh báo, {d['errors']} lỗi"
            )
    return 0


def cmd_export(args: argparse.Namespace) -> int:
    storage = _storage()
    formats = [f for f in args.formats.split(",") if f.strip()]
    try:
        runs = storage.list_runs() if args.run_id in (None, "all") else [storage.get_run_meta(args.run_id)]
        for rm in runs:
            rid = rm["run_id"]
            out = Path(args.out).expanduser() / rid if args.out and len(runs) > 1 else Path(args.out or f"exports/{rid}").expanduser()
            res = storage.export_run(rid, out, formats=formats)
            print(f"\nĐã xuất run {rid} -> {out}")
            for fmt, files in res["files"].items():
                if files:
                    print(f"  {fmt}: {len(files)} file")
                    for f in files[:5]:
                        print(f"    - {f}")
    except FileNotFoundError as e:
        print(f"LỖI: {e}", file=sys.stderr)
        return 2
    finally:
        storage.close()
    return 0


def cmd_rebuild_index(args: argparse.Namespace) -> int:
    storage = _storage()
    try:
        counts = storage.rebuild_index()
    finally:
        storage.close()
    print(f"Đã dựng lại index tại {db_path() or (data_dir() / 'index.db')}: {counts}")
    return 0


def cmd_classify(args: argparse.Namespace) -> int:
    files = [Path(p).expanduser() for p in args.inputs]
    if len(files) == 1 and files[0].is_dir():
        files = collect_inputs(files, recurse=True)
    all_out = {}
    for f in files:
        pages = classify_document(f)
        all_out[str(f)] = [p.to_dict() for p in pages]
        if not args.json:
            print(f"\n{f.name}: {len(pages)} trang")
            for p in pages:
                print(
                    f"  trang {p.page_no}: {p.source_type} | text={p.text_len} ký tự | ảnh phủ={p.image_coverage:.0%} "
                    f"| bảng_hint={p.has_table_hint} | đường_kẻ={p.vector_rule_count} | {p.width_pt}x{p.height_pt}pt"
                )
    if args.json:
        print(json.dumps(all_out, ensure_ascii=False, indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="doc-ocr", description="OCR hoá đơn/hợp đồng (PDF + ảnh, bảng) bằng VLM qua vLLM")
    p.add_argument("-v", "--verbose", action="store_true")
    sub = p.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("run", help="Chạy OCR cho file/thư mục (tự resume nếu run đã có)")
    r.add_argument("inputs", nargs="+", help="File PDF/ảnh hoặc thư mục")
    r.add_argument("--run-id", default=None, help="ID run (bền, dùng lại để resume). Mặc định suy ra từ model/prompt")
    r.add_argument("--model", default="auto", help="Model trong config/models.yaml, hoặc 'auto' để routing từng trang")
    r.add_argument("--prompt", default=None, help="Ép prompt (mặc định theo model/route)")
    r.add_argument("--dpi", type=int, default=None, help="Ép DPI render (mặc định theo route)")
    r.add_argument("--input-mode", choices=["image", "image+text"], default=None)
    r.add_argument("--workers", type=int, default=1, help="Số request VLM đồng thời (1-4 tuỳ GPU/server)")
    r.add_argument("--force", action="store_true", help="Xử lý lại cả trang đã có kết quả")
    r.add_argument("--no-recurse", action="store_true", help="Không quét thư mục con")
    r.add_argument("--tag", default=None)
    r.set_defaults(func=cmd_run)

    s = sub.add_parser("status", help="Xem tiến độ các run")
    s.add_argument("--run-id", default=None)
    s.add_argument("--json", action="store_true")
    s.set_defaults(func=cmd_status)

    e = sub.add_parser("export", help="Xuất kết quả html/json/jsonl/csv")
    e.add_argument("--run-id", default="all", help="ID run hoặc 'all'")
    e.add_argument("--out", default=None, help="Thư mục đích")
    e.add_argument("--formats", default="html,json,jsonl", help="Danh sách: html,json,jsonl,csv")
    e.set_defaults(func=cmd_export)

    b = sub.add_parser("rebuild-index", help="Dựng lại index.db từ manifests trên đĩa")
    b.set_defaults(func=cmd_rebuild_index)

    c = sub.add_parser("classify", help="Chỉ phân loại trang (scan/native/hybrid), không gọi VLM")
    c.add_argument("inputs", nargs="+")
    c.add_argument("--json", action="store_true")
    c.set_defaults(func=cmd_classify)
    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    return int(args.func(args) or 0)


if __name__ == "__main__":
    raise SystemExit(main())
