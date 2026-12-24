#!/usr/bin/env python3
"""Benchmark model OCR trên bộ dữ liệu có ground truth.

Cấu trúc dataset:
  bench/dataset/<ten-tai-lieu>/
      input.pdf | input.png ...           (một hoặc nhiều file đầu vào)
      ground_truth.json                   {"pages":[{"page":1,"text":"...","tables":[{"headers":[...],"rows":[[...]]}]}]}

Chạy:
  PYTHONPATH=src python bench/run_benchmark.py --dataset bench/dataset --model qwen3-vl-8b-int4 --limit 5
  PYTHONPATH=src python bench/run_benchmark.py --dataset bench/dataset --model paddleocr-vl-1.5
  # có thể chạy với model mock để kiểm tra luồng benchmark không cần GPU:
  PYTHONPATH=src python bench/run_benchmark.py --dataset bench/dataset --model mock

Kết quả lưu vào data/benchmark/<model>_<timestamp>.json và in bảng tổng hợp.
Dùng kết quả này để cập nhật config/routing.yaml (model nào cho scan/native/hybrid).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bench.metrics import score_document  # noqa: E402
from ocr.classify import SUPPORTED_SUFFIXES  # noqa: E402
from ocr.config import data_dir, db_path, load_models_config, load_routing_config  # noqa: E402
from ocr.pipeline import Pipeline, RunOptions  # noqa: E402
from ocr.storage import Storage  # noqa: E402
from ocr.utils import slugify, utc_now, write_json  # noqa: E402


def find_datasets(dataset_dir: Path, limit: int | None = None) -> list[Path]:
    cases = []
    for d in sorted(dataset_dir.iterdir()):
        if d.is_dir() and (d / "ground_truth.json").exists():
            if any(f.is_file() and f.suffix.lower() in SUPPORTED_SUFFIXES for f in d.iterdir()):
                cases.append(d)
    return cases[:limit] if limit else cases


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default=str(ROOT / "bench" / "dataset"))
    ap.add_argument("--model", default="mock")
    ap.add_argument("--run-id", default=None)
    ap.add_argument("--dpi", type=int, default=None)
    ap.add_argument("--prompt", default=None)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--out-dir", default=None)
    args = ap.parse_args(argv)

    dataset = Path(args.dataset).expanduser().resolve()
    cases = find_datasets(dataset, args.limit)
    if not cases:
        print(f"Không tìm thấy case nào trong {dataset}", file=sys.stderr)
        return 2

    run_id = args.run_id or f"bench-{slugify(args.model)}"
    storage = Storage(data_dir(), db_path())
    opts = RunOptions(
        run_id=run_id,
        model=None if args.model == "auto" else args.model,
        prompt=args.prompt,
        dpi=args.dpi,
        workers=args.workers,
        recurse=False,
    )
    pipe = Pipeline(storage, load_models_config(), load_routing_config(), opts)

    results = []
    for case in cases:
        files = [f for f in sorted(case.iterdir()) if f.is_file() and f.suffix.lower() in SUPPORTED_SUFFIXES]
        gt = json.loads((case / "ground_truth.json").read_text(encoding="utf-8"))
        stats = pipe.run(files, progress=lambda *a, **k: None)
        # Tìm doc vừa xử lý (file đầu tiên)
        doc_meta = storage.register_document(files[0])
        try:
            pred_doc = storage.load_document(run_id, doc_meta["doc_id"])
        except FileNotFoundError:
            pred_doc = {"pages": []}
        scores = score_document(pred_doc, gt)
        scores["case"] = case.name
        scores["pages_failed"] = stats["pages_failed"]
        results.append(scores)
        print(
            f"{case.name:35s} CER={scores['cer']:.3f} WER={scores['wer']:.3f} "
            f"table_cell_f1={scores['table_cell_f1']} row_exact={scores['table_row_exact']} "
            f"trang={scores['pages_done']}/{scores['pages_total']}"
        )

    def avg(key: str):
        vals = [r[key] for r in results if r.get(key) is not None]
        return round(sum(vals) / len(vals), 4) if vals else None

    summary = {
        "model": args.model,
        "run_id": run_id,
        "created_at": utc_now(),
        "n_cases": len(results),
        "avg_cer": avg("cer"),
        "avg_wer": avg("wer"),
        "avg_table_cell_f1": avg("table_cell_f1"),
        "avg_table_row_exact": avg("table_row_exact"),
        "cases": results,
    }
    out_dir = Path(args.out_dir).expanduser() if args.out_dir else Path(data_dir()) / "benchmark"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / f"{slugify(args.model)}_{utc_now().replace(':', '')}.json"
    write_json(out_file, summary)
    print("\n=== TỔNG HỢP ===")
    print(f"model={summary['model']} cases={summary['n_cases']} CER TB={summary['avg_cer']} WER TB={summary['avg_wer']} "
          f"cell_f1 TB={summary['avg_table_cell_f1']} row_exact TB={summary['avg_table_row_exact']}")
    print("Báo cáo:", out_file)
    storage.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
