"""Metrics đánh giá OCR text và bảng.

- CER/WER trên text (đã bỏ HTML, chuẩn hoá NFC, casefold, gộp khoảng trắng).
- Cell F1: so khớp multiset các ô không rỗng của bảng (headers + rows).
- Row exact: tỉ lệ dòng khớp hoàn toàn (sau chuẩn hoá).
"""
from __future__ import annotations

import re
from collections import Counter
from typing import Any

from ocr.utils import nfc


def html_to_text(html: str, include_tables: bool = True) -> str:
    """Bỏ thẻ HTML, đổi ranh giới ô/dòng thành khoảng trắng.

    include_tables=False: loại nội dung <table>...</table> (bảng đã được chấm riêng bằng table metrics,
    tránh tính trùng khi tính CER/WER cho phần chữ).
    """
    html = html or ""
    if not include_tables:
        html = re.sub(r"<table\b[^>]*>.*?</table>", " ", html, flags=re.I | re.S)
    text = re.sub(r"</(td|th)>", " ", html, flags=re.I)
    text = re.sub(r"</tr>|<br\s*/?>|</p>|</h[1-6]>|</li>", "\n", text, flags=re.I)
    text = re.sub(r"<[^>]+>", " ", text)
    return text


def normalize_text(s: str) -> str:
    s = nfc(s)
    s = s.casefold()
    s = re.sub(r"\s+", " ", s).strip()
    return s


def levenshtein(a: str, b: str) -> int:
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, start=1):
        cur = [i]
        for j, cb in enumerate(b, start=1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def cer(ref: str, hyp: str) -> float:
    r, h = normalize_text(ref), normalize_text(hyp)
    if not r:
        return 0.0 if not h else 1.0
    return levenshtein(r, h) / len(r)


def wer(ref: str, hyp: str) -> float:
    r, h = normalize_text(ref).split(), normalize_text(hyp).split()
    if not r:
        return 0.0 if not h else 1.0
    prev = list(range(len(h) + 1))
    for i, wa in enumerate(r, start=1):
        cur = [i]
        for j, wb in enumerate(h, start=1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (wa != wb)))
        prev = cur
    return prev[-1] / len(r)


def _table_cells(table: dict[str, Any]) -> list[str]:
    cells: list[str] = []
    for row in [table.get("headers") or []] + list(table.get("rows") or []):
        for c in row:
            t = normalize_text(str(c or ""))
            if t:
                cells.append(t)
    return cells


def cell_f1(gt_table: dict[str, Any], pred_table: dict[str, Any]) -> float:
    gt_cells = Counter(_table_cells(gt_table))
    pred_cells = Counter(_table_cells(pred_table))
    if not gt_cells and not pred_cells:
        return 1.0
    if not gt_cells or not pred_cells:
        return 0.0
    inter = sum((gt_cells & pred_cells).values())
    precision = inter / sum(pred_cells.values())
    recall = inter / sum(gt_cells.values())
    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)


def row_exact(gt_table: dict[str, Any], pred_table: dict[str, Any]) -> float:
    def rows(t):
        return [
            tuple(normalize_text(str(c or "")) for c in row)
            for row in ([t.get("headers") or []] + list(t.get("rows") or []))
        ]

    g, p = rows(gt_table), rows(pred_table)
    if not g:
        return 1.0 if not p else 0.0
    gc, pc = Counter(g), Counter(p)
    return sum((gc & pc).values()) / len(g)


def score_document(pred_doc: dict[str, Any], gt: dict[str, Any]) -> dict[str, Any]:
    """So sánh document.json của pipeline với ground truth dạng:
    {"pages":[{"page":1,"text":"...","tables":[{"headers":[...],"rows":[[...]]}]}]}
    """
    gt_pages = {int(p["page"]): p for p in gt.get("pages", [])}
    pred_pages = {int(p["page"]): p for p in pred_doc.get("pages", [])}

    ref_text_parts, hyp_text_parts = [], []
    table_scores: list[float] = []
    row_scores: list[float] = []
    n_gt_tables = 0
    for page_no, gp in sorted(gt_pages.items()):
        pp = pred_pages.get(page_no, {})
        ref_text_parts.append(gp.get("text", ""))
        hyp_text_parts.append(html_to_text(pp.get("html", ""), include_tables=False))
        gt_tables = gp.get("tables") or []
        pred_tables = pp.get("rows_json") or []
        n_gt_tables += len(gt_tables)
        for i, gtt in enumerate(gt_tables):
            ptt = pred_tables[i] if i < len(pred_tables) else {}
            table_scores.append(cell_f1(gtt, ptt))
            row_scores.append(row_exact(gtt, ptt))

    ref_all = "\n".join(ref_text_parts)
    hyp_all = "\n".join(hyp_text_parts)
    return {
        "cer": round(cer(ref_all, hyp_all), 4),
        "wer": round(wer(ref_all, hyp_all), 4),
        "table_cell_f1": round(sum(table_scores) / len(table_scores), 4) if table_scores else None,
        "table_row_exact": round(sum(row_scores) / len(row_scores), 4) if row_scores else None,
        "gt_tables": n_gt_tables,
        "pred_tables": sum(len(pp.get("rows_json") or []) for pp in pred_pages.values()),
        "pages_done": len(pred_pages),
        "pages_total": len(gt_pages),
    }
