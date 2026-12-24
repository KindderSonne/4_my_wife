"""Hậu xử lý output VLM -> HTML chuẩn hoá + rows_json cho bảng.

- Làm sạch output thô (bỏ code fence, token đặc biệt, thẻ script/style).
- Chuyển bảng markdown pipe (nếu model trả markdown) thành HTML <table>.
- Parse mọi <table> thành lưới ô xử lý rowspan/colspan -> headers, rows, cells.
- Chuẩn hoá Unicode NFC, kiểm tra và gắn cảnh báo.
"""
from __future__ import annotations

import html as html_lib
import re
from html.parser import HTMLParser
from typing import Any

from .utils import nfc

SCHEMA_VERSION = 1

_FENCE_RE = re.compile(r"^\s*```[a-zA-Z0-9_-]*\s*\n?|\n?```\s*$")
_SPECIAL_TOKEN_RE = re.compile(r"<\|[^|>]{1,40}\|>")
_SCRIPT_STYLE_RE = re.compile(r"<(script|style)\b[^>]*>.*?</\1>", flags=re.I | re.S)
_TABLE_RE = re.compile(r"<table\b[^>]*>.*?</table>", flags=re.I | re.S)
_WRAPPER_RE = re.compile(r"^\s*<html\b[^>]*>|</html>\s*$", flags=re.I)
_HEAD_RE = re.compile(r"^\s*<head\b[^>]*>.*?</head>\s*$", flags=re.I | re.S)
_BBOX_RE = re.compile(r'data-bbox\s*=\s*"([^"]+)"', flags=re.I)

# Ảnh nhúng base64/data URI do model tự bịa ra (thường gặp ở Qwen khi gặp logo).
# Không được đưa vào HTML/rows_json vì vừa vô nghĩa vừa làm output phình tới max_tokens.
_MD_DATA_IMG_RE = re.compile(r"!\[[^\]]*\]\(\s*data:image/[^)]*\)", flags=re.I | re.S)
_DATA_IMG_TAG_RE = re.compile(r"<img\b[^>]*\bsrc\s*=\s*[\"']?\s*data:image/[^>]*>", flags=re.I | re.S)
# Thẻ <img ... data:image...> bị cắt giữa chừng (không có '>' đóng thẻ)
_DATA_IMG_TRUNC_RE = re.compile(r"<img\b[^>]*data:image/[^>]*$", flags=re.I | re.S)
_DATA_URI_RE = re.compile(r"data:image/[a-z0-9.+-]+;base64,[A-Za-z0-9+/=]*", flags=re.I)
_DATA_URI_PREFIX_RE = re.compile(r"data:image/[a-z0-9.+-]+;base64,", flags=re.I)
_TAG_RE = re.compile(r"<[^>]*>")
_DANGLING_TAG_RE = re.compile(r"<[^>]*$")


def strip_data_uri_images(text: str) -> str:
    """Bỏ ảnh markdown/<img> nhúng data URI base64 (kể cả thẻ bị cắt giữa chừng)."""
    if not text:
        return ""
    out = _MD_DATA_IMG_RE.sub("", text)
    out = _DATA_IMG_TAG_RE.sub("", out)
    out = _DATA_IMG_TRUNC_RE.sub("", out)
    out = _DATA_URI_RE.sub("", out)
    return out


def _has_dangling_tag(text: str) -> bool:
    """True nếu output kết thúc giữa một thẻ HTML (có '<' nhưng thiếu '>')."""
    idx = (text or "").rfind("<")
    if idx < 0:
        return False
    tail = text[idx:]
    if ">" in tail:
        return False
    return bool(re.match(r"</?[a-zA-Z!]", tail))


def html_plain_text(html: str) -> str:
    """Text thuần từ HTML, bỏ thẻ, comment, script/style và ảnh data URI.

    Không dùng regex ngây thơ kiểu `<[^>]+>` vì thẻ bị cắt (không có '>') sẽ khiến
    payload base64 bị tính là văn bản và output hỏng lọt qua kiểm tra chất lượng.
    """
    text = strip_data_uri_images(html or "")
    text = _SCRIPT_STYLE_RE.sub(" ", text)
    text = re.sub(r"<!--.*?-->", " ", text, flags=re.S)
    text = _TAG_RE.sub(" ", text)
    text = _DANGLING_TAG_RE.sub(" ", text)
    text = html_lib.unescape(text)
    return _collapse_ws(text)


# ---------------------------------------------------------------------------
# Làm sạch output thô
# ---------------------------------------------------------------------------
def clean_raw_output(raw: str) -> str:
    text = (raw or "").strip()
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = _SPECIAL_TOKEN_RE.sub("", text).strip()
    # Bỏ code fence ```html ... ```
    if "```" in text:
        lines = text.split("\n")
        if lines and lines[0].strip().startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        # model đôi khi mở đầu bằng lời dẫn rồi mới tới fence
        text = "\n".join(lines)
        m = re.search(r"```(?:html)?\s*\n(.*?)```", raw, flags=re.S | re.I)
        if m and "<" in m.group(1):
            text = m.group(1).strip()
    # Cắt phần lời dẫn phía trước nếu model mở đầu bằng câu như "Here is the HTML:"
    if not re.match(r"^\s*<", text):
        m = re.search(r"<(?!/?think\b)[a-zA-Z!/]", text)
        if m and m.start() > 0:
            prefix = text[: m.start()].strip()
            if len(prefix) < 400 and not _looks_like_markdown_table(text) and _is_commentary(prefix):
                text = text[m.start():].strip()
    # Bỏ khối suy nghĩ  (một số model trả kèm)
    text = re.sub(r"<think\b[^>]*>.*?</think>", "", text, flags=re.I | re.S).strip()
    text = _SCRIPT_STYLE_RE.sub("", text)
    text = _WRAPPER_RE.sub("", text).strip()
    text = _HEAD_RE.sub("", text).strip()
    # Bỏ comment HTML ở đầu/cuối nếu chỉ có comment
    if re.fullmatch(r"<!--.*?-->", text, flags=re.S):
        text = "<p></p>"
    return text


_COMMENTARY_RE = re.compile(
    r"^\s*(here\b|below\b|the following\b|this is\b|certainly\b|sure\b|i have\b|output\b|result\b|"
    r"kết quả\b|dưới đây\b|sau đây\b|đây là\b|xin chào\b|chắc chắn\b)",
    flags=re.I,
)


def _is_commentary(prefix: str) -> bool:
    prefix = prefix.strip()
    if _COMMENTARY_RE.match(prefix):
        return True
    # Một dòng ngắn kết thúc bằng ":" thường là lời dẫn
    return "\n" not in prefix and prefix.endswith(":") and len(prefix) < 200


def _looks_like_markdown_table(text: str) -> bool:
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    return any(_md_sep_row(ln) for ln in lines)


def _md_sep_row(line: str) -> bool:
    s = line.strip()
    if "|" not in s:
        return False
    if s.startswith("|"):
        s = s[1:]
    if s.endswith("|"):
        s = s[:-1]
    cells = [c.strip() for c in s.split("|")]
    non_empty = [c for c in cells if c != ""]
    return bool(non_empty) and all(re.fullmatch(r":?-{2,}:?", c) for c in non_empty)


def _split_md_row(line: str) -> list[str]:
    s = line.strip()
    if s.startswith("|"):
        s = s[1:]
    if s.endswith("|"):
        s = s[:-1]
    return [c.strip() for c in s.split("|")]


def markdown_tables_to_html(text: str) -> str:
    """Đổi các bảng markdown pipe thành HTML <table>. Phần còn lại giữ nguyên."""
    lines = text.split("\n")
    out: list[str] = []
    i = 0
    while i < len(lines):
        line = lines[i]
        nxt = lines[i + 1] if i + 1 < len(lines) else None
        if "|" in line and nxt is not None and _md_sep_row(nxt):
            header = _split_md_row(line)
            ncols = len(header)
            body: list[list[str]] = []
            j = i + 2
            while j < len(lines):
                cur = lines[j]
                if not cur.strip():
                    # PaddleOCR-VL chèn dòng trống giữa các nhóm dòng của cùng một bảng
                    # (vd sau dòng "Package 01" rồi mới tới dòng 1, 2, 3).
                    # Chỉ nối tiếp nếu dòng không trống kế tiếp vẫn là dòng pipe của bảng,
                    # và không phải header của một bảng markdown mới.
                    k = j + 1
                    while k < len(lines) and not lines[k].strip():
                        k += 1
                    if k >= len(lines) or "|" not in lines[k]:
                        break
                    if _md_sep_row(lines[k]):
                        j = k
                        continue
                    if k + 1 < len(lines) and _md_sep_row(lines[k + 1]):
                        break  # bảng mới bắt đầu
                    j = k
                    continue
                if "|" not in cur:
                    break
                if _md_sep_row(cur):
                    j += 1
                    continue
                row = _split_md_row(cur)
                row = (row + [""] * ncols)[:ncols]
                body.append(row)
                j += 1
            tbl = ["<table>", "<thead><tr>"]
            tbl += [f"<th>{html_lib.escape(c)}</th>" for c in header]
            tbl.append("</tr></thead>")
            if body:
                tbl.append("<tbody>")
                for row in body:
                    tbl.append("<tr>" + "".join(f"<td>{html_lib.escape(c)}</td>" for c in row) + "</tr>")
                tbl.append("</tbody>")
            tbl.append("</table>")
            out.append("".join(tbl))
            i = j
            continue
        out.append(line)
        i += 1
    return "\n".join(out)


def _inline_md_to_html(s: str) -> str:
    """Escape text rồi đổi **bold**, *italic*, `code` đơn giản."""
    esc = html_lib.escape(s)
    esc = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", esc)
    esc = re.sub(r"(?<!\*)\*(?!\s)(.+?)(?<!\s)\*(?!\*)", r"<em>\1</em>", esc)
    esc = re.sub(r"`([^`]+)`", r"<code>\1</code>", esc)
    return esc


def markdown_blocks_to_html(text: str) -> str:
    """Đổi heading/list/paragraph markdown nằm ngoài <table> thành HTML.

    Giữ nguyên các dòng HTML có sẵn (Qwen thường trả HTML thuần) và mọi thứ trong <table>...</table>
    (PaddleOCR-VL thường trả markdown trộn HTML table).
    """
    lines = text.split("\n")
    out: list[str] = []
    para: list[str] = []
    list_tag: str | None = None
    in_table = False
    table_depth = 0

    def flush_para() -> None:
        if para:
            out.append("<p>" + _inline_md_to_html(" ".join(x.strip() for x in para if x.strip())) + "</p>")
            para.clear()

    def close_list() -> None:
        nonlocal list_tag
        if list_tag:
            out.append(f"</{list_tag}>")
            list_tag = None

    for line in lines:
        stripped = line.strip()
        if in_table or table_depth > 0:
            out.append(line)
            table_depth += len(re.findall(r"<table\b", line, flags=re.I))
            table_depth -= len(re.findall(r"</table\s*>", line, flags=re.I))
            if table_depth <= 0:
                table_depth = 0
                in_table = False
            continue
        if re.search(r"<table\b", stripped, flags=re.I):
            flush_para()
            close_list()
            out.append(line)
            table_depth = len(re.findall(r"<table\b", line, flags=re.I)) - len(re.findall(r"</table\s*>", line, flags=re.I))
            if table_depth > 0:
                in_table = True
            continue
        if not stripped:
            flush_para()
            close_list()
            continue
        m = re.match(r"^(#{1,6})\s+(.*)$", stripped)
        if m:
            flush_para()
            close_list()
            level = len(m.group(1))
            out.append(f"<h{level}>{_inline_md_to_html(m.group(2).strip())}</h{level}>")
            continue
        m = re.match(r"^([-*+])\s+(.*)$", stripped)
        if m:
            flush_para()
            if list_tag != "ul":
                close_list()
                list_tag = "ul"
                out.append("<ul>")
            out.append(f"<li>{_inline_md_to_html(m.group(2))}</li>")
            continue
        m = re.match(r"^\d+[.)]\s+(.*)$", stripped)
        if m:
            flush_para()
            if list_tag != "ol":
                close_list()
                list_tag = "ol"
                out.append("<ol>")
            out.append(f"<li>{_inline_md_to_html(m.group(1))}</li>")
            continue
        if stripped.startswith("<"):
            flush_para()
            close_list()
            out.append(line)
            continue
        close_list()
        para.append(line)

    flush_para()
    close_list()
    return "\n".join(out)


def normalize_html(raw: str) -> str:
    """Output thô của model -> HTML fragment (đã bỏ ảnh data URI/base64)."""
    text = clean_raw_output(raw)
    if not text:
        return ""
    text = strip_data_uri_images(text)
    if _looks_like_markdown_table(text):
        text = markdown_tables_to_html(text)
    text = markdown_blocks_to_html(text)
    text = strip_data_uri_images(text)
    return nfc(text).strip()


# ---------------------------------------------------------------------------
# Parse HTML table -> rows_json
# ---------------------------------------------------------------------------
class _TableParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.rows: list[list[dict[str, Any]]] = []
        self._cur_row: list[dict[str, Any]] | None = None
        self._cur_cell: dict[str, Any] | None = None

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        tag = tag.lower()
        if tag == "tr":
            self._cur_row = []
        elif tag in ("td", "th"):
            if self._cur_row is None:
                self._cur_row = []
            a = {k.lower(): v for k, v in attrs}
            try:
                rs = max(1, int(a.get("rowspan") or 1))
            except ValueError:
                rs = 1
            try:
                cs = max(1, int(a.get("colspan") or 1))
            except ValueError:
                cs = 1
            self._cur_cell = {"tag": tag, "rowspan": min(rs, 1000), "colspan": min(cs, 100), "parts": []}
        elif tag == "br" and self._cur_cell is not None:
            self._cur_cell["parts"].append(" ")

    def handle_endtag(self, tag: str) -> None:
        tag = tag.lower()
        if tag in ("td", "th") and self._cur_cell is not None:
            text = _collapse_ws("".join(self._cur_cell["parts"]))
            self._cur_row.append(  # type: ignore[union-attr]
                {
                    "text": nfc(text),
                    "rowspan": self._cur_cell["rowspan"],
                    "colspan": self._cur_cell["colspan"],
                    "header": self._cur_cell["tag"] == "th",
                }
            )
            self._cur_cell = None
        elif tag == "tr":
            if self._cur_row is not None:
                self.rows.append(self._cur_row)
            self._cur_row = None

    def handle_data(self, data: str) -> None:
        if self._cur_cell is not None:
            self._cur_cell["parts"].append(data)


def _collapse_ws(s: str) -> str:
    return re.sub(r"[ \t\r\n\f\v]+", " ", s).strip()


def parse_table_html(table_html: str, table_id: str, page_no: int = 1, warnings: list[str] | None = None) -> dict[str, Any]:
    """Parse một <table> thành object rows_json xử lý rowspan/colspan."""
    warnings = warnings if warnings is not None else []
    parser = _TableParser()
    parser.feed(table_html)
    parser.close()
    raw_rows = [r for r in parser.rows if r]

    bbox = None
    m = _BBOX_RE.search(table_html)
    if m:
        try:
            import json

            bbox = json.loads(m.group(1))
            if not (isinstance(bbox, list) and len(bbox) == 4):
                bbox = None
        except Exception:
            bbox = None

    if not raw_rows:
        warnings.append(f"{table_id}: bảng rỗng")
        return {
            "table_id": table_id,
            "bbox": bbox,
            "n_rows": 0,
            "n_cols": 0,
            "headers": [],
            "rows": [],
            "cells": [],
        }

    grid: list[list[str | None]] = []
    occupied: set[tuple[int, int]] = set()
    cells: list[dict[str, Any]] = []

    def ensure_row(r: int) -> None:
        while len(grid) <= r:
            grid.append([])

    for r_idx, row in enumerate(raw_rows):
        ensure_row(r_idx)
        c_idx = 0
        for cell in row:
            while (r_idx, c_idx) in occupied:
                c_idx += 1
            rs, cs = cell["rowspan"], cell["colspan"]
            # Giới hạn rowspan để tránh bảng phình bất thường
            rs = min(rs, max(1, len(raw_rows) - r_idx + 2))
            for dr in range(rs):
                ensure_row(r_idx + dr)
                for dc in range(cs):
                    occupied.add((r_idx + dr, c_idx + dc))
                    if dr == 0 and dc == 0:
                        while len(grid[r_idx + dr]) <= c_idx + dc:
                            grid[r_idx + dr].append(None)
                        grid[r_idx + dr][c_idx + dc] = cell["text"]
                    else:
                        while len(grid[r_idx + dr]) <= c_idx + dc:
                            grid[r_idx + dr].append(None)
                        if grid[r_idx + dr][c_idx + dc] is None:
                            grid[r_idx + dr][c_idx + dc] = ""
            cells.append(
                {
                    "r": r_idx,
                    "c": c_idx,
                    "rowspan": rs,
                    "colspan": cs,
                    "header": bool(cell["header"]),
                    "text": cell["text"],
                }
            )
            c_idx += cs

    n_rows = len(grid)
    n_cols = max((len(r) for r in grid), default=0)
    if n_cols == 0:
        warnings.append(f"{table_id}: không có cột")
        return {
            "table_id": table_id,
            "bbox": bbox,
            "n_rows": 0,
            "n_cols": 0,
            "headers": [],
            "rows": [],
            "cells": cells,
        }

    rectangular: list[list[str]] = []
    ragged = False
    for r in grid:
        if len(r) != n_cols:
            ragged = True
        rectangular.append([("" if v is None else v) for v in r] + [""] * (n_cols - len(r)))
    if ragged:
        warnings.append(f"{table_id}: số ô các dòng không đều, đã chuẩn hoá về {n_cols} cột")

    headers = rectangular[0]
    rows = rectangular[1:]
    if any(not h.strip() for h in headers):
        warnings.append(f"{table_id}: có ô tiêu đề rỗng")

    return {
        "table_id": table_id,
        "bbox": bbox,
        "n_rows": n_rows,
        "n_cols": n_cols,
        "headers": headers,
        "rows": rows,
        "cells": cells,
    }


def extract_rows_json(html: str, page_no: int = 1) -> tuple[list[dict[str, Any]], list[str]]:
    warnings: list[str] = []
    tables: list[dict[str, Any]] = []
    for idx, m in enumerate(_TABLE_RE.finditer(html or ""), start=1):
        table_html = m.group(0)
        tbl = parse_table_html(table_html, f"p{page_no}_t{idx}", page_no, warnings)
        tables.append(tbl)
    return tables, warnings


def validate_page_output(
    html: str,
    rows_json: list[dict[str, Any]],
    source_type: str = "scan",
    *,
    meta: dict[str, Any] | None = None,
    raw_text: str = "",
) -> list[str]:
    """Kiểm tra chất lượng output, trả về danh sách cảnh báo.

    `meta` lấy từ adapter (finish_reason, max_tokens, usage) để phát hiện output bị cắt;
    `raw_text` là output thô trước khi chuẩn hoá để phát hiện thẻ HTML dở dang / data URI.
    """
    warnings: list[str] = []
    meta = meta or {}
    had_data_uri = bool(
        _DATA_URI_PREFIX_RE.search(raw_text or "") or _DATA_URI_PREFIX_RE.search(html or "")
    )
    dangling = _has_dangling_tag(raw_text or "")
    plain = html_plain_text(html)

    if not plain and not rows_json:
        warnings.append("output rỗng: model không trả về nội dung chữ (hoặc chỉ có ảnh/base64)")
    elif len(plain) < 30 and source_type != "scan":
        # Trang native thường có nhiều chữ; scan có thể chỉ có vài dòng ngắn
        warnings.append("output quá ngắn so với trang native")
    if had_data_uri:
        warnings.append("đã loại bỏ ảnh nhúng dạng data URI/base64 khỏi output")
    if dangling:
        warnings.append("output có thẻ HTML bị cắt (thiếu '>') — model có thể đã hết token")

    finish_reason = str(meta.get("finish_reason") or "").lower()
    usage = meta.get("usage") or {}
    max_tokens = meta.get("max_tokens")
    completion = usage.get("completion_tokens")
    if finish_reason == "length":
        warnings.append("output bị cắt: model dừng vì hết max_tokens (finish_reason=length)")
    elif max_tokens and isinstance(completion, (int, float)) and completion >= max_tokens:
        warnings.append(f"output có thể bị cắt: dùng {int(completion)}/{int(max_tokens)} token tối đa")

    if rows_json:
        for t in rows_json:
            if t["n_rows"] == 0 or t["n_cols"] == 0:
                warnings.append(f"{t['table_id']}: bảng không có dữ liệu")
            elif t["n_rows"] == 1 and t["n_cols"] <= 1:
                warnings.append(f"{t['table_id']}: bảng chỉ 1 ô, có thể nhận dạng nhầm")
    if re.search(r"<table\b", html or "", flags=re.I) and not rows_json:
        warnings.append("có thẻ <table> nhưng không parse được bảng")
    return warnings


def build_page_output(
    raw_text: str,
    *,
    doc_id: str,
    page_no: int,
    source_type: str,
    model: str,
    prompt: str,
    dpi: int,
    width: int,
    height: int,
    input_mode: str = "image",
    meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Hàm tổng hợp: raw VLM output -> object trang hoàn chỉnh theo schema."""
    html = normalize_html(raw_text)
    rows_json, warnings = extract_rows_json(html, page_no)
    warnings.extend(
        validate_page_output(html, rows_json, source_type, meta=meta or {}, raw_text=raw_text)
    )
    obj: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "doc_id": doc_id,
        "page": page_no,
        "source_type": source_type,
        "model": model,
        "prompt_version": prompt,
        "input_mode": input_mode,
        "render": {"dpi": dpi, "width": width, "height": height},
        "html": html,
        "rows_json": rows_json,
        "warnings": warnings,
        "meta": meta or {},
    }
    return obj
