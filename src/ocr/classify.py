"""Phân loại từng trang PDF/ảnh: scan, native hay hybrid.

- native: có text layer đáng kể, không bị ảnh lớn phủ gần hết trang.
- scan: gần như không có text layer (ảnh scan/chụp).
- hybrid: có text layer nhưng đồng thời có ảnh lớn phủ trang (bản scan đã OCR sẵn,
  hợp đồng chèn ảnh scan, hoá đơn có phụ lục ảnh...).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path

try:  # PyMuPDF >= 1.24
    import pymupdf as fitz
except ImportError:  # pragma: no cover
    import fitz  # type: ignore

IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}
PDF_SUFFIXES = {".pdf"}
SUPPORTED_SUFFIXES = IMAGE_SUFFIXES | PDF_SUFFIXES

MIN_TEXT_CHARS = 30
LARGE_IMAGE_COVERAGE = 0.5
TEXT_HINT_LIMIT = 4000


@dataclass
class PageInfo:
    page_no: int
    source_type: str  # scan | native | hybrid
    has_text_layer: bool
    has_table_hint: bool
    text_len: int
    image_count: int
    image_coverage: float
    vector_rule_count: int
    width_pt: float
    height_pt: float
    rotation: int = 0
    text_hint: str = ""
    extra: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)


def _image_coverage(page: "fitz.Page") -> tuple[int, float]:
    images = page.get_images(full=True)
    if not images:
        return 0, 0.0
    page_rect = page.rect
    page_area = max(page_rect.width * page_rect.height, 1.0)
    covered = 0.0
    seen_xrefs: set[int] = set()
    for info in images:
        xref = info[0]
        if xref in seen_xrefs:
            continue
        seen_xrefs.add(xref)
        try:
            rects = page.get_image_rects(xref)
        except Exception:
            rects = []
        for r in rects:
            inter = r & page_rect
            if not inter.is_empty:
                covered += inter.width * inter.height
    return len(seen_xrefs), min(covered / page_area, 1.0)


def _count_ruled_lines(page: "fitz.Page") -> int:
    """Đếm đoạn thẳng ngang/dọc (gợi ý bảng kẻ khung dạng vector)."""
    try:
        drawings = page.get_drawings()
    except Exception:
        return 0
    count = 0
    for d in drawings:
        for item in d.get("items", []):
            kind = item[0]
            if kind == "l":
                p1, p2 = item[1], item[2]
                if abs(p1.x - p2.x) < 2 or abs(p1.y - p2.y) < 2:
                    count += 1
            elif kind == "re":
                count += 4
    return count


def classify_page(page: "fitz.Page", page_no: int) -> PageInfo:
    text = page.get_text("text") or ""
    text_nonspace = "".join(text.split())
    text_len = len(text_nonspace)
    image_count, coverage = _image_coverage(page)
    rules = _count_ruled_lines(page)

    has_text = text_len >= MIN_TEXT_CHARS
    large_image = coverage >= LARGE_IMAGE_COVERAGE

    if has_text and not large_image:
        source_type = "native"
    elif not has_text and (large_image or image_count > 0):
        source_type = "scan"
    elif not has_text:
        # Trang trắng hoặc gần trắng: coi như scan để VLM xử lý (trả rỗng).
        source_type = "scan"
    else:
        # Có text layer + ảnh lớn: nếu text quá ít so với ảnh -> scan kèm text rời rạc
        source_type = "hybrid" if text_len >= 100 else "scan"

    # Gợi ý bảng: đường kẻ vector, hoặc text dạng cột (tab) / markdown pipe
    table_hint = rules >= 6
    if not table_hint and source_type != "scan":
        tab_lines = sum(1 for ln in text.splitlines() if ln.count("\t") >= 2 or ln.count("|") >= 3)
        table_hint = tab_lines >= 3

    return PageInfo(
        page_no=page_no,
        source_type=source_type,
        has_text_layer=has_text,
        has_table_hint=bool(table_hint),
        text_len=text_len,
        image_count=image_count,
        image_coverage=round(coverage, 4),
        vector_rule_count=rules,
        width_pt=round(float(page.rect.width), 2),
        height_pt=round(float(page.rect.height), 2),
        rotation=int(page.rotation or 0),
        text_hint=text[:TEXT_HINT_LIMIT] if source_type in ("native", "hybrid") else "",
        extra={"text_tail_len": max(0, len(text) - TEXT_HINT_LIMIT)},
    )


def classify_document(path: Path) -> list[PageInfo]:
    """Phân loại tất cả các trang của PDF hoặc ảnh."""
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix in IMAGE_SUFFIXES:
        from PIL import Image

        with Image.open(path) as im:
            w, h = im.size
        return [
            PageInfo(
                page_no=1,
                source_type="scan",
                has_text_layer=False,
                has_table_hint=False,
                text_len=0,
                image_count=1,
                image_coverage=1.0,
                vector_rule_count=0,
                width_pt=float(w),
                height_pt=float(h),
                rotation=0,
                text_hint="",
            )
        ]
    if suffix not in PDF_SUFFIXES:
        raise ValueError(f"Định dạng không hỗ trợ: {path}")

    pages: list[PageInfo] = []
    with fitz.open(str(path)) as doc:
        for idx in range(doc.page_count):
            pages.append(classify_page(doc.load_page(idx), idx + 1))
    return pages
