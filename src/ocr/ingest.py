"""Đọc tài liệu đầu vào và render trang thành ảnh PNG (cache theo doc_id/dpi)."""
from __future__ import annotations

import shutil
from dataclasses import dataclass
from pathlib import Path

from PIL import Image

try:
    import pymupdf as fitz
except ImportError:  # pragma: no cover
    import fitz  # type: ignore

from .classify import IMAGE_SUFFIXES, PDF_SUFFIXES


@dataclass
class RenderedPage:
    page_no: int
    image_path: Path
    dpi: int
    width: int
    height: int


def page_count(path: Path) -> int:
    path = Path(path)
    if path.suffix.lower() in IMAGE_SUFFIXES:
        return 1
    with fitz.open(str(path)) as doc:
        return doc.page_count


def render_cache_path(cache_dir: Path, page_no: int, dpi: int, suffix: str = ".png") -> Path:
    return Path(cache_dir) / f"p{page_no:04d}_{dpi}dpi{suffix}"


def render_pages(doc_path: Path, doc_id: str, data_dir: Path, dpi_by_page: dict[int, int], force: bool = False) -> dict[int, RenderedPage]:
    """Render từng trang cần thiết. Ảnh gốc được copy sang PNG.

    Trả về dict page_no -> RenderedPage.
    """
    doc_path = Path(doc_path)
    out_dir = Path(data_dir) / "pages" / doc_id
    out_dir.mkdir(parents=True, exist_ok=True)
    result: dict[int, RenderedPage] = {}

    if doc_path.suffix.lower() in PDF_SUFFIXES:
        with fitz.open(str(doc_path)) as doc:
            for page_no, dpi in sorted(dpi_by_page.items()):
                out = render_cache_path(out_dir, page_no, dpi)
                if force or not out.exists():
                    page = doc.load_page(page_no - 1)
                    pix = page.get_pixmap(dpi=int(dpi), alpha=False)
                    tmp = out.with_name(out.name + ".tmp.png")
                    pix.save(str(tmp))
                    tmp.replace(out)
                with Image.open(out) as im:
                    w, h = im.size
                result[page_no] = RenderedPage(page_no, out, int(dpi), w, h)
        return result

    if doc_path.suffix.lower() in IMAGE_SUFFIXES:
        page_no = 1
        dpi = int(dpi_by_page.get(page_no, 200))
        out = render_cache_path(out_dir, page_no, dpi, suffix=".png")
        if force or not out.exists():
            with Image.open(doc_path) as im:
                im = im.convert("RGB")
                tmp = out.with_name(out.name + ".tmp.png")
                im.save(tmp, format="PNG")
                tmp.replace(out)
        with Image.open(out) as im:
            w, h = im.size
        # DPI thực của ảnh gốc (chỉ để tham khảo, không upscale)
        result[page_no] = RenderedPage(page_no, out, dpi, w, h)
        return result

    raise ValueError(f"Định dạng không hỗ trợ: {doc_path}")


def copy_input(src: Path, dst_dir: Path) -> Path:
    dst_dir.mkdir(parents=True, exist_ok=True)
    dst = dst_dir / src.name
    if not dst.exists():
        shutil.copy2(src, dst)
    return dst
