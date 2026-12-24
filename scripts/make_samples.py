#!/usr/bin/env python3
"""Tạo tài liệu mẫu tổng hợp để test pipeline không cần dữ liệu thật.

Usage:
    PYTHONPATH=src python scripts/make_samples.py [--out data/samples]

Sinh ra:
- invoice_scan.pdf   : PDF chỉ chứa ảnh scan hoá đơn có bảng (source_type=scan)
- contract_native.pdf: PDF text + bảng kẻ vector (source_type=native, 2 trang)
- invoice_image.png  : ảnh hoá đơn (đầu vào ảnh)
"""
from __future__ import annotations

import argparse
from pathlib import Path

try:
    import pymupdf as fitz
except ImportError:  # pragma: no cover
    import fitz  # type: ignore
from PIL import Image, ImageDraw, ImageFont

FONT_CANDIDATES = [
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
    "/usr/share/fonts/truetype/noto/NotoSans-Regular.ttf",
]


def find_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for p in FONT_CANDIDATES:
        if Path(p).exists():
            try:
                return ImageFont.truetype(p, size)
            except Exception:
                continue
    return ImageFont.load_default()


def make_invoice_image(out_png: Path, width: int = 1240, height: int = 1754) -> None:
    img = Image.new("RGB", (width, height), "white")
    d = ImageDraw.Draw(img)
    f_title = find_font(36)
    f_body = find_font(22)
    f_small = find_font(18)
    d.text((60, 50), "HÓA ĐƠN GIÁ TRỊ GIA TĂNG", fill="black", font=f_title)
    d.text((60, 110), "Số: 0000123 - Ngày 24 tháng 12 năm 2026", fill="black", font=f_body)
    d.text((60, 150), "Đơn vị bán: CÔNG TY TNHH GIẢI PHÁP SỐ VIỆT NAM", fill="black", font=f_body)
    d.text((60, 185), "Mã số thuế: 0101234567", fill="black", font=f_body)

    x0, y0 = 60, 250
    col_w = [80, 420, 120, 130, 180, 190]
    headers = ["STT", "Tên hàng hóa, dịch vụ", "Đơn vị", "Số lượng", "Đơn giá", "Thành tiền"]
    rows = [
        ["1", "Dịch vụ OCR tài liệu", "Gói", "2", "1.500.000", "3.000.000"],
        ["2", "Hỗ trợ kỹ thuật", "Tháng", "1", "500.000", "500.000"],
    ]
    row_h = 56
    xs = [x0]
    for w in col_w:
        xs.append(xs[-1] + w)
    n_rows = len(rows) + 1
    y1 = y0 + row_h * n_rows
    d.rectangle([x0, y0, xs[-1], y1], outline="black", width=2)
    for x in xs[1:-1]:
        d.line([x, y0, x, y1], fill="black", width=2)
    for i in range(1, n_rows):
        y = y0 + i * row_h
        d.line([x0, y, xs[-1], y], fill="black", width=2)
    for c, h in enumerate(headers):
        d.text((xs[c] + 8, y0 + 14), h, fill="black", font=f_small)
    for r, row in enumerate(rows, start=1):
        for c, val in enumerate(row):
            d.text((xs[c] + 8, y0 + r * row_h + 14), val, fill="black", font=f_small)
    d.text((640, y1 + 30), "Cộng tiền hàng: 3.500.000", fill="black", font=f_body)
    d.text((640, y1 + 70), "Thuế GTGT (10%): 350.000", fill="black", font=f_body)
    d.text((640, y1 + 110), "Tổng cộng: 3.850.000", fill="black", font=f_body)
    d.text((60, y1 + 200), "Người lập biểu                Người bán hàng", fill="black", font=f_small)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_png)


def make_contract_native(out_pdf: Path) -> None:
    doc = fitz.open()
    for page_no in (1, 2):
        page = doc.new_page(width=595, height=842)
        y = 70
        if page_no == 1:
            page.insert_text((60, y), "HOP DONG DICH VU SO 128/2026", fontsize=18, fontname="helv")
            y += 36
            page.insert_text((60, y), "Ben A: CONG TY TNHH GIAI PHAP SO VIET NAM - MST 0101234567", fontsize=11, fontname="helv")
            y += 20
            page.insert_text((60, y), "Ben B: CONG TY CO PHAN ABC - MST 0107654321", fontsize=11, fontname="helv")
            y += 30
            page.insert_text((60, y), "Dieu 1. Noi dung dich vu va gia tri hop dong:", fontsize=13, fontname="helv")
            y += 24
            # Bảng kẻ khung vector
            x0, row_h = 60, 24
            col_w = [50, 200, 70, 90, 85]
            rows = [
                ["STT", "Hang muc", "Don vi", "So luong", "Thanh tien"],
                ["1", "Dich vu OCR tai lieu", "Goi", "2", "3.000.000"],
                ["2", "Ho tro ky thuat", "Thang", "1", "500.000"],
                ["", "Tong cong", "", "", "3.500.000"],
            ]
            xs = [x0]
            for w in col_w:
                xs.append(xs[-1] + w)
            y_top = y
            y_bot = y_top + row_h * len(rows)
            for i in range(len(rows) + 1):
                yy = y_top + i * row_h
                page.draw_line((x0, yy), (xs[-1], yy), color=(0, 0, 0), width=0.8)
            for x in xs:
                page.draw_line((x, y_top), (x, y_bot), color=(0, 0, 0), width=0.8)
            for r, row in enumerate(rows):
                for c, val in enumerate(row):
                    if val:
                        page.insert_text((xs[c] + 4, y_top + r * row_h + 16), val, fontsize=9, fontname="helv")
            y = y_bot + 36
            page.insert_text((60, y), "Dieu 2. Phuong thuc thanh toan: chuyen khoan trong vong 15 ngay.", fontsize=11, fontname="helv")
        else:
            page.insert_text((60, y), "PHU LUC HOP DONG - DIEU KHOAN BAO MAT", fontsize=16, fontname="helv")
            y += 34
            for idx, line in enumerate(
                [
                    "1. Hai ben co trach nhiem bao mat thong tin du lieu ca nhan cua khach hang.",
                    "2. Du lieu OCR duoc luu tru tren ha tang noi bo, khong chia se cho ben thu ba.",
                    "3. Thoi han bao mat: 05 nam ke tu ngay ket thuc hop dong.",
                ],
                start=1,
            ):
                page.insert_text((60, y), line, fontsize=11, fontname="helv")
                y += 22
        page.insert_text((60, 800), f"Trang {page_no}", fontsize=9, fontname="helv")
    out_pdf.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(out_pdf))
    doc.close()


def make_scan_pdf(out_pdf: Path, tmp_png: Path) -> None:
    make_invoice_image(tmp_png)
    img = Image.open(tmp_png).convert("RGB")
    out_pdf.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_pdf, "PDF", resolution=150.0)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/samples")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    png = out / "invoice_image.png"
    make_invoice_image(png)
    make_scan_pdf(out / "invoice_scan.pdf", png)
    make_contract_native(out / "contract_native.pdf")
    print(f"Đã tạo mẫu trong {out}:")
    for f in sorted(out.iterdir()):
        print(" -", f)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
