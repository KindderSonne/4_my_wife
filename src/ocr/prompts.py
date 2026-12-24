"""Prompt templates có version. Tên prompt kết thúc bằng _vN."""
from __future__ import annotations

from dataclasses import dataclass

from .classify import PageInfo


@dataclass
class PromptSpec:
    name: str
    system: str
    user_template: str


FULL_PAGE_HTML_SYSTEM = (
    "You are a precise document OCR and layout parsing engine. "
    "You transcribe document page images into clean HTML. "
    "You never explain, summarize or add commentary. Output HTML only."
)

FULL_PAGE_HTML_USER = """Transcribe this document page image into an HTML fragment.

Rules:
1. Output ONLY the HTML fragment. No markdown code fences, no explanation, no <html>/<body> wrapper.
2. Preserve reading order: headings as <h1>/<h2>/<h3>, paragraphs as <p>, lists as <ul>/<ol>/<li>.
   Split headings, parties, addresses and signature lines into separate <p> elements instead of one long paragraph.
3. Every table MUST be a <table> with <thead>/<tbody>/<tr>/<th>/<td>. Preserve colspan and rowspan exactly.
   Never drop, merge or reorder rows/cells. Keep all numbers, tax codes, dates and amounts exactly as shown.
   Put only plain text inside cells (no nested tables, no markdown).
4. Transcribe all visible text exactly in its original language (including Vietnamese diacritics).
   Do not translate, correct spelling, or invent content. Mark illegible parts as [unclear].
5. Do NOT output images, <img> tags, markdown images, base64 data, data: URIs, CSS or JavaScript.
   Logos, seals and pictures must be ignored; transcribe only their visible text if any.
6. If the page is blank, output exactly: <p></p>.
{reference_block}
"""

PADDLE_OCR_SYSTEM = ""
# Prompt cho PaddleOCR-VL 1.5 / 1.8 (cả trang): "OCR:" đơn thuần chỉ trả chữ theo thứ tự đọc,
# làm mất cấu trúc bảng trên trang scan. Bổ sung yêu cầu xuất bảng dạng HTML <table>.
PADDLE_OCR_USER = (
    "OCR:\n"
    "Extract all readable content of this page in natural reading order.\n"
    "Format EVERY table as an HTML <table> element with <tr>/<th>/<td> rows "
    "(preserve colspan/rowspan, all rows and columns, and cell text exactly).\n"
    "Never flatten table cells onto separate plain-text lines or drop the table structure.\n"
    "Output only the page content, no explanation, no code fences."
)

# Nguyên văn prompts/document_markdown.txt của ATH-MaaS/OvisOCR3
OVIS_DOCUMENT_MARKDOWN_SYSTEM = ""
OVIS_DOCUMENT_MARKDOWN_USER = (
    "Extract all readable content from the image in natural human reading order and output the result as a single "
    "Markdown document. For charts or images, represent them using an HTML image tag: "
    "<img src=\"images/bbox_{left}_{top}_{right}_{bottom}.jpg\" />, where left, top, right, bottom are bounding box "
    "coordinates scaled to [0, 1000). Format formulas as LaTeX. Format tables as HTML: <table>...</table>. "
    "Transcribe all other text as standard Markdown. Preserve the original text without translation or paraphrasing."
)

# Các prompt chỉ gửi ảnh + đúng 1 prompt tác vụ, không kèm system/reference text
TASK_ONLY_PROMPTS = {"paddle_ocr_v1", "ovisocr3_document_markdown_v1"}


PROMPTS: dict[str, PromptSpec] = {
    "full_page_html_v1": PromptSpec(
        name="full_page_html_v1",
        system=FULL_PAGE_HTML_SYSTEM,
        user_template=FULL_PAGE_HTML_USER,
    ),
    "paddle_ocr_v1": PromptSpec(
        name="paddle_ocr_v1",
        system=PADDLE_OCR_SYSTEM,
        user_template=PADDLE_OCR_USER,
    ),
    "ovisocr3_document_markdown_v1": PromptSpec(
        name="ovisocr3_document_markdown_v1",
        system=OVIS_DOCUMENT_MARKDOWN_SYSTEM,
        user_template=OVIS_DOCUMENT_MARKDOWN_USER,
    ),
}


def prompt_version(name: str) -> str:
    return name


def get_prompt(name: str) -> PromptSpec:
    if name not in PROMPTS:
        raise KeyError(f"Prompt không tồn tại: {name}. Có: {sorted(PROMPTS)}")
    return PROMPTS[name]


def build_messages(prompt_name: str, text_hint: str = "", input_mode: str = "image") -> list[dict]:
    """Trả về messages theo format OpenAI-compatible (text + image placeholder).

    Ảnh thật được adapter chèn sau (data URL) để giữ module này thuần text.
    """
    spec = get_prompt(prompt_name)
    if spec.name in TASK_ONLY_PROMPTS:
        return [{"role": "user", "content": [{"type": "text", "text": spec.user_template}]}]

    reference_block = ""
    if text_hint and "text" in (input_mode or ""):
        reference_block = (
            "\nReference text layer extracted from the PDF (for spelling reference only; "
            "trust the image for layout and tables, and ignore this block if empty):\n"
            "<reference>\n" + text_hint.strip() + "\n</reference>\n"
        )
    user_text = spec.user_template.format(reference_block=reference_block)
    messages: list[dict] = []
    if spec.system:
        messages.append({"role": "system", "content": spec.system})
    messages.append({"role": "user", "content": [{"type": "text", "text": user_text}]})
    return messages


def attach_image(messages: list[dict], image_data_url: str) -> list[dict]:
    """Chèn ảnh vào message user (trước hoặc sau text tuỳ prompt)."""
    out = []
    for m in messages:
        if m["role"] != "user":
            out.append(m)
            continue
        content = list(m["content"])
        image_part = {"type": "image_url", "image_url": {"url": image_data_url}}
        # PaddleOCR-VL recipe: ảnh đứng trước prompt text ("OCR:")
        content.insert(0, image_part)
        out.append({"role": "user", "content": content})
    return out
