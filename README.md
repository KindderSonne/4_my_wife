# OCR hoá đơn / hợp đồng (PDF + ảnh, có bảng) bằng VLM

Pipeline OCR cho tài liệu tiếng Việt/Anh: phân loại từng trang PDF (`scan` / `native` / `hybrid`), render trang thành PNG, gọi VLM qua **vLLM** (OpenAI-compatible), hậu xử lý thành **HTML + `rows_json`**, lưu trữ bền vững và **resume được** khi Colab bị ngắt.

- Notebook chạy trên **Google Colab free (T4)** — không cần sửa code: [`notebooks/colab_free_ocr.ipynb`](notebooks/colab_free_ocr.ipynb)
- Repo công khai: <https://github.com/KindderSonne/4_my_wife>
- Dữ liệu tài liệu **không** nằm trong repo (xem `.gitignore`); trên Colab dữ liệu lưu ở Google Drive `MyDrive/ocr_data`.

## Kiến trúc

```text
PDF/ảnh → [classify từng trang] → [router routing.yaml] → render PNG (DPI theo route)
        → model adapter (vLLM: PaddleOCR-VL 1.5 | Qwen3-VL-8B INT4 | mock)
        → postprocess (HTML + rows_json, validate) → lưu manifests + SQLite index → export
```

- **Phân loại trang** (`src/ocr/classify.py`): `scan` (ảnh scan, không text layer), `native` (có text layer, không bị ảnh lớn phủ), `hybrid` (text layer + ảnh lớn phủ trang). Kèm gợi ý bảng (`has_table_hint`).
- **Routing** (`config/routing.yaml`): chọn `model`, `prompt`, `dpi`, `input_mode` (`image` / `image+text`) theo loại trang. Có thể ép model/prompt/dpi bằng CLI. Mapping model theo loại trang là **giả thuyết ban đầu**, sẽ tinh chỉnh sau khi benchmark bằng `bench/run_benchmark.py`.
- **Model adapter** (`src/ocr/models/`): tất cả gọi chung endpoint vLLM OpenAI-compatible:
  - `paddleocr-vl-1.5` → `PaddlePaddle/PaddleOCR-VL-1.5`, prompt `OCR:`, phù hợp scan/hoá đơn nhiều bảng.
  - `paddleocr-vl-1.8` → `PaddlePaddle/PaddleOCR-VL-1.8`, prompt `OCR:` (model card dùng vLLM 0.19.0).
  - `qwen3-vl-8b-int4` → `cyankiwi/Qwen3-VL-8B-Instruct-AWQ-4bit` (~6–8GB VRAM), prompt `full_page_html_v1`, phù hợp native/hybrid/hợp đồng.
  - `ovisocr3` → `ATH-MaaS/OvisOCR3` (0.8B, nền Qwen3.5-0.8B), prompt `document_markdown` (Markdown + bảng HTML, model card dùng vLLM 0.22.1 + `gdn_prefill_backend=triton`).
  - `mock` → adapter giả để test toàn bộ pipeline trên CPU, không cần GPU.
- **Đầu ra mỗi trang** (`schema_version: 1`): `html` (tài liệu dạng HTML giữ thứ tự đọc, bảng `<table>` có `colspan/rowspan`) + `rows_json` (mỗi bảng: `table_id`, `bbox`, `n_rows`, `n_cols`, `headers`, `rows`, `cells` có rowspan/colspan, `warnings`).

## Chạy nhanh trên Google Colab (khuyến nghị)

1. Mở `notebooks/colab_free_ocr.ipynb` trên Colab (hoặc tải lên), chọn `Runtime → Change runtime type → T4 GPU`.
2. Chạy **BLOCK 0** (mount Drive, clone repo, cài `requirements.txt`, tạo hàm tiện ích).
3. Chọn **một** session model (mỗi session chỉ nên chạy một model; đổi model thì `Runtime → Restart session` rồi chạy lại BLOCK 0):
   - **BLOCK A**: Qwen3-VL-8B INT4 (A1 khởi động vLLM → A2 chạy OCR → A3 xem/xuất → A4 dừng server).
   - **BLOCK B**: PaddleOCR-VL 1.5 (B1 → B2 → B3 → B4).
   - **BLOCK F**: OvisOCR3 — tự cài `vllm==0.22.1`, chạy `--gdn-prefill-backend triton` (F1 → F2 → F3 → F4).
   - **BLOCK G**: PaddleOCR-VL 1.8 — tự cài `vllm==0.19.0` (G1 → G2 → G3 → G4).
   - Mỗi block tự dừng server cũ và tự cài `vllm` nếu phiên chưa có; không cần chỉnh code.
4. Đưa tài liệu vào `MyDrive/ocr_data/inbox` bằng **BLOCK C** (upload) hoặc copy tay; chạy **BLOCK E** nếu muốn sinh file mẫu thử ngay.
5. Kết quả xuất trong `MyDrive/ocr_data/exports/<run-id>/`: `*.html`, `*.document.json`, `<run-id>.tables.jsonl`, `csv/*.csv`.

Chạy lại cell OCR sau khi Colab ngắt: trang nào đã xong sẽ được bỏ qua (resume theo từng trang).

## Chạy local / test không cần GPU

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt
export PYTHONPATH=src

# Tạo file mẫu tổng hợp (hoá đơn scan, ảnh hoá đơn, hợp đồng native 2 trang)
python scripts/make_samples.py --out data/samples

# Chạy toàn bộ pipeline với model mock (không cần GPU/vLLM)
export OCR_DATA_DIR=data
python -m ocr.cli run data/samples --run-id demo-mock --model mock --workers 2
python -m ocr.cli status
python -m ocr.cli export --run-id demo-mock --out exports/demo --formats html,json,jsonl,csv

# Chỉ phân loại trang
python -m ocr.cli classify data/samples/invoice_scan.pdf

# Test
pytest -q
```

## Lệnh CLI

| Lệnh | Mục đích |
|---|---|
| `python -m ocr.cli run <file/thư mục...> --run-id ID --model MODEL` | Chạy OCR, tự resume trang đã xong. `--model auto` để routing từng trang. Tùy chọn: `--prompt`, `--dpi`, `--input-mode`, `--workers`, `--force`, `--no-recurse` |
| `python -m ocr.cli status [--run-id ID] [--json]` | Tiến độ từng run/tài liệu: trang xong, bảng, cảnh báo, lỗi |
| `python -m ocr.cli export --run-id ID\|all --out DIR --formats html,json,jsonl,csv` | Xuất kết quả |
| `python -m ocr.cli classify <file...>` | Chỉ phân loại scan/native/hybrid, không gọi VLM |
| `python -m ocr.cli rebuild-index` | Dựng lại SQLite index từ manifests |

## Lưu trữ dữ liệu

```text
OCR_DATA_DIR/                     # local: ./data ; Colab: /content/drive/MyDrive/ocr_data
  raw/<doc_id>/meta.json, original file      # file gốc bất biến (doc_id = sha256)
  pages/<doc_id>/p0001_300dpi.png            # ảnh render cache
  runs/<run_id>/
    meta.json                                # model, prompt, thời gian, trạng thái
    docs/<doc_id>/
      meta.json
      raw/p0001.txt                          # response thô của VLM (debug / parse lại)
      pages/p0001.html, p0001.json           # HTML + rows_json từng trang
      document.html, document.json           # ghép toàn tài liệu
      errors.jsonl                           # lỗi từng trang (nếu có)
  exports/...                                # kết quả export
OCR_DB_PATH/index.db                         # SQLite index (rebuild được từ manifests)
```

- Manifests JSON trên đĩa là **nguồn sự thật**; SQLite chỉ để tra cứu và luôn `rebuild-index` được (phù hợp khi để dữ liệu trên Google Drive FUSE).
- Mỗi run cố định một model; đổi model dùng `run-id` khác → kết quả các model không ghi đè nhau, tiện so sánh.
- Ghi file qua tmp + `os.replace` để không hỏng dữ liệu khi Colab ngắt.

## Cấu hình model / routing

`config/models.yaml`:

```yaml
models:
  qwen3-vl-8b-int4:
    backend: vllm_openai
    model_name: qwen3-vl-8b-int4       # khớp --served-model-name của vLLM
    base_url: http://127.0.0.1:8000/v1 # ghi đè bằng env OCR_MODEL_BASE_URL
    prompt: full_page_html_v1
    max_tokens: 6144
    extra_body:
      chat_template_kwargs: {enable_thinking: false}
  paddleocr-vl-1.5:
    backend: paddleocr_vl
    model_name: paddleocr-vl-1.5
    base_url: http://127.0.0.1:8000/v1
    prompt: paddle_ocr_v1
  paddleocr-vl-1.8:
    backend: paddleocr_vl
    model_name: paddleocr-vl-1.8
    prompt: paddle_ocr_v1
  ovisocr3:
    backend: vllm_openai
    model_name: ovisocr3
    prompt: ovisocr3_document_markdown_v1
    max_tokens: 8192
    extra_body:
      chat_template_kwargs: {enable_thinking: false}
  mock:
    backend: mock
```

`config/routing.yaml` chọn theo `source_type` (`scan` / `native` / `hybrid`), `has_table_hint`; route đầu tiên khớp sẽ được dùng.

Lệnh `vllm serve` tương ứng (đã đóng gói trong notebook):

```bash
# Qwen3-VL-8B INT4 (T4 dùng dtype half)
vllm serve cyankiwi/Qwen3-VL-8B-Instruct-AWQ-4bit --served-model-name qwen3-vl-8b-int4 \
  --dtype half --max-model-len 16384 --gpu-memory-utilization 0.90 \
  --limit-mm-per-prompt '{"image": 1}' --port 8000

# PaddleOCR-VL 1.5
vllm serve PaddlePaddle/PaddleOCR-VL-1.5 --served-model-name paddleocr-vl-1.5 \
  --trust-remote-code --dtype half --max-model-len 16384 --max-num-batched-tokens 16384 \
  --gpu-memory-utilization 0.90 --no-enable-prefix-caching --mm-processor-cache-gb 0 --port 8000

# PaddleOCR-VL 1.8 (model card dùng vLLM 0.19.0)
vllm serve PaddlePaddle/PaddleOCR-VL-1.8 --served-model-name paddleocr-vl-1.8 \
  --trust-remote-code --dtype half --max-model-len 16384 --max-num-batched-tokens 16384 \
  --gpu-memory-utilization 0.90 --no-enable-prefix-caching --mm-processor-cache-gb 0 --port 8000

# OvisOCR3 (model card yêu cầu vLLM 0.22.1)
vllm serve ATH-MaaS/OvisOCR3 --served-model-name ovisocr3 \
  --trust-remote-code --dtype half --max-model-len 16384 --gpu-memory-utilization 0.80 \
  --limit-mm-per-prompt '{"image": 1}' --gdn-prefill-backend triton --port 8000
```

> Các phiên bản vLLM trong notebook (B: mới nhất, G: 0.19.0, F: 0.22.1) lấy theo model card tương ứng. Khi benchmark trên GPU khác T4 có thể bỏ `--dtype half` để dùng bfloat16 gốc.

## Benchmark chọn model theo loại trang

Đặt dữ liệu có ground truth vào `bench/dataset/<case>/` gồm file đầu vào (`input.pdf`, `input.png`, ...) và `ground_truth.json`:

```json
{"pages": [{"page": 1, "text": "toàn bộ chữ trên trang...", "tables": [{"headers": ["STT", "Tên"], "rows": [["1", "Gói A"]]}]}]}
```

Chạy:

```bash
PYTHONPATH=src python bench/run_benchmark.py --dataset bench/dataset --model mock          # thử luồng, không cần GPU
PYTHONPATH=src python bench/run_benchmark.py --dataset bench/dataset --model paddleocr-vl-1.5
PYTHONPATH=src python bench/run_benchmark.py --dataset bench/dataset --model paddleocr-vl-1.8
PYTHONPATH=src python bench/run_benchmark.py --dataset bench/dataset --model qwen3-vl-8b-int4
PYTHONPATH=src python bench/run_benchmark.py --dataset bench/dataset --model ovisocr3
```

Metrics: `CER`, `WER` (text sau chuẩn hoá NFC), `table_cell_f1`, `table_row_exact`. Báo cáo lưu ở `data/benchmark/`. Từ kết quả benchmark, cập nhật `config/routing.yaml` để chọn model tốt nhất cho `scan` / `native` / `hybrid`.

## Giới hạn & lưu ý

- Qwen3-VL-8B AWQ 4-bit trên Colab T4 cần `--dtype half` (Turing không có bf16); nếu vLLM báo thiếu VRAM, giảm `--gpu-memory-utilization` hoặc `--max-model-len`, hoặc chỉ chạy PaddleOCR-VL 1.5.
- Phiên bản vLLM cần hỗ trợ kiến trúc Qwen3-VL / PaddleOCR-VL / OvisOCR3; notebook cài đúng phiên bản gợi ý theo từng block. Nếu vừa cài vllm mà import lỗi, chọn `Runtime → Restart session` rồi chạy lại từ BLOCK 0.
- OvisOCR3 xuất Markdown kèm bảng HTML và thẻ `<img src="images/bbox_...">`; `postprocess` đổi heading/đoạn văn Markdown thành HTML và parse bảng HTML thành `rows_json` như các model khác. Model card khuyến nghị vLLM 0.22.1 + `--gdn-prefill-backend triton`.
- Chất lượng bảng phụ thuộc model/prompt/DPI; mọi bất thường (bảng rỗng, dòng lệch cột, output rỗng) đều được ghi vào `warnings` của trang để rà soát.
- PaddleOCR-VL trả về markdown/HTML; `postprocess` tự chuyển bảng markdown pipe sang `<table>` rồi parse `rows_json` như nhau cho cả hai model.

## Cấu trúc repo

```text
config/                 models.yaml, routing.yaml
src/ocr/                classify, ingest, router, prompts, postprocess, storage, pipeline, cli, models/*
bench/                  metrics.py, run_benchmark.py
scripts/                make_samples.py, colab_bootstrap.sh
notebooks/              colab_free_ocr.ipynb
tests/                  pytest (chạy CPU, có mock VLM)
```
