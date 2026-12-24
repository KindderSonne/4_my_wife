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
  - `paddleocr-vl-1.5` → `PaddlePaddle/PaddleOCR-VL-1.5`, prompt `paddle_ocr_v1` (bắt đầu `OCR:` + yêu cầu xuất bảng dạng `<table>` HTML, `max_tokens: 8192`), phù hợp scan/hoá đơn nhiều bảng.
  - `paddleocr-vl-1.8` → `PaddlePaddle/PaddleOCR-VL-1.8`, cùng prompt `paddle_ocr_v1` (model card test với vLLM 0.19.0; notebook mặc định dùng chung vLLM 0.22.1, đổi được bằng `OCR_VLLM_VERSION`).
    > Lưu ý: PaddleOCR-VL gốc là pipeline 2 tầng (layout detection + crop từng vùng). Khi gọi cả trang bằng `OCR:` đơn thuần, model chỉ trả chữ theo thứ tự đọc và làm mất cấu trúc bảng; prompt trong repo đã bổ sung chỉ dẫn xuất bảng HTML. Prompt cũng sửa parser bảng markdown để nối tiếp bảng qua dòng trống (Paddle hay chèn dòng trống giữa các nhóm dòng). Muốn thử lại các trang đã lưu: thêm `"--force"` vào B2/G2.
  - `qwen3-vl-8b-int4` → `cyankiwi/Qwen3-VL-8B-Instruct-AWQ-4bit` (~6–8GB VRAM), prompt `full_page_html_v1`, phù hợp native/hybrid/hợp đồng.
  - `ovisocr3` → `ATH-MaaS/OvisOCR3` (0.8B, nền Qwen3.5-0.8B), prompt `document_markdown` (Markdown + bảng HTML, model card dùng vLLM 0.22.1 + `gdn_prefill_backend=triton`).
  - `mock` → adapter giả để test toàn bộ pipeline trên CPU, không cần GPU.
- **Đầu ra mỗi trang** (`schema_version: 1`): `html` (tài liệu dạng HTML giữ thứ tự đọc, bảng `<table>` có `colspan/rowspan`) + `rows_json` (mỗi bảng: `table_id`, `bbox`, `n_rows`, `n_cols`, `headers`, `rows`, `cells` có rowspan/colspan, `warnings`).
- **Kiểm tra chất lượng output** (`postprocess.validate_page_output` + adapter ghi `finish_reason`/`max_tokens`): loại bỏ ảnh `data:image/...;base64,...` và thẻ HTML dở dang khỏi HTML; cảnh báo khi model hết `max_tokens` (`finish_reason=length`), output rỗng/chỉ có ảnh, hoặc thẻ HTML bị cắt. Prompt `full_page_html_v1` cũng cấm model xuất `<img>`/base64/CSS/JS.

## Hướng dẫn chạy trên Google Colab (free T4)

### 1. Mở notebook

Mở trực tiếp từ GitHub bằng link Colab:

```text
https://colab.research.google.com/github/KindderSonne/4_my_wife/blob/main/notebooks/colab_free_ocr.ipynb
```

Hoặc mở Colab mới → `File → Open notebook → GitHub` → dán `KindderSonne/4_my_wife` → chọn `notebooks/colab_free_ocr.ipynb`. Cũng có thể tải file `notebooks/colab_free_ocr.ipynb` lên Colab thủ công.

### 2. Bật GPU T4

`Runtime → Change runtime type → Hardware accelerator: T4 GPU → Save`.
Kiểm tra bằng `!nvidia-smi` (hoặc xem dòng `GPU:` sau khi chạy BLOCK 0). Colab free đôi khi hết T4, thử lại vài phút sau.

### 3. Chạy BLOCK 0 — Chuẩn bị (1 lần mỗi session)

Chạy cell **BLOCK 0 — CHUẨN BỊ**:
- Cấp quyền truy cập Google Drive khi được hỏi (**Connect/Allow**).
- Notebook tự clone repo public về `/content/4_my_wife`, cài `pymupdf`, `pillow`, `pyyaml` vào kernel, tạo thư mục dữ liệu `MyDrive/ocr_data/{inbox,exports}` và định nghĩa các hàm khởi động/dừng vLLM, xem kết quả (`view_run`).
- **vLLM không được cài vào kernel notebook.** Nó nằm trong một venv riêng `/content/ocr-vllm`, được tạo tự động bởi `scripts/colab_vllm_env.sh` ở cell X1 đầu tiên (≈3–8 phút, chỉ 1 lần mỗi session) và dùng chung cho mọi model. `torch`/`transformers` trong venv không đụng tới kernel, nên không cần `Restart session` khi đổi model.

Khi thấy `Setup xong. DATA_DIR = ...` và dòng `GPU: Tesla T4 ...` là sẵn sàng.

### 4. Nạp tài liệu vào hàng đợi

Chọn một trong các cách:
- **BLOCK C**: chạy cell, chọn file PDF/ảnh từ máy → lưu vào `MyDrive/ocr_data/inbox`.
- Copy file trực tiếp trên Google Drive vào `MyDrive/ocr_data/inbox` (tiện khi upload nhiều file lớn).
- **BLOCK E** (tuỳ chọn): sinh 3 file mẫu (hoá đơn scan PDF, ảnh hoá đơn PNG, hợp đồng native 2 trang) vào `inbox/` để thử ngay.

### 5. Chạy một session model — chọn đúng 1 block

Chỉ chạy **một** model cho mỗi session Colab. Mỗi block tự dừng server cũ và chạy theo thứ tự các cell:

| Block | Model | VRAM | Run-id | Các cell |
|---|---|---|---|---|
| **BLOCK A** | Qwen3-VL-8B INT4 | ~6–8GB | `qwen3-vl-8b-int4` | A1 khởi động → A2 OCR → A3 xuất/xem → A4 dừng |
| **BLOCK B** | PaddleOCR-VL 1.5 (0.9B) | nhẹ | `paddleocr-vl-1.5` | B1 → B2 → B3 → B4 |
| **BLOCK F** | OvisOCR3 (0.8B) | nhẹ | `ovisocr3` | F1 → F2 → F3 → F4 |
| **BLOCK G** | PaddleOCR-VL 1.8 (0.9B) | nhẹ | `paddleocr-vl-1.8` | G1 → G2 → G3 → G4 |

Tất cả block dùng chung venv `/content/ocr-vllm` với vLLM `0.22.1` (bản OvisOCR3 yêu cầu, đồng thời hỗ trợ kiến trúc Qwen3-VL và PaddleOCR-VL). Muốn đổi phiên bản vLLM cho cả phiên: chạy `import os; os.environ["OCR_VLLM_VERSION"] = "0.19.0"` rồi `ensure_vllm_env(force=True)` (ví dụ để thử PaddleOCR-VL 1.8 theo model card); đặt lại `"0.22.1"` trước khi dùng các block khác.

Ví dụ chạy Qwen3-VL-8B INT4:
1. **A1**: tạo/kiểm tra venv vLLM (lần đầu 3–8 phút) + tải model (~6–8 phút). Chờ đến dòng `Server sẵn sàng sau ...s. model: ['qwen3-vl-8b-int4']`. Log ở `/content/vllm_server.log`.
2. **A2**: chạy OCR toàn bộ file trong `inbox/`. Theo dõi từng dòng `trang x/y OK ...`; cuối cell có `=== TỔNG KẾT ===`.
3. **A3**: xem `status`, xuất kết quả vào `MyDrive/ocr_data/exports/qwen3-vl-8b-int4/` rồi hiển thị bảng (DataFrame) + HTML ngay trong notebook.
4. **A4**: dừng server (giải phóng VRAM).

Muốn chạy model khác: **không cần Restart session** — chỉ cần chạy block model mới (X1 tự dừng server cũ rồi khởi động model mới trên cùng venv). Các run-id khác nhau nên kết quả không ghi đè nhau.

Muốn xem trước phân loại từng trang (`scan`/`native`/`hybrid`, kích thước, bảng hint) mà không cần GPU: chạy **BLOCK X** (`python -m ocr.cli classify <inbox>`).

### 6. Kết quả nằm ở đâu

Sau khi export (A3/B3/F3/G3 hoặc **BLOCK D** để xem `status` và xuất tất cả run):

```text
MyDrive/ocr_data/
  inbox/                                  # file đầu vào
  exports/<run-id>/
    <ten>.html                            # toàn tài liệu dạng HTML, tên = tên file gốc (bỏ tiền tố hash)
    <ten>.document.json                   # JSON tổng hợp từng trang + bbox
    <run-id>.tables.jsonl                 # mỗi dòng 1 bảng (headers, rows)
    csv/<tên-file-gốc>.pdf_p1_p1_t1.csv   # mỗi bảng 1 file CSV, giữ tên file gốc
  runs/<run-id>/docs/<doc_id>/
    pages/p0001.html, p0001.json          # HTML + rows_json từng trang
    raw/p0001.txt                         # output thô của VLM
    document.html, document.json
```

> Tên file export: `purchase_order_vi.pdf` → `purchase_order_vi.html`, `purchase_order_vi.document.json`, `csv/purchase_order_vi.pdf_p1_p1_t1.csv` (không còn tiền tố 12 ký tự hash). Nếu 2 file trong cùng run trùng tên gốc thì file sau thêm `_2`, `_3`... để không ghi đè.

### 7. Colab bị ngắt giữa chừng → resume

Colab free có thể ngắt sau vài giờ hoặc khi idle:
1. Mở session Colab mới → chạy lại **BLOCK 0**.
2. Chạy lại block model cũ: cell khởi động server (A1/B1/F1/G1) rồi cell OCR (A2/B2/F2/G2).
3. Các trang đã có kết quả trên Drive sẽ được **bỏ qua tự động**; chỉ trang còn thiếu được xử lý tiếp. Dữ liệu không mất.

Có thể chạy lại cell OCR bao nhiêu lần cũng được, kể cả khi không ngắt.

### 8. Lỗi thường gặp

- **Không thấy GPU / T4**: kiểm tra `Runtime → Change runtime type`; Colab free đôi khi hết T4, thử lại sau.
- **Chờ vLLM quá lâu**: lần đầu đang tải weights; xem log bằng `!tail -n 60 /content/vllm_server.log`.
- **Thiếu VRAM (Qwen3-VL)**: giảm `--workers` trong cell A2 xuống `1`, hoặc dùng BLOCK B/F/G (model 0.8–0.9B rất nhẹ), hoặc `Runtime → Restart session` rồi chạy lại A1.
- **Lỗi `FileNotFoundError: 'ninja'` / FlashInfer khi profile run (GPU T4)**: notebook đời cũ để vLLM tự chọn FlashInfer; trên T4 FlashInfer cần JIT-compile bằng `ninja`/`nvcc` nên lỗi. Notebook mới đã đặt `--attention-backend TRITON_ATTN` + `VLLM_USE_FLASHINFER_SAMPLER=0`; nếu tab Colab đang mở vẫn dùng cell cũ, thêm 2 tuỳ chọn đó vào args (hoặc mở lại notebook / chạy lại BLOCK 0 rồi chạy lại X1). Script venv hiện có cũng tự cài bổ sung `ninja` khi `ensure_vllm_env()` chạy lại (không cần tạo lại venv).
- **Lỗi vLLM/transformers/torch**: json trong kernel không bị đổi; lỗi nằm trong venv `/content/ocr-vllm`. Thử `ensure_vllm_env(force=True)` (tạo lại venv) rồi chạy lại X1; nếu vẫn lỗi, xem 60 dòng cuối `/content/vllm_server.log` (có thể do model chưa hỗ trợ phiên bản vLLM đang dùng → đổi `OCR_VLLM_VERSION`).
- **Nếu trước đây đã lỡ cài/ nâng cấp vllm thủ công vào kernel**: `Runtime → Restart session` để kernel sạch rồi chạy lại BLOCK 0; vLLM giờ chỉ nằm trong `/content/ocr-vllm`, không đụng `torch`/`transformers` của kernel.
- **PaddleOCR-VL trả chữ tốt nhưng bảng bị phẳng thành từng dòng / 0 bảng**: prompt `paddle_ocr_v1` hiện đã yêu cầu xuất mọi bảng dạng HTML `<table>` và `max_tokens` tăng lên 8192; postprocess cũng parse được bảng markdown có dòng trống bên trong. Vì prompt đổi, các trang đã lưu trong run `paddleocr-vl-1.5`/`paddleocr-vl-1.8` phải chạy lại với `"--force"` (hoặc xoá `pages/p000X.json`). Nếu model 0.9B vẫn bỏ qua chỉ dẫn bảng, trang đó cần model full-page khác (BLOCK A Qwen3-VL hoặc BLOCK F OvisOCR3) hoặc pipeline layout detection chính thức của PaddleOCR.
- **Trang có cảnh báo**: xem `warnings` trong `p0001.json`, dòng `cảnh báo` ở `status` hoặc `view_run(...)`; thường gặp khi output rỗng, bị cắt vì `max_tokens`, chỉ có ảnh/base64, thẻ HTML dở dang, bảng lệch cột. Với lỗi nặng (cắt/base64), chạy lại cell OCR với `"--force"` hoặc dùng model/run-id khác.
- **Đã sửa code nhưng run cũ vẫn còn trang lỗi đã lưu**: thêm `"--force"` vào lệnh `run_cli("run", ...)` trong cell A2/B2/F2/G2 (xử lý lại cả trang đã có kết quả) hoặc xoá riêng file `pages/p000X.json` của trang lỗi trong `runs/<run-id>/docs/<doc_id>/` trên Drive.
- **Muốn chạy model theo routing tự động** (sau khi benchmark): sửa `config/routing.yaml`, rồi trong cell OCR đổi `--model` thành `auto` (cần các model được route cùng chạy trên server — với T4 15GB hãy route về cùng một model trước).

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
    max_tokens: 8192
  paddleocr-vl-1.8:
    backend: paddleocr_vl
    model_name: paddleocr-vl-1.8
    prompt: paddle_ocr_v1
    max_tokens: 8192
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
# Qwen3-VL-8B INT4 (T4 dùng dtype half, Triton attention thay vì FlashInfer)
vllm serve cyankiwi/Qwen3-VL-8B-Instruct-AWQ-4bit --served-model-name qwen3-vl-8b-int4 \
  --dtype half --attention-backend TRITON_ATTN --max-model-len 16384 --gpu-memory-utilization 0.90 \
  --limit-mm-per-prompt '{"image": 1}' --port 8000

# PaddleOCR-VL 1.5
vllm serve PaddlePaddle/PaddleOCR-VL-1.5 --served-model-name paddleocr-vl-1.5 \
  --trust-remote-code --dtype half --attention-backend TRITON_ATTN --max-model-len 16384 --max-num-batched-tokens 16384 \
  --gpu-memory-utilization 0.90 --no-enable-prefix-caching --mm-processor-cache-gb 0 --port 8000

# PaddleOCR-VL 1.8 (model card dùng vLLM 0.19.0)
vllm serve PaddlePaddle/PaddleOCR-VL-1.8 --served-model-name paddleocr-vl-1.8 \
  --trust-remote-code --dtype half --attention-backend TRITON_ATTN --max-model-len 16384 --max-num-batched-tokens 16384 \
  --gpu-memory-utilization 0.90 --no-enable-prefix-caching --mm-processor-cache-gb 0 --port 8000

# OvisOCR3 (model card yêu cầu vLLM 0.22.1)
vllm serve ATH-MaaS/OvisOCR3 --served-model-name ovisocr3 \
  --trust-remote-code --dtype half --attention-backend TRITON_ATTN --max-model-len 16384 --gpu-memory-utilization 0.80 \
  --limit-mm-per-prompt '{"image": 1}' --gdn-prefill-backend triton --port 8000
```

> Notebook dùng **một venv vLLM duy nhất** (`/content/ocr-vllm`) với `vllm==0.22.1` cho mọi block (OvisOCR3 yêu cầu 0.22.1; vLLM 0.22.1 hỗ trợ cả `PaddleOCRVLForConditionalGeneration`, `Qwen3VLForConditionalGeneration`, `Qwen3_5ForConditionalGeneration`). Với T4 (compute capability 7.5) notebook đặt `--attention-backend TRITON_ATTN` và `VLLM_USE_FLASHINFER_SAMPLER=0` để tránh FlashInfer JIT-compile (cần `nvcc`/`ninja`, dễ lỗi `FileNotFoundError: 'ninja'` khi profile run); script venv cài thêm gói `ninja` và `start_vllm` thêm `/content/ocr-vllm/bin` vào `PATH`. Nếu cần thử bản khác (ví dụ 0.19.0 cho PaddleOCR-VL 1.8), đặt `OCR_VLLM_VERSION` rồi chạy `ensure_vllm_env(force=True)` — không cài chồng vào kernel. Khi benchmark trên GPU khác T4 có thể bỏ `--dtype half` và `--attention-backend TRITON_ATTN` để dùng bfloat16/FlashInfer/FA mặc định.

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
- Phiên bản vLLM nằm trong venv riêng `/content/ocr-vllm` (mặc định 0.22.1), không cài vào kernel Colab; nếu cần đổi phiên bản hãy tạo lại venv bằng `ensure_vllm_env(force=True)` rồi chạy lại X1. Không `pip install` tay vào kernel vì dễ làm lệch `torch`/`transformers`.
- OvisOCR3 xuất Markdown kèm bảng HTML và thẻ `<img src="images/bbox_...">`; `postprocess` đổi heading/đoạn văn Markdown thành HTML và parse bảng HTML thành `rows_json` như các model khác. Model card khuyến nghị vLLM 0.22.1 + `--gdn-prefill-backend triton`.
- Chất lượng bảng phụ thuộc model/prompt/DPI; mọi bất thường (bảng rỗng, dòng lệch cột, output rỗng, output bị cắt vì `max_tokens`, chỉ có ảnh base64) đều được ghi vào `warnings` của trang để rà soát.
- PaddleOCR-VL trả về markdown/HTML; `postprocess` tự chuyển bảng markdown pipe sang `<table>` rồi parse `rows_json` như nhau cho cả hai model.

## Cấu trúc repo

```text
config/                 models.yaml, routing.yaml
src/ocr/                classify, ingest, router, prompts, postprocess, storage, pipeline, cli, models/*
bench/                  metrics.py, run_benchmark.py
scripts/                make_samples.py, colab_bootstrap.sh, colab_vllm_env.sh
notebooks/              colab_free_ocr.ipynb
tests/                  pytest (chạy CPU, có mock VLM)
```
