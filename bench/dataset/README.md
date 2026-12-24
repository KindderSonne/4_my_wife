# Bộ dữ liệu benchmark

Mỗi case là một thư mục con chứa **1 file đầu vào** (`input.pdf`, `input.png`, ...) và `ground_truth.json`:

```json
{
  "pages": [
    {
      "page": 1,
      "text": "Toàn bộ chữ trên trang, KHÔNG gồm nội dung trong bảng.",
      "tables": [
        {"headers": ["STT", "Tên hàng"], "rows": [["1", "Gói A"], ["2", "Gói B"]]}
      ]
    }
  ]
}
```

- `text`: dùng cho CER/WER (phần chữ ngoài bảng).
- `tables`: dùng cho `table_cell_f1` và `table_row_exact`; thứ tự bảng trên trang phải khớp thứ tự model trả về.

Chạy benchmark và xem báo cáo:

```bash
PYTHONPATH=src python bench/run_benchmark.py --dataset bench/dataset --model mock
```

Dữ liệu thật (hoá đơn/hợp đồng) không nên commit vào repo; để ở thư mục riêng ngoài git và truyền `--dataset /duong/dan/rieng`.
