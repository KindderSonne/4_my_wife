#!/usr/bin/env bash
# Thiết lập nhanh trên Colab/terminal: clone (hoặc pull) repo public và cài thư viện cơ bản.
# Dùng trong notebook thì không cần script này (BLOCK 0 đã làm tương đương).
set -euo pipefail

REPO_DIR="${REPO_DIR:-/content/4_my_wife}"
REPO_URL="${REPO_URL:-https://github.com/KindderSonne/4_my_wife.git}"
DATA_DIR="${OCR_DATA_DIR:-/content/drive/MyDrive/ocr_data}"

if [ ! -d "$REPO_DIR/.git" ]; then
  git clone "$REPO_URL" "$REPO_DIR"
else
  git -C "$REPO_DIR" pull --ff-only || true
fi
cd "$REPO_DIR"
python3 -m pip install -q -r requirements.txt
mkdir -p "$DATA_DIR/inbox" "$DATA_DIR/exports"

echo "Repo: $REPO_DIR"
echo "OCR_DATA_DIR=$DATA_DIR"
echo "Chạy ví dụ (mock, không cần GPU):"
echo "  OCR_DATA_DIR=$DATA_DIR PYTHONPATH=$REPO_DIR/src python3 -m ocr.cli run $DATA_DIR/inbox --run-id demo-mock --model mock"
