#!/usr/bin/env bash
# Tạo / kiểm tra môi trường vLLM TÁCH BIỆT cho notebook Colab.
#
# Vì sao cần venv riêng:
# - Mỗi model (Qwen3-VL, PaddleOCR-VL, OvisOCR3) cần tổ hợp torch/transformers/vllm khác nhau.
# - Cài pip thẳng vào kernel Colab sẽ nâng/hạ torch/transformers khi process đã import -> lỗi
#   binary incompatible, ImportError, hoặc phải Restart session liên tục.
# - Ở đây chỉ tạo MỘT venv cố định (mặc định /content/ocr-vllm) với MỘT phiên bản vLLM.
#   Kernel notebook (pymupdf/pillow/pyyaml) và venv vLLM không đụng nhau.
#
# Biến môi trường:
#   OCR_VLLM_VENV      đường dẫn venv (mặc định /content/ocr-vllm)
#   OCR_VLLM_VERSION   phiên bản vLLM (mặc định 0.22.1 — bản OvisOCR3 yêu cầu,
#                      đồng thời hỗ trợ Qwen3-VL và PaddleOCR-VL)
#   OCR_VLLM_PYTHON    phiên bản Python cho venv (mặc định 3.12)
#   OCR_VLLM_FORCE=1   xoá venv cũ và cài lại dù đã đúng phiên bản
#
# Script idempotent: gọi lại khi venv đã đúng phiên bản chỉ kiểm tra rồi thoát.
set -euo pipefail

VENV_DIR="${OCR_VLLM_VENV:-/content/ocr-vllm}"
VLLM_VERSION="${OCR_VLLM_VERSION:-0.22.1}"
PYTHON_VERSION="${OCR_VLLM_PYTHON:-3.12}"
FORCE="${OCR_VLLM_FORCE:-0}"
MARKER="$VENV_DIR/.ocr_vllm_version"
VLLM_BIN="$VENV_DIR/bin/vllm"
VENV_PY="$VENV_DIR/bin/python"
NINJA_BIN="$VENV_DIR/bin/ninja"

print_env() {
  echo "Môi trường vLLM: $VENV_DIR (vllm $VLLM_VERSION)"
  if [ -x "$NINJA_BIN" ]; then
    echo "  ninja: $NINJA_BIN"
  else
    echo "  ninja: chưa có"
  fi
  "$VENV_PY" - <<'PY'
import importlib.metadata as md
import sys

for name in ("vllm", "torch", "transformers", "tokenizers", "openai"):
    try:
        print(f"  {name}: {md.version(name)}")
    except Exception:
        print(f"  {name}: ?")

err = None
try:
    import vllm
    print(f"  import vllm: {getattr(vllm, '__version__', '?')}")
except Exception as e:  # pragma: no cover - chỉ chạy trên Colab/GPU
    err = e
    print(f"  import vllm: LỖI: {type(e).__name__}: {e}")

try:
    import torch
    print(f"  torch.cuda.is_available(): {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"  GPU: {torch.cuda.get_device_name(0)}")
except Exception as e:
    print(f"  import torch: LỖI: {type(e).__name__}: {e}")

if err is not None:
    sys.exit(1)
PY
}

PY_HOST="$(command -v python3 || command -v python || true)"
if [ -z "$PY_HOST" ]; then
  echo "LỖI: không tìm thấy python3" >&2
  exit 1
fi

# Ưu tiên uv (nhanh, resolve sạch); nếu chưa có thì cài uv vào host (chỉ thêm binary uv,
# không đụng torch/transformers của kernel) rồi fallback venv+pip nếu vẫn không có.
if ! command -v uv >/dev/null 2>&1; then
  "$PY_HOST" -m pip install -q uv >/dev/null 2>&1 || true
fi
UV_BIN="$(command -v uv || true)"
if [ -z "$UV_BIN" ] && [ -x "$HOME/.local/bin/uv" ]; then
  UV_BIN="$HOME/.local/bin/uv"
fi

# ninja cần cho FlashInfer JIT compile (nếu có dùng); cũng bổ sung cho venv cũ đã tạo trước đây.
install_extra_pkgs() {
  if [ -n "$UV_BIN" ]; then
    "$UV_BIN" pip install --python "$VENV_PY" ninja
  else
    "$VENV_PY" -m pip install -q ninja
  fi
}

if [ "$FORCE" != "1" ] && [ -x "$VLLM_BIN" ] && [ -x "$VENV_PY" ] \
   && [ "$(cat "$MARKER" 2>/dev/null || true)" = "$VLLM_VERSION" ]; then
  if [ ! -x "$NINJA_BIN" ]; then
    echo "Bổ sung ninja vào venv hiện có ($VENV_DIR)..."
    install_extra_pkgs || echo "CẢNH BÁO: không cài được ninja (không bắt buộc khi đã tắt FlashInfer sampler)" >&2
  fi
  print_env
  exit 0
fi

if [ -e "$VENV_DIR" ]; then
  echo "Xoá môi trường cũ ($VENV_DIR) để tạo lại với vllm==$VLLM_VERSION..."
  rm -rf "$VENV_DIR"
fi

echo "Đang tạo venv $VENV_DIR (Python $PYTHON_VERSION) + cài vllm==$VLLM_VERSION (có thể mất 3-8 phút)..."
if [ -n "$UV_BIN" ]; then
  "$UV_BIN" venv --python "$PYTHON_VERSION" "$VENV_DIR"
  # --torch-backend=auto chọn wheel torch khớp CUDA driver hiện tại (Colab T4).
  if ! "$UV_BIN" pip install --python "$VENV_PY" --torch-backend=auto "vllm==$VLLM_VERSION" ninja; then
    echo "Cài với --torch-backend=auto thất bại, thử lại với wheel torch mặc định..."
    "$UV_BIN" pip install --python "$VENV_PY" "vllm==$VLLM_VERSION" ninja
  fi
else
  "$PY_HOST" -m venv "$VENV_DIR"
  "$VENV_PY" -m pip install -q -U pip
  "$VENV_PY" -m pip install -q "vllm==$VLLM_VERSION" ninja
fi

if [ ! -x "$VLLM_BIN" ]; then
  echo "LỖI: cài xong nhưng không thấy $VLLM_BIN" >&2
  exit 1
fi
print_env
echo "$VLLM_VERSION" > "$MARKER"
