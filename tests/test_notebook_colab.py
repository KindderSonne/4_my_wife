import ast
import json
import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NB_PATH = ROOT / "notebooks" / "colab_free_ocr.ipynb"
ENV_SCRIPT = ROOT / "scripts" / "colab_vllm_env.sh"


def _nb() -> dict:
    return json.loads(NB_PATH.read_text(encoding="utf-8"))


def _code_cells() -> list[str]:
    return ["".join(c["source"]) for c in _nb()["cells"] if c["cell_type"] == "code"]


def test_notebook_is_valid_nbformat_and_code_parses():
    nb = _nb()
    assert nb["nbformat"] == 4 and nb["nbformat_minor"] >= 5
    for c in nb["cells"]:
        if c["cell_type"] == "code":
            ast.parse("".join(c["source"]))


def test_notebook_installs_no_vllm_into_kernel():
    code = "\n".join(_code_cells())
    # vLLM chỉ được cài/quản lý bởi script venv riêng
    assert "colab_vllm_env.sh" in code
    assert "ensure_vllm_env" in code
    # Không còn hàm ensure_vllm() cài pip vllm / import vllm trong kernel notebook
    assert not re.search(r"\bensure_vllm\s*\(", code)
    assert "import vllm" not in code
    assert "vllm==" not in code
    assert '"pip", "install", "-q", "-U"' not in code
    assert not re.search(r'"vllm",\s*"serve"', code)


def test_each_model_block_uses_shared_venv_and_has_viewer():
    cells = _code_cells()
    joined = "\n".join(cells)
    for tag in ("A", "B", "F", "G"):
        start = [c for c in cells if f"BLOCK {tag}1 —" in c]
        assert len(start) == 1, f"thiếu cell BLOCK {tag}1"
        assert "ensure_vllm_env()" in start[0]
        assert "start_vllm(" in start[0]
        # vLLM 0.22.1: model truyền positional, không dùng --model / --disable-log-requests
        assert '"--model"' not in start[0]
        assert "--disable-log-requests" not in start[0]
        # T4 (sm75): tránh FlashInfer JIT (lỗi thiếu ninja khi profile run)
        assert '"--attention-backend", "TRITON_ATTN"' in start[0]
        assert any(f"BLOCK {tag}2 —" in c for c in cells), f"thiếu cell BLOCK {tag}2"
        export = [c for c in cells if f"BLOCK {tag}3 —" in c]
        assert export and "view_run(" in export[0], f"BLOCK {tag}3 phải gọi view_run"
    assert "def ensure_vllm_env" in joined and "def view_run" in joined
    assert len(re.findall(r"view_run\(", joined)) >= 5  # 4 block + 1 hướng dẫn ở BLOCK D
    assert 'run_cli("classify"' in joined
    assert "OCR_VLLM_VERSION" in joined
    assert "--disable-log-requests" not in joined
    # "--model" chỉ còn dùng cho CLI ocr.cli run, không dùng cho vllm serve
    start_cells = [c for c in cells if re.search(r"BLOCK [ABFG]1 —", c)]
    assert len(start_cells) == 4
    assert all('"--model"' not in c for c in start_cells)
    # start_vllm tắt FlashInfer sampler và thêm venv/bin vào PATH để tìm ninja
    assert 'env.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")' in joined
    assert 'env["PATH"] = str(VLLM_BIN.parent)' in joined


def test_vllm_env_script_and_prompt_rules():
    assert ENV_SCRIPT.exists()
    assert ENV_SCRIPT.stat().st_mode & 0o111
    subprocess.run(["bash", "-n", str(ENV_SCRIPT)], check=True)
    text = ENV_SCRIPT.read_text(encoding="utf-8")
    assert "OCR_VLLM_VERSION" in text
    assert "OCR_VLLM_FORCE" in text
    assert 'rm -rf "$VENV_DIR"' in text
    assert '"vllm==$VLLM_VERSION"' in text
    # ninja cho FlashInfer JIT (cài kèm vllm, hoặc bổ sung cho venv cũ đã có)
    assert '"vllm==$VLLM_VERSION" ninja' in text
    assert 'pip install --python "$VENV_PY" ninja' in text

    from ocr.prompts import get_prompt

    prompt = get_prompt("full_page_html_v1")
    assert "Do NOT output images" in prompt.user_template
    assert "data: URIs" in prompt.user_template
