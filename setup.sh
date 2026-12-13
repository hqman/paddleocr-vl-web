#!/usr/bin/env bash
# Cross-platform idempotent setup for PaddleOCR-VL-1.8 Web Workbench.
#
# Usage:
#   ./setup.sh                                 # Auto-detect backend (mlx on Apple Silicon, native elsewhere)
#   MODEL_SOURCE=modelscope ./setup.sh         # Faster download mirror in Mainland China
#   BACKEND=vllm ./setup.sh                    # NVIDIA GPU: isolated .venv_vllm + .venv_doc
#   BACKEND=native ./setup.sh                  # Single-process PaddlePaddle (CPU or GPU)
#   BACKEND=remote ./setup.sh                  # Web UI + PP-DocLayoutV4 only (connect to external VLM server)
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

if ! command -v uv >/dev/null 2>&1; then
  echo "Error: 'uv' is required for fast isolated Python 3.12 setup." >&2
  echo "Install it via: curl -LsSf https://astral.sh/uv/install.sh | sh" >&2
  exit 1
fi

OS_NAME="$(uname -s)"
ARCH_NAME="$(uname -m)"
BACKEND="${BACKEND:-auto}"
MODEL_SOURCE="${MODEL_SOURCE:-huggingface}"
SKIP_MODEL_DOWNLOAD="${SKIP_MODEL_DOWNLOAD:-0}"
MODEL_DIR="${PADDLEOCR_MODEL_PATH:-$SCRIPT_DIR/models/PaddleOCR-VL-1.8}"

if [[ "$BACKEND" == "auto" ]]; then
  if [[ "$OS_NAME" == "Darwin" && "$ARCH_NAME" == "arm64" ]]; then
    BACKEND="mlx"
  else
    BACKEND="native"
  fi
fi

DOC_VENV="$SCRIPT_DIR/.venv_doc"
MLX_VENV="$SCRIPT_DIR/.venv_mlx"
VLLM_VENV="$SCRIPT_DIR/.venv_vllm"

echo "==> Detected platform: ${OS_NAME} ${ARCH_NAME} (backend=${BACKEND}, source=${MODEL_SOURCE})"

case "$BACKEND" in
  mlx)
    if [[ "$OS_NAME" != "Darwin" || "$ARCH_NAME" != "arm64" ]]; then
      echo "Error: BACKEND=mlx requires Apple Silicon macOS (Darwin arm64)." >&2
      exit 1
    fi
    echo "==> [1/4] Setting up MLX VLM environment ($MLX_VENV)..."
    if [[ ! -x "$MLX_VENV/bin/python" ]]; then
      uv venv "$MLX_VENV" --python 3.12
    fi
    uv pip install --python "$MLX_VENV/bin/python" -r "$SCRIPT_DIR/requirements-mlx.txt"
    ;;
  vllm)
    echo "==> [1/4] Setting up vLLM VLM environment ($VLLM_VENV)..."
    if [[ ! -x "$VLLM_VENV/bin/python" ]]; then
      uv venv "$VLLM_VENV" --python 3.12
    fi
    uv pip install --python "$VLLM_VENV/bin/python" "vllm>=0.8.0" "huggingface_hub"
    ;;
  native|remote|llama-cpp|sglang|fastdeploy)
    echo "==> [1/4] Skipping dedicated local VLM venv for backend=${BACKEND}."
    ;;
  *)
    echo "Error: Unsupported BACKEND='${BACKEND}'. Use: auto, mlx, vllm, native, remote." >&2
    exit 1
    ;;
esac

echo "==> [2/4] Setting up PaddleOCR 3.8.0 + Web UI environment ($DOC_VENV)..."
if [[ ! -x "$DOC_VENV/bin/python" ]]; then
  uv venv "$DOC_VENV" --python 3.12
fi
uv pip install --python "$DOC_VENV/bin/python" -r "$SCRIPT_DIR/requirements-doc.txt"

if [[ -n "${PADDLE_GPU_INDEX_URL:-}" ]]; then
  echo "    Installing paddlepaddle-gpu from ${PADDLE_GPU_INDEX_URL}..."
  uv pip install --python "$DOC_VENV/bin/python" --upgrade paddlepaddle-gpu --index-url "$PADDLE_GPU_INDEX_URL"
fi

if [[ "$BACKEND" == "remote" || "$SKIP_MODEL_DOWNLOAD" == "1" ]]; then
  echo "==> [3/4] Skipping local PaddleOCR-VL-1.8 weights download (backend=${BACKEND})."
else
  echo "==> [3/4] Downloading PaddleOCR-VL-1.8 weights to $MODEL_DIR (source=$MODEL_SOURCE)..."
  if [[ -f "$MODEL_DIR/model.safetensors" && -f "$MODEL_DIR/config.json" ]]; then
    echo "    Model already exists at $MODEL_DIR, skipping."
  else
    mkdir -p "$(dirname "$MODEL_DIR")"
    if [[ "$MODEL_SOURCE" == "modelscope" ]]; then
      "$DOC_VENV/bin/python" -c "
from modelscope import snapshot_download
snapshot_download('PaddlePaddle/PaddleOCR-VL-1.8', local_dir='$MODEL_DIR')
"
    else
      DL_PY="$DOC_VENV/bin/python"
      if [[ "$BACKEND" == "mlx" && -x "$MLX_VENV/bin/python" ]]; then
        DL_PY="$MLX_VENV/bin/python"
      elif [[ "$BACKEND" == "vllm" && -x "$VLLM_VENV/bin/python" ]]; then
        DL_PY="$VLLM_VENV/bin/python"
      fi
      "$DL_PY" -c "
from huggingface_hub import snapshot_download
snapshot_download('PaddlePaddle/PaddleOCR-VL-1.8', local_dir='$MODEL_DIR')
"
    fi
  fi
fi

echo "==> [4/4] Pre-downloading PP-DocLayoutV4 layout detection model..."
PDX_SOURCE="huggingface"
if [[ "$MODEL_SOURCE" == "modelscope" ]]; then
  PDX_SOURCE="BOS"
fi
PADDLE_PDX_MODEL_SOURCE="$PDX_SOURCE" PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK=True \
  "$DOC_VENV/bin/python" -c "
from paddlex.inference.utils.official_models import official_models
path = official_models['PP-DocLayoutV4']
print('PP-DocLayoutV4 ready at:', path)
"

echo ""
echo "Setup complete! Start the Web Workbench with:"
case "$BACKEND" in
  mlx)
    echo "  ./start.sh"
    ;;
  vllm)
    echo "  PADDLEOCR_VL_BACKEND=vllm ./start.sh"
    ;;
  native)
    echo "  PADDLEOCR_VL_BACKEND=native ./start.sh"
    ;;
  remote)
    echo "  PADDLEOCR_VL_BACKEND=vllm-server PADDLEOCR_VL_URL=http://<vlm-host>:8000/v1 ./start.sh"
    ;;
  *)
    echo "  PADDLEOCR_VL_BACKEND=${BACKEND} PADDLEOCR_VL_URL=http://127.0.0.1:8111/v1 ./start.sh"
    ;;
esac
echo "Then open http://127.0.0.1:8780"
