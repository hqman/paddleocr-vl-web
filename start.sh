#!/usr/bin/env bash
# Launch PaddleOCR-VL-1.8 Web Workbench across Apple Silicon, NVIDIA GPU, CPU, or remote VLM servers.
#
# Examples:
#   ./start.sh                                                            # Auto-detect (MLX on Apple Silicon, vLLM if installed, else native)
#   PADDLEOCR_VL_BACKEND=vllm ./start.sh                                  # Local vLLM server + Web UI
#   PADDLEOCR_VL_BACKEND=native PADDLEOCR_DEVICE=gpu:0 ./start.sh         # Single-process PaddlePaddle GPU/CPU
#   PADDLEOCR_VL_BACKEND=llama-cpp PADDLEOCR_VL_URL=http://127.0.0.1:8080/v1 ./start.sh
#   PADDLEOCR_VL_BACKEND=vllm PADDLEOCR_VL_URL=http://gpu-box:8000/v1 ./start.sh
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

DOC_PY="${PADDLEOCR_DOC_PYTHON:-$SCRIPT_DIR/.venv_doc/bin/python}"
MLX_PY="${PADDLEOCR_MLX_PYTHON:-$SCRIPT_DIR/.venv_mlx/bin/python}"
VLLM_PY="${PADDLEOCR_VLLM_PYTHON:-$SCRIPT_DIR/.venv_vllm/bin/python}"

if [[ ! -x "$DOC_PY" ]]; then
  echo "Error: PaddleOCR Python environment not found ($DOC_PY). Run ./setup.sh first." >&2
  exit 1
fi

OS_NAME="$(uname -s)"
ARCH_NAME="$(uname -m)"

RAW_BACKEND="${PADDLEOCR_VL_BACKEND:-auto}"
case "$RAW_BACKEND" in
  auto|"")
    if [[ -n "${PADDLEOCR_VL_URL:-}" ]]; then
      if [[ "$OS_NAME" == "Darwin" && "$ARCH_NAME" == "arm64" ]]; then
        BACKEND="mlx-vlm-server"
      else
        BACKEND="vllm-server"
      fi
    elif [[ "$OS_NAME" == "Darwin" && "$ARCH_NAME" == "arm64" && -x "$MLX_PY" ]]; then
      BACKEND="mlx-vlm-server"
    elif [[ -x "$VLLM_PY" ]]; then
      BACKEND="vllm-server"
    else
      BACKEND="native"
    fi
    ;;
  mlx|mlx-vlm|mlx-vlm-server) BACKEND="mlx-vlm-server" ;;
  vllm|vllm-server) BACKEND="vllm-server" ;;
  sglang|sglang-server) BACKEND="sglang-server" ;;
  fastdeploy|fastdeploy-server) BACKEND="fastdeploy-server" ;;
  llama-cpp|llama.cpp|llamacpp|llama-cpp-server) BACKEND="llama-cpp-server" ;;
  native) BACKEND="native" ;;
  *)
    echo "Error: Unsupported PADDLEOCR_VL_BACKEND='$RAW_BACKEND'." >&2
    exit 1
    ;;
esac

if [[ -n "${PADDLEOCR_MODEL_PATH:-}" ]]; then
  MODEL_DIR="$PADDLEOCR_MODEL_PATH"
elif [[ -d "$SCRIPT_DIR/models/PaddleOCR-VL-1.8" ]]; then
  MODEL_DIR="$SCRIPT_DIR/models/PaddleOCR-VL-1.8"
else
  MODEL_DIR="PaddlePaddle/PaddleOCR-VL-1.8"
fi

VLM_HOST="${PADDLEOCR_VL_HOST:-${PADDLEOCR_MLX_HOST:-127.0.0.1}}"
VLM_PORT="${PADDLEOCR_VL_PORT:-${PADDLEOCR_MLX_PORT:-8111}}"
WEB_HOST="${PADDLEOCR_WEB_HOST:-127.0.0.1}"
WEB_PORT="${PADDLEOCR_WEB_PORT:-8780}"

export PYTHONDONTWRITEBYTECODE=1
export NO_PROXY="127.0.0.1,localhost${NO_PROXY:+,$NO_PROXY}"
export PADDLE_PDX_MODEL_SOURCE="${PADDLE_PDX_MODEL_SOURCE:-BOS}"
export PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK=True
export PADDLEOCR_VL_BACKEND="$BACKEND"
export PADDLEOCR_MODEL_LABEL="${PADDLEOCR_MODEL_LABEL:-PaddleOCR-VL-1.8}"
export PADDLEOCR_WEB_HOST="$WEB_HOST"
export PADDLEOCR_WEB_PORT="$WEB_PORT"

EXTERNAL_VL_URL="${PADDLEOCR_VL_URL:-}"
VLM_PID=""
cleanup() {
  if [[ -n "$VLM_PID" ]] && kill -0 "$VLM_PID" 2>/dev/null; then
    echo ""
    echo "==> Stopping local VLM server (PID $VLM_PID)..."
    kill "$VLM_PID" 2>/dev/null || true
    wait "$VLM_PID" 2>/dev/null || true
  fi
}
trap cleanup EXIT INT TERM

if [[ "$BACKEND" == "mlx-vlm-server" && -z "$EXTERNAL_VL_URL" ]]; then
  export PADDLEOCR_VL_URL="http://${VLM_HOST}:${VLM_PORT}"
  export PADDLEOCR_MLX_URL="$PADDLEOCR_VL_URL"
  export PADDLEOCR_MODEL_PATH="$MODEL_DIR"

  if curl -sf "http://${VLM_HOST}:${VLM_PORT}/health" >/dev/null 2>&1; then
    echo "==> Reusing running mlx_vlm.server: $PADDLEOCR_VL_URL"
  else
    if [[ ! -x "$MLX_PY" ]]; then
      echo "Error: MLX Python environment not found ($MLX_PY). Run BACKEND=mlx ./setup.sh first." >&2
      exit 1
    fi
    echo "==> Starting mlx_vlm.server ($PADDLEOCR_MODEL_LABEL on Apple Metal): $PADDLEOCR_VL_URL"
    "$MLX_PY" -m mlx_vlm.server \
      --host "$VLM_HOST" \
      --port "$VLM_PORT" \
      --trust-remote-code \
      --model "$MODEL_DIR" &
    VLM_PID=$!

    echo "==> Waiting for mlx_vlm.server to load model..."
    ready=false
    for _ in $(seq 1 90); do
      if curl -sf "http://${VLM_HOST}:${VLM_PORT}/health" | grep -q '"text_generation"'; then
        ready=true
        break
      fi
      if ! kill -0 "$VLM_PID" 2>/dev/null; then
        echo "Error: mlx_vlm.server exited unexpectedly." >&2
        exit 1
      fi
      sleep 1
    done
    if [[ "$ready" != "true" ]]; then
      echo "Error: Timed out waiting for mlx_vlm.server." >&2
      exit 1
    fi
  fi
elif [[ "$BACKEND" == "vllm-server" && -z "$EXTERNAL_VL_URL" ]]; then
  export PADDLEOCR_VL_URL="http://${VLM_HOST}:${VLM_PORT}/v1"
  export PADDLEOCR_MODEL_PATH="$MODEL_DIR"

  if curl -sf "http://${VLM_HOST}:${VLM_PORT}/health" >/dev/null 2>&1; then
    echo "==> Reusing running vLLM server: $PADDLEOCR_VL_URL"
  else
    if [[ ! -x "$VLLM_PY" ]]; then
      echo "Error: vLLM environment not found ($VLLM_PY). Run BACKEND=vllm ./setup.sh or set PADDLEOCR_VL_URL." >&2
      exit 1
    fi
    echo "==> Starting vLLM server ($PADDLEOCR_MODEL_LABEL): $PADDLEOCR_VL_URL"
    "$VLLM_PY" -m vllm.entrypoints.openai.api_server \
      --host "$VLM_HOST" \
      --port "$VLM_PORT" \
      --model "$MODEL_DIR" \
      --served-model-name "$PADDLEOCR_MODEL_LABEL" \
      --trust-remote-code \
      ${VLLM_EXTRA_ARGS:-} &
    VLM_PID=$!

    echo "==> Waiting for vLLM server to become ready..."
    ready=false
    for _ in $(seq 1 180); do
      if curl -sf "http://${VLM_HOST}:${VLM_PORT}/health" >/dev/null 2>&1; then
        ready=true
        break
      fi
      if ! kill -0 "$VLM_PID" 2>/dev/null; then
        echo "Error: vLLM server exited unexpectedly." >&2
        exit 1
      fi
      sleep 1
    done
    if [[ "$ready" != "true" ]]; then
      echo "Error: Timed out waiting for vLLM server." >&2
      exit 1
    fi
  fi
elif [[ "$BACKEND" == "native" ]]; then
  if [[ -d "$MODEL_DIR" ]]; then
    export PADDLEOCR_MODEL_PATH="$MODEL_DIR"
  fi
  echo "==> Using native PaddlePaddle backend (device=${PADDLEOCR_DEVICE:-auto})"
else
  export PADDLEOCR_VL_URL="${EXTERNAL_VL_URL:-http://${VLM_HOST}:${VLM_PORT}/v1}"
  echo "==> Connecting to external VLM backend (${BACKEND}): ${PADDLEOCR_VL_URL}"
fi

cd "$SCRIPT_DIR"
echo "==> Starting PaddleOCR-VL-1.8 Web Workbench: http://${WEB_HOST}:${WEB_PORT}"
echo "    Backend: ${BACKEND}"
echo "    Press Ctrl+C to stop"
exec "$DOC_PY" -m uvicorn app:app --host "$WEB_HOST" --port "$WEB_PORT"
