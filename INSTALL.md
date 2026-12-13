# Installation Guide (Multi-Hardware)

**English** | [简体中文](INSTALL_zh.md)

This guide covers installing and running **PaddleOCR-VL-1.8 Web Workbench** on:
1. [Apple Silicon macOS (MLX Metal GPU)](#1-apple-silicon-macos-mlx)
2. [NVIDIA GPU on Linux (Docker Compose or Local vLLM / SGLang)](#2-nvidia-gpu-linux)
3. [Windows / AMD / Intel / CPU (`llama.cpp` or Native PaddlePaddle)](#3-windows--amd--intel--cpu)
4. [Remote / Shared VLM Server (FastDeploy / vLLM / SGLang / MLX)](#4-connect-to-a-remote-vlm-server)

---

## 1. Apple Silicon macOS (MLX)

### Prerequisites
- **Hardware**: Apple Silicon Mac (`arm64`), 16 GB+ unified memory recommended (8 GB works with 8-bit/4-bit MLX quantization).
- **OS**: macOS 13.5+ (macOS 14+ recommended).
- **Tools**: Xcode Command Line Tools (`xcode-select --install`) and [`uv`](https://docs.astral.sh/uv/):
  ```bash
  curl -LsSf https://astral.sh/uv/install.sh | sh
  ```

### One-Click Setup & Launch
```bash
chmod +x setup.sh start.sh

# HuggingFace (default):
./setup.sh
# Or Mainland China mirror (ModelScope + Baidu BOS):
MODEL_SOURCE=modelscope ./setup.sh

./start.sh
```
Open **http://127.0.0.1:8780**.

> **8 GB Mac tip**: Use a quantized MLX checkpoint such as `PADDLEOCR_MODEL_PATH=mlx-community/PaddleOCR-VL-1.8-8bit ./start.sh`.

---

## 2. NVIDIA GPU (Linux)

### Option A: Docker Compose (Recommended)
Requires Docker + [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/install-guide.html).

```bash
# Default (HuggingFace):
docker compose up -d --build

# Or with a HuggingFace mirror / Baidu BOS layout source in China:
HF_ENDPOINT=https://hf-mirror.com PADDLE_PDX_MODEL_SOURCE=BOS docker compose up -d --build
```
This starts:
- `vllm` (`vllm/vllm-openai:latest`) serving `PaddlePaddle/PaddleOCR-VL-1.8` on CUDA.
- `web` running the FastAPI Workbench on **http://127.0.0.1:8780**.

### Option B: Local Isolated Environments (`uv` + vLLM)
```bash
chmod +x setup.sh start.sh
BACKEND=vllm ./setup.sh
PADDLEOCR_VL_BACKEND=vllm ./start.sh
```
To also accelerate Stage 1 (`PP-DocLayoutV4`) on CUDA, pass your CUDA wheel index during setup (e.g. CUDA 12.6):
```bash
BACKEND=vllm PADDLE_GPU_INDEX_URL=https://www.paddlepaddle.org.cn/packages/stable/cu126/ ./setup.sh
PADDLEOCR_VL_BACKEND=vllm PADDLEOCR_DEVICE=gpu:0 ./start.sh
```

### Option C: SGLang / FastDeploy
Start your SGLang or FastDeploy server separately (OpenAI-compatible `/v1` endpoint), then launch only the Web UI:
```bash
BACKEND=remote ./setup.sh
PADDLEOCR_VL_BACKEND=sglang-server PADDLEOCR_VL_URL=http://127.0.0.1:30000/v1 ./start.sh
# Or FastDeploy (NVIDIA / Ascend / Kunlunxin):
PADDLEOCR_VL_BACKEND=fastdeploy-server PADDLEOCR_VL_URL=http://127.0.0.1:8180/v1 ./start.sh
```

---

## 3. Windows / AMD / Intel / CPU

### Step 1: Install `.venv_doc` (works on Windows PowerShell, Linux, and macOS)
```bash
uv venv .venv_doc --python 3.12
uv pip install --python .venv_doc/bin/python -r requirements-doc.txt
# On Windows PowerShell use: .venv_doc\Scripts\python.exe
```
*(Optional on NVIDIA Windows/Linux)*: Install `paddlepaddle-gpu` from the [official PaddlePaddle install matrix](https://www.paddlepaddle.org.cn/install/quick) for single-process GPU acceleration.

### Option A: `llama.cpp` (Recommended for Windows / AMD Vulkan / Intel / Low-VRAM)
1. Start `llama-server` (from [llama.cpp releases](https://github.com/ggml-org/llama.cpp/releases)) with a `PaddleOCR-VL-1.8` GGUF + mmproj model on port `8080`:
   ```bash
   llama-server -m PaddleOCR-VL-1.8-Q8_0.gguf --mmproj mmproj-PaddleOCR-VL-1.8-F16.gguf --port 8080
   ```
2. Launch the Web Workbench via the cross-platform launcher:
   ```bash
   python run.py --backend llama-cpp --vl-url http://127.0.0.1:8080/v1
   ```

### Option B: Native Single-Process PaddlePaddle (CPU or GPU, no separate VLM server)
```bash
# Linux / macOS:
BACKEND=native ./setup.sh
PADDLEOCR_VL_BACKEND=native PADDLEOCR_DEVICE=cpu ./start.sh

# Windows / cross-platform:
python run.py --backend native --device cpu
# Or with paddlepaddle-gpu installed:
python run.py --backend native --device gpu:0
```

### Option C: CPU-Only Docker Container
```bash
docker compose --profile native up -d --build web-native
```

---

## 4. Connect to a Remote VLM Server

Run the lightweight Web UI on any laptop while offloading VLM inference to a remote GPU machine:

```bash
# Local install (only installs PaddleOCR + FastAPI, skips VLM weights):
BACKEND=remote ./setup.sh
PADDLEOCR_VL_BACKEND=vllm-server \
PADDLEOCR_VL_URL=http://your-gpu-server:8000/v1 \
PADDLEOCR_VL_API_KEY=optional-token \
  ./start.sh

# Or via Docker:
PADDLEOCR_VL_BACKEND=vllm-server \
PADDLEOCR_VL_URL=http://your-gpu-server:8000/v1 \
  docker compose --profile remote up -d --build web-remote
```

---

## Verifying the Installation

```bash
NO_PROXY=127.0.0.1,localhost curl -sf http://127.0.0.1:8780/api/health
```

Expected response:
```json
{
  "status": "ok",
  "backend": "mlx-vlm-server",
  "backend_label": "MLX Metal",
  "model_label": "PaddleOCR-VL-1.8",
  "pipeline_version": "v1.8",
  "layout_model": "PP-DocLayoutV4",
  "model_loaded": true,
  "pipeline_loaded": true,
  "vlm_ready": true
}
```

---

## Troubleshooting

- **Local proxy causes `502` or connection errors**: `start.sh` and `run.py` automatically inject `NO_PROXY=127.0.0.1,localhost`. When testing with `curl`, prefix with `NO_PROXY=127.0.0.1,localhost`.
- **Accessing from another device on LAN**: Set `PADDLEOCR_WEB_HOST=0.0.0.0` (which automatically allows LAN Host headers, or set `PADDLEOCR_ALLOWED_HOSTS=192.168.1.10,localhost`).
- **Port `8780` or `8111` already in use**: Override via `PADDLEOCR_WEB_PORT=8781 PADDLEOCR_VL_PORT=8112 ./start.sh`.
- **Slow `PP-DocLayoutV4` download**: Set `PADDLE_PDX_MODEL_SOURCE=BOS` (or `huggingface` / `modelscope`).
- **Clear cached uploads & results**: Delete `./data/` safely at any time.
