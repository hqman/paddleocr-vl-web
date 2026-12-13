# 安装指南（全硬件跨平台版）

[English](INSTALL.md) | **简体中文**

本文档介绍如何在不同硬件平台上安装并运行 **PaddleOCR-VL-1.8 Web 工作台**：
1. [Apple Silicon macOS（MLX Metal GPU）](#1-apple-silicon-macosmlx)
2. [NVIDIA GPU（Linux Docker Compose 或本地 vLLM / SGLang）](#2-nvidia-gpulinux)
3. [Windows / AMD / Intel / 纯 CPU（`llama.cpp` 或 PaddlePaddle Native）](#3-windows--amd--intel--纯-cpu)
4. [连接远程 / 共享 VLM 推理服务器（FastDeploy / vLLM / SGLang / MLX）](#4-连接远程-vlm-推理服务器)

---

## 1. Apple Silicon macOS（MLX）

### 环境要求
- **硬件**：Apple Silicon Mac（`arm64`），推荐 16 GB 及以上统一内存（8 GB 内存可选用 8-bit MLX 量化权重）。
- **系统**：macOS 13.5+（推荐 macOS 14+）。
- **工具**：Xcode Command Line Tools（`xcode-select --install`）与 [`uv`](https://docs.astral.sh/uv/)：
  ```bash
  curl -LsSf https://astral.sh/uv/install.sh | sh
  ```

### 一键安装与启动
```bash
chmod +x setup.sh start.sh

# 中国大陆推荐（ModelScope + 百度 BOS 镜像）：
MODEL_SOURCE=modelscope ./setup.sh
# 或 HuggingFace 官方源：
./setup.sh

./start.sh
```
浏览器访问 **http://127.0.0.1:8780**。

> **8 GB 内存提示**：可使用量化权重启动：`PADDLEOCR_MODEL_PATH=mlx-community/PaddleOCR-VL-1.8-8bit ./start.sh`。

---

## 2. NVIDIA GPU（Linux）

### 方式 A：Docker Compose 一键部署（推荐）
需提前安装 Docker 与 [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/install-guide.html)。

```bash
# 默认（HuggingFace）：
docker compose up -d --build

# 中国大陆加速（HF 镜像 + 百度 BOS 版面模型源）：
HF_ENDPOINT=https://hf-mirror.com PADDLE_PDX_MODEL_SOURCE=BOS docker compose up -d --build
```
该命令会自动拉起两个容器：
- `vllm`（`vllm/vllm-openai:latest`）：使用 CUDA 加载 `PaddlePaddle/PaddleOCR-VL-1.8`。
- `web`：运行 FastAPI Web 工作台，暴露 **http://127.0.0.1:8780**。

### 方式 B：本地隔离虚拟环境（`uv` + vLLM）
```bash
chmod +x setup.sh start.sh
BACKEND=vllm MODEL_SOURCE=modelscope ./setup.sh
PADDLEOCR_VL_BACKEND=vllm ./start.sh
```
如需同时使用 CUDA 加速第一阶段 `PP-DocLayoutV4`，可在安装时指定对应 CUDA 版本的 `paddlepaddle-gpu` 源（以 CUDA 12.6 为例）：
```bash
BACKEND=vllm PADDLE_GPU_INDEX_URL=https://www.paddlepaddle.org.cn/packages/stable/cu126/ ./setup.sh
PADDLEOCR_VL_BACKEND=vllm PADDLEOCR_DEVICE=gpu:0 ./start.sh
```

### 方式 C：对接 SGLang / FastDeploy（含国产卡）
先用官方方式启动 SGLang 或 FastDeploy（提供 OpenAI 兼容 `/v1` 接口），再只安装并启动 Web 工作台：
```bash
BACKEND=remote MODEL_SOURCE=modelscope ./setup.sh
PADDLEOCR_VL_BACKEND=sglang-server PADDLEOCR_VL_URL=http://127.0.0.1:30000/v1 ./start.sh
# 或 FastDeploy（NVIDIA / 昇腾 / 昆仑芯等）：
PADDLEOCR_VL_BACKEND=fastdeploy-server PADDLEOCR_VL_URL=http://127.0.0.1:8180/v1 ./start.sh
```

---

## 3. Windows / AMD / Intel / 纯 CPU

### 第一步：安装 `.venv_doc`（Windows PowerShell / Linux / macOS 通用）
```bash
uv venv .venv_doc --python 3.12
# Linux / macOS:
uv pip install --python .venv_doc/bin/python -r requirements-doc.txt
# Windows PowerShell:
uv pip install --python .venv_doc\Scripts\python.exe -r requirements-doc.txt
```
*（可选）* 如果本机有 NVIDIA GPU 且想用单进程 `native` 模式，请按 [PaddlePaddle 官网指引](https://www.paddlepaddle.org.cn/install/quick) 安装对应 CUDA 版本的 `paddlepaddle-gpu`。

### 方式 A：`llama.cpp`（推荐用于 Windows / AMD Vulkan / Intel / 低显存设备）
1. 从 [llama.cpp Releases](https://github.com/ggml-org/llama.cpp/releases) 下载对应硬件版本，加载 `PaddleOCR-VL-1.8` 的 GGUF 权重与视觉 `mmproj`：
   ```bash
   llama-server -m PaddleOCR-VL-1.8-Q8_0.gguf --mmproj mmproj-PaddleOCR-VL-1.8-F16.gguf --port 8080
   ```
2. 使用跨平台启动器连接：
   ```bash
   python run.py --backend llama-cpp --vl-url http://127.0.0.1:8080/v1
   ```

### 方式 B：单进程 PaddlePaddle Native 模式（纯 CPU 或 GPU，无需额外 VLM 服务）
```bash
# Linux / macOS:
BACKEND=native MODEL_SOURCE=modelscope ./setup.sh
PADDLEOCR_VL_BACKEND=native PADDLEOCR_DEVICE=cpu ./start.sh

# Windows / 跨平台:
python run.py --backend native --device cpu
# 如已安装 paddlepaddle-gpu:
python run.py --backend native --device gpu:0
```

### 方式 C：纯 CPU 单容器 Docker
```bash
docker compose --profile native up -d --build web-native
```

---

## 4. 连接远程 VLM 推理服务器

轻薄本无需安装大模型或本地推理引擎，仅运行 Web UI 与版面检测，将 VLM 请求发往局域网或云端 GPU 节点：

```bash
# 本地轻量安装（跳过下载 VLM 模型权重）：
BACKEND=remote MODEL_SOURCE=modelscope ./setup.sh
PADDLEOCR_VL_BACKEND=vllm-server \
PADDLEOCR_VL_URL=http://your-gpu-server:8000/v1 \
PADDLEOCR_VL_API_KEY=可选密钥 \
  ./start.sh

# 或使用 Docker remote 模式：
PADDLEOCR_VL_BACKEND=vllm-server \
PADDLEOCR_VL_URL=http://your-gpu-server:8000/v1 \
  docker compose --profile remote up -d --build web-remote
```

---

## 验收检查

```bash
NO_PROXY=127.0.0.1,localhost curl -sf http://127.0.0.1:8780/api/health
```

正常返回示例：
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

## 常见问题排查

- **本机代理导致 `502` 或连接失败**：`start.sh` 和 `run.py` 已默认注入 `NO_PROXY=127.0.0.1,localhost`；手动 `curl` 时也请加上该前缀。
- **局域网其他设备访问**：设置 `PADDLEOCR_WEB_HOST=0.0.0.0`（会自动放通 Host 校验；如需限制白名单，可显式设置 `PADDLEOCR_ALLOWED_HOSTS=192.168.1.10,localhost`）。
- **端口 `8780` 或 `8111` 被占用**：通过 `PADDLEOCR_WEB_PORT=8781 PADDLEOCR_VL_PORT=8112 ./start.sh` 覆盖。
- **`PP-DocLayoutV4` 下载缓慢**：设置 `PADDLE_PDX_MODEL_SOURCE=BOS`（国内百度源）或 `modelscope` / `huggingface`。
- **清理上传与解析缓存**：直接删除 `./data/` 目录即可。
