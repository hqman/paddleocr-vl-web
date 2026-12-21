# PaddleOCR-VL-1.8 Web 工作台

[English](README.md) | **简体中文**

一个轻量、纯本地运行、左右分栏结构的 **[PaddleOCR-VL-1.8](https://github.com/PaddlePaddle/PaddleOCR)** Web 可视化工作台，全硬件适配 **Apple Silicon（MLX Metal）**、**NVIDIA GPU（vLLM / SGLang / Docker）**、**Windows / Linux / AMD / 纯 CPU（`llama.cpp` / PaddlePaddle Native）**、**FastDeploy** 以及 **远程 OpenAI 兼容 VLM 服务**。

项目将 **PP-DocLayoutV4**（版面分析、双栏阅读顺序排序、自动插图裁剪）与可插拔的 **PaddleOCR-VL-1.8（0.9B）** 推理后端结合在一起，提供快速、离线可用、所见即所得的文档解析体验。

![PaddleOCR-VL-1.8 Web 工作台界面预览](docs/screenshot.jpg)

---

## 核心特性

- **全硬件可插拔推理后端**
  - 开箱即用支持 `PaddleOCRVL` v1.8 官方全部 6 种后端：`mlx-vlm-server`、`vllm-server`、`sglang-server`、`fastdeploy-server`、`llama-cpp-server`、`native`。
  - 支持 Mac / Linux / Windows 本地部署、NVIDIA GPU 一键 Docker Compose 部署，也支持轻薄本仅运行 Web UI 并连接局域网/云端 GPU 推理服务。
- **完整两阶段文档解析（`文档解析` 默认模式）**
  - 通过 **PP-DocLayoutV4** 自动检测标题、正文、行间/行内公式、表格、图表和插图区域并排好阅读顺序。
  - 自动裁剪插图/几何图区域，直接内嵌到右侧 Markdown 渲染结果中。
  - 通过 **PaddleOCR-VL-1.8（0.9B）** 完成文本、LaTeX 公式、表格和图表识别。
- **支持纯 VLM 单步模式**
  - 可在顶部一键切换 `纯 OCR`、`行定位`（多边形文字行坐标）、`公式`、`表格`、`图表`，所有服务端后端与 `native` 模式均完整支持。
- **左右分栏可视化工作台**
  - **左侧**：原图 / 多页 PDF 预览（`pypdfium2` 渲染）、缩放与适宽、拖放上传、全局剪贴板粘贴（`⌘V` / `Ctrl+V`），以及按区块类型着色的交互式版面多边形叠加层。
  - **右侧**：Markdown + KaTeX 数学公式 + 裁切插图实时渲染预览、Markdown 源码、版面区块列表（与左侧版面框双向点击高亮）、一键复制、下载 `.md` 以及一键打包 `.zip`（含 `.md` + `imgs/`）。
- **中英文界面切换 & 100% 本地离线可用**
  - 默认英文界面，右上角提供 `English` / `中文` 下拉框，实时切换不丢当前解析状态。
  - 前端依赖（`KaTeX`、`marked`、`DOMPurify`）已全部本地内置在 `vendor/`，无需外网 CDN。

---

## 支持硬件与后端对照表

| 硬件 / 平台 | 推荐后端 (`PADDLEOCR_VL_BACKEND`) | 推理引擎 | 快速启动 |
| --- | --- | --- | --- |
| **Apple Silicon (M1–M4)** | `mlx-vlm-server` (`mlx`) | `mlx-vlm` (Apple Metal GPU) | `MODEL_SOURCE=modelscope ./setup.sh && ./start.sh` |
| **NVIDIA GPU (Linux, Docker)** | `vllm-server` (`vllm`) | `vllm/vllm-openai` (CUDA) | `docker compose up -d --build` |
| **NVIDIA GPU (Linux, 本地)** | `vllm-server` / `sglang-server` | vLLM / SGLang (CUDA) | `BACKEND=vllm ./setup.sh && PADDLEOCR_VL_BACKEND=vllm ./start.sh` |
| **Windows / AMD / Intel / CPU** | `llama-cpp-server` (`llama-cpp`) | `llama.cpp` (Vulkan / CUDA / ROCm / CPU) | `python run.py --backend llama-cpp --vl-url http://127.0.0.1:8080/v1` |
| **单进程本地运行 (GPU / CPU)** | `native` | PaddlePaddle (`paddlepaddle` / `paddlepaddle-gpu`) | `BACKEND=native ./setup.sh && PADDLEOCR_VL_BACKEND=native ./start.sh` |
| **昇腾 / 昆仑芯 / 国产卡** | `fastdeploy-server` (`fastdeploy`) | 百度 FastDeploy | `PADDLEOCR_VL_BACKEND=fastdeploy PADDLEOCR_VL_URL=http://<host>:<port>/v1 ./start.sh` |
| **轻薄本 + 远程 GPU 服务器** | 任意 `*-server` | 远端 OpenAI 兼容接口 | `BACKEND=remote ./setup.sh && PADDLEOCR_VL_BACKEND=vllm PADDLEOCR_VL_URL=http://<gpu-host>:8000/v1 ./start.sh` |

---

## 运行架构

```text
浏览器 (http://127.0.0.1:8780)
  └── FastAPI Web 工作台 (.venv_doc · PaddleOCR 3.8.0 + PP-DocLayoutV4 + pypdfium2)
        ├── 第一阶段：PP-DocLayoutV4（版面检测、阅读顺序、自动切图）
        └── 第二阶段：可插拔 PaddleOCR-VL-1.8（0.9B）推理后端
              ├── mlx-vlm-server    ──► Apple Silicon Metal GPU (.venv_mlx)
              ├── vllm-server       ──► NVIDIA CUDA / AMD ROCm (Docker 或 .venv_vllm)
              ├── sglang-server     ──► NVIDIA CUDA
              ├── fastdeploy-server ──► NVIDIA / 昇腾 / 昆仑芯
              ├── llama-cpp-server  ──► Windows / Linux / macOS (GGUF, Vulkan/CUDA/CPU)
              └── native            ──► 单进程 PaddlePaddle 本地推理 (GPU 或 CPU)
```

将 VLM 服务放在独立的虚拟环境或容器中，彻底避免 `mlx-vlm` / `vllm`（PyTorch / `transformers 5.x`）与 `paddlepaddle` / `paddlex` 之间的依赖冲突。

---

## 快速开始

> Apple Silicon、NVIDIA GPU、Windows、`llama.cpp`、Docker 等完整安装教程与排查见 **[INSTALL_zh.md](INSTALL_zh.md)**（[English Install Guide](INSTALL.md)）。

### Apple Silicon (macOS arm64)

```bash
chmod +x setup.sh start.sh

# 中国大陆推荐（ModelScope + 百度 BOS 镜像，速度更快）：
MODEL_SOURCE=modelscope ./setup.sh
# 或使用 HuggingFace 官方源：
./setup.sh

./start.sh
```

### NVIDIA GPU（Docker Compose，Linux 最省心）

```bash
docker compose up -d --build
```

### Windows / 跨平台 Python 启动器

```bash
# 按 INSTALL_zh.md 安装 .venv_doc 后：
python run.py --backend native
# 或连接本地 llama-server / 远程 vLLM 服务：
python run.py --backend llama-cpp --vl-url http://127.0.0.1:8080/v1
```

在浏览器打开 **http://127.0.0.1:8780** 即可使用。

---

## 识别模式说明

| 模式 | 流水线 | 输出内容 |
| --- | --- | --- |
| **文档解析**（默认） | `PP-DocLayoutV4` + `PaddleOCR-VL-1.8` | 结构化 Markdown、LaTeX 公式、自动裁切插图（`imgs/`）、彩色版面框、支持打包 `.zip` |
| **纯 OCR** | `PaddleOCR-VL-1.8` | 整图直接文本与公式转写（`OCR:`） |
| **行定位** | `PaddleOCR-VL-1.8` | 文本行识别 + 四边形坐标框（`Spotting:`） |
| **公式** | `PaddleOCR-VL-1.8` | LaTeX 数学公式识别（`Formula Recognition:`） |
| **表格** | `PaddleOCR-VL-1.8` | HTML / Markdown 表格识别（`Table Recognition:`） |
| **图表** | `PaddleOCR-VL-1.8` | 图表结构化数据提取（`Chart Recognition:`） |

---

## 环境变量配置

可通过环境变量（或 `run.py` 命令行参数）自由配置：

| 变量名 | 默认值 | 说明 |
| --- | --- | --- |
| `PADDLEOCR_VL_BACKEND` | `auto` | `mlx-vlm-server` (`mlx`)、`vllm-server` (`vllm`)、`sglang-server` (`sglang`)、`fastdeploy-server` (`fastdeploy`)、`llama-cpp-server` (`llama-cpp`) 或 `native` |
| `PADDLEOCR_VL_URL` | `http://127.0.0.1:8111` | OpenAI 兼容 VLM 服务地址（兼容旧变量 `PADDLEOCR_MLX_URL`） |
| `PADDLEOCR_VL_API_KEY` | *(空)* | 远程 VLM 服务的 Bearer API Key（可选） |
| `PADDLEOCR_VL_MODEL_NAME` | *(自动探测)* | 显式指定发送给远程服务的模型名（不填则自动从 `/v1/models` 获取） |
| `PADDLEOCR_MODEL_PATH` | `./models/PaddleOCR-VL-1.8` | 本地模型目录或 HF 仓库 ID（如 `mlx-community/PaddleOCR-VL-1.8-8bit`） |
| `PADDLEOCR_DEVICE` | *(自动)* | `PP-DocLayoutV4` / `native` 模式使用的 PaddlePaddle 设备（如 `cpu`、`gpu:0`） |
| `PADDLEOCR_WEB_HOST` | `127.0.0.1` | Web 界面监听地址（局域网/Docker 可设为 `0.0.0.0`） |
| `PADDLEOCR_WEB_PORT` | `8780` | Web 界面端口 |
| `PADDLEOCR_ALLOWED_HOSTS` | `127.0.0.1,localhost`（`0.0.0.0` 时为 `*`） | `TrustedHostMiddleware` 允许的 Host 白名单（逗号分隔） |
| `PADDLEOCR_PDF_DPI` | `180` | PDF 页面渲染分辨率（DPI） |
| `PADDLEOCR_PRELOAD` | `1` | 启动时预加载流水线（设为 `0` 则首次请求时按需加载） |
| `PADDLEOCR_WEB_DATA` | `./data` | 上传会话、渲染页图和解析缓存目录 |
| `PADDLE_PDX_MODEL_SOURCE` | `BOS` | PaddleX 版面模型下载源（`BOS`、`huggingface`、`modelscope`） |

---

## 接口列表

| 路径 | 方法 | 说明 |
| --- | --- | --- |
| `/api/health` | `GET` | 查询服务、当前 VLM 后端与版面流水线就绪状态 |
| `/api/sessions` | `POST` | 上传图片或 PDF（`multipart/form-data`，字段名 `file`） |
| `/api/sessions/{id}/pages/{page}.png` | `GET` | 获取指定页的渲染 PNG 图片 |
| `/api/sessions/{id}/ocr` | `POST` | 执行解析/识别（`{"page": 1, "task": "parse", "force": false}`） |
| `/api/sessions/{id}/assets/{page_tag}/{path}` | `GET` | 获取文档解析自动裁切的插图资源 |
| `/api/sessions/{id}/export-zip?task=parse` | `GET` | 打包下载 Markdown 与 `imgs/` 裁切图压缩包 |

---

## 目录结构

```text
paddleocr-vl-web/
├── app.py                  # FastAPI 后端（PaddleOCR-VL-1.8 多后端适配器 + PDF 渲染）
├── run.py                  # 跨平台 Python 启动器（支持 Windows / Linux / macOS）
├── setup.sh                # 一键环境与模型安装脚本（支持 auto/mlx/vllm/native/remote）
├── start.sh                # 统一启动脚本（Apple Silicon MLX / vLLM / native / 外部服务）
├── Dockerfile              # Web 界面 + PP-DocLayoutV4 容器镜像
├── docker-compose.yml      # 内置 NVIDIA vLLM、CPU native 与远程 VLM 三套编排配置
├── requirements-mlx.txt    # Apple Silicon .venv_mlx 依赖清单
├── requirements-doc.txt    # .venv_doc 依赖清单（PaddleOCR 3.8.0 + Web UI）
├── static/
│   ├── index.html          # 左右分栏页面（默认英文 + 右上角中英文切换）
│   ├── app.css             # 界面样式与版面框配色
│   └── app.js              # 交互预览、多语言与 KaTeX/Markdown 渲染
├── vendor/                 # 本地离线版 KaTeX / marked / DOMPurify 及开源协议
├── samples/                # 可选示例文件（删除后界面会自动隐藏示例按钮）
├── README.md / README_zh.md
├── INSTALL.md / INSTALL_zh.md
└── LICENSE                 # MITNC-1.0 (LicenseRef-MITNC-1.0)
```

---

## 致谢

- [PaddlePaddle/PaddleOCR](https://github.com/PaddlePaddle/PaddleOCR)（`PaddleOCR-VL-1.8` 与 `PP-DocLayoutV4`）
- [Blaizzy/mlx-vlm](https://github.com/Blaizzy/mlx-vlm) 与 [Apple MLX](https://github.com/ml-explore/mlx)
- [vLLM](https://github.com/vllm-project/vllm)、[SGLang](https://github.com/sgl-project/sglang) 与 [llama.cpp](https://github.com/ggml-org/llama.cpp)
- [KaTeX](https://katex.org/)、[marked](https://marked.js.org/) 与 [DOMPurify](https://github.com/cure53/DOMPurify)

## 许可协议

[![License: MITNC-1.0](https://img.shields.io/badge/License-MITNC--1.0-red.svg)](LICENSE)

[MIT + NO CLAUDE License (MITNC-1.0)](LICENSE)（`LicenseRef-MITNC-1.0`）
