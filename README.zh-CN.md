<p align="center">
  <a href="README.md">English</a> · <strong>简体中文</strong> · <a href="https://tyrchen.github.io/unlimited-svg-rs/?lang=zh">项目主页</a> · <a href="https://github.com/tyrchen/unlimited-svg-rs/releases">版本发布</a> · <a href="https://crates.io/crates/unlimited-svg">Crates.io</a>
</p>

# unlimited-svg-rs

[![Release](https://img.shields.io/github/v/release/tyrchen/unlimited-svg-rs?color=D97757&label=release)](https://github.com/tyrchen/unlimited-svg-rs/releases)
[![Crates.io](https://img.shields.io/crates/v/unlimited-svg?color=D97757)](https://crates.io/crates/unlimited-svg)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE.md)
[![Apple Silicon](https://img.shields.io/badge/Apple%20Silicon-Metal%204%20NAX-141413)](https://tyrchen.github.io/unlimited-svg-rs/?lang=zh)
[![Rust 2024](https://img.shields.io/badge/Rust-2024%20Edition-orange.svg)](rust-toolchain.toml)

**纯 Rust、零 MLX、零 Python 的原生 Apple Metal 4 图像转矢量 SVG 推理引擎、统一 CLI、HTTP/SSE 服务与内嵌 Web Studio，专为 [`baidu/Unlimited-SVG`](https://huggingface.co/baidu/Unlimited-SVG) 深度打造。**

`unlimited-svg-rs` 将 **5 套自定义 Apple Metal 4.0 计算着色器** AOT 编译为 **193 KB `.metallib`** 并直接打入单个 **约 16 MB 自包含可执行文件**（仅链接 Apple 系统框架——**零 MLX、零 Python、零 PyTorch**）。它可将位图 PNG / JPEG / WebP / BMP（应用图标、扁平插画、等距架构图、几何海报等）直接转换为语义清晰、可自由编辑的 `<svg>`（含线性渐变、滤镜、`<defs>`、`<g>` 语义分组与 `<use>` 复用）。在 Apple M5 Pro 上实测解码最高达 **270.7 tok/s**，GPU 显存恒定仅 **3.83 GiB**（较 PyTorch MPS **提速 16–24×**、**显存降低 10–19×**，且与 PyTorch FP32 CPU 参考实现达成 **32/32 逐 token 精确一致**）。

---

## 预置样本实测效果

仓库 [`samples/`](samples/) 目录预置了 4 组原创样本图片及其真实 Metal 4 矢量输出，并已直接内嵌至 Web Studio，启动后无需准备图片即可一键点击体验。以下全部 SVG 均在 Apple M5 Pro 本地实测生成（`--precision bf16`，`temperature = 0.0`，显存恒定 `7.29 GiB`）：

| 样本 | 原始位图 | Metal 4 生成的矢量 SVG | 输出规模与速度 |
|---|---|---|---|
| **折纸蜂鸟图标**<br>`samples/prism-icon.png` | <img src="docs/samples/prism-icon.jpg" width="210" alt="Prism Icon 原图" /> | <img src="samples/prism-icon.svg" width="210" alt="Prism Icon SVG" /> | **5.7 KB** · 93 个元素（7 组渐变 + 阴影滤镜）<br>2,213 tok @ **169.3 tok/s**（20.2 秒） |
| **日落雪山风景**<br>`samples/alpine-sunset.png` | <img src="docs/samples/alpine-sunset.jpg" width="210" alt="Alpine Sunset 原图" /> | <img src="samples/alpine-sunset.svg" width="210" alt="Alpine Sunset SVG" /> | **10.6 KB** · 105 个元素（8 组渐变 + 40 处 `<use>`）<br>4,218 tok @ **161.0 tok/s**（33.1 秒） |
| **等距神经芯片**<br>`samples/neural-chip.png` | <img src="docs/samples/neural-chip.jpg" width="210" alt="Neural Chip 原图" /> | <img src="samples/neural-chip.svg" width="210" alt="Neural Chip SVG" /> | **13.2 KB** · 178 个元素（7 组渐变 + 22 处 `<use>`）<br>5,211 tok @ **157.3 tok/s**（40.6 秒） |
| **包豪斯几何拱门**<br>`samples/bauhaus-poster.png` | <img src="docs/samples/bauhaus-poster.png" width="210" alt="Bauhaus Arch 原图" /> | <img src="samples/bauhaus-poster.svg" width="210" alt="Bauhaus Arch SVG" /> | **3.2 KB** · 41 个元素（4 组渐变）<br>1,252 tok @ **172.3 tok/s**（14.6 秒） |

> 欢迎前往 [中文项目主页](https://tyrchen.github.io/unlimited-svg-rs/?lang=zh) 在线拖动分屏滑块，实时对比原图与矢量 SVG 细节。

---

## 核心特性

- **零 MLX 原生 Apple Metal 4 引擎（193 KB 内嵌 AOT 着色器库）**：
  - **零物化 SAM 全局 FlashAttention**（`sam_flash_attn_relpos_bf16`）：将 online softmax 与分解式相对位置偏置（`rel_pos_h` / `rel_pos_w`）融合进单个内核，彻底消除导致 PyTorch MPS 内存暴涨的 **12.8 GB** `4096 × 4096` 全局注意力矩阵。
  - **Metal 4 NAX 矩阵硬件加速**：在 M5+ 神经加速器上启用 `mpp::tensor_ops::matmul2d`，并在 M1–M4 上自动平滑回退至 Metal 3.2 通用实现。
  - **64 专家 Top-6 融合 MoE 与单 CommandBuffer 解码**：融合路由器 Softmax、`gate+up+SwiGLU` 与 `down+加权汇聚+共享专家+残差`；全部 12 层 DeepseekV2 MoE 与 GPU 两段式 Argmax（仅回读 4 字节）均编码进单次 `MTLCommandBuffer`。
  - **恒定有界 GPU 显存**：预分配 `ScratchArena` + 静态 `18,432` token KV Cache（`1.05 GiB`）+ `MTLResidencySet` 权重常驻，彻底杜绝 PyTorch MPS 长解码动辄 60–72 GiB 的内存失控。
- **加载期 GPU 在线量化（`bf16` / `q8` / `q4`）**：无需提前离线转换模型权重。通过并行直接 `pread` 流式读取官方 `baidu/Unlimited-SVG` BF16 safetensors（冷加载仅 **0.71–1.08 秒**），按需在 GPU 上将 LLM MoE 与输出头实时量化为 `Q8`（`5.03 GiB`）或 `Q4`（`3.83 GiB`），同时保持 DeepEncoder 视觉编码器全精度 `BF16`。
- **逐 Token 精确数值对齐**：`BF16` 与 `Q4` 模式均与 PyTorch FP32 CPU 参考实现达成 **32 / 32 逐 token 完全一致**（可通过 `cargo run --release --example golden_parity` 复现）。
- **内嵌 Web Studio 与预置样本画廊**：基于 React 19 + Tailwind v4 构建的工作台直接通过 `rust-embed` 打入二进制，内置 4 张可一键点击体验的预置样本，支持拖拽/粘贴上传、SSE 逐段实时渲染矢量预览、原图/SVG 分屏对比滑块、透明棋盘格/浅色/深色底切换、缩放、SVG 标签统计及本地 SQLite 历史记录。
- **可嵌入的纯 Rust 推理库**：核心推理封装在全仓 `#![forbid(unsafe_code)]` 的 `unlimited-svg` / `unlimited-svg-core` crate 中，方便 Motif 或桌面应用直接进程内调用，无需拉起外部子进程。

---

## Apple M5 Pro（64 GiB）性能实测

测试模型为 `baidu/Unlimited-SVG`（33.4 亿参数：12 层 SAM-ViT-B + 24 层 CLIP-L-14 DeepEncoder -> 1,057 视觉 token -> 12 层 DeepseekV2 64 专家 Top-6 MoE）：

| 测试图像 | 运行时 / 精度 | 冷加载 | 视觉编码 | Prefill | 解码速率 | 输出 Token | 总耗时 | 峰值显存 / 内存 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `chime-icon.png` | PyTorch MPS (`f32`) | ~18.0 s | — | — | ~11.0 tok/s | ~460 | ~60.0 s | **72.66 GiB**（存在 OOM 风险） |
| `chime-icon.png` | **`unlimited-svg-rs` `bf16`** | **1.08 s** | 5.55 s | 1.45 s | **178.9 tok/s** | 460 | **9.57 s** | **7.29 GiB**（恒定） |
| `chime-icon.png` | **`unlimited-svg-rs` `q8`** | **0.78 s** | 5.38 s | 0.72 s | **232.5 tok/s** | 460 | **8.07 s** | **5.03 GiB**（恒定） |
| `chime-icon.png` | **`unlimited-svg-rs` `q4`** | **0.71 s** | 5.42 s | 0.43 s | **270.7 tok/s** | 460 | **7.57 s** | **3.83 GiB**（恒定） |
| `architecture-deployment.png` | PyTorch MPS (`f32`) | — | — | — | ~11.0 tok/s | 1,695 | 167.12 s | 64+ GiB |
| `architecture-deployment.png` | **`unlimited-svg-rs` `bf16`** | 1.08 s | 5.55 s | 1.45 s | **174.2 tok/s** | 1,695 | **16.64 s** | **7.29 GiB**（恒定） |
| `mtn10.png`（复杂风景插画） | **`unlimited-svg-rs` `bf16`** | 1.08 s | 5.55 s | 1.45 s | **157.5 tok/s** | 5,980 | **44.69 s** | **7.29 GiB**（恒定，16 KB SVG） |

---

## 快速开始

### 1. 安装

**方式一：直接下载 macOS Apple Silicon 预编译单文件（推荐）**

```bash
curl -fsSL https://github.com/tyrchen/unlimited-svg-rs/releases/latest/download/unlimited-svg-v0.1.0-aarch64-apple-darwin.tar.gz \
  | tar -xz -C /usr/local/bin
```

**方式二：从 `crates.io` 安装（需 Apple Silicon + Xcode Metal 工具链）**

```bash
cargo install unlimited-svg-cli
```

**方式三：从源码编译安装**

```bash
git clone https://github.com/tyrchen/unlimited-svg-rs.git
cd unlimited-svg-rs
make install
```

### 2. 运行 CLI 与内嵌 Studio

首次运行会自动查找 `~/.cache/huggingface/hub` 中的本地缓存，如缺失则自动断点续传拉取 `baidu/Unlimited-SVG`（约 6.7 GB，支持通过 `HF_ENDPOINT` 指定国内镜像）：

```bash
# 检查本机 Metal 4 设备、内嵌 AOT 着色器库与本地模型缓存状态
unlimited-svg doctor

# 启动内嵌 Web Studio（内置 4 组预置样本，推荐 Q4：3.83 GiB 显存、~270 tok/s）
unlimited-svg serve --precision q4 --open

# 命令行直接将单张位图转换为 SVG
unlimited-svg trace samples/prism-icon.png -o prism-icon.svg --precision q4

# 使用全精度 BF16 转换并输出完整 JSON 指标
unlimited-svg trace samples/alpine-sunset.png -o alpine-sunset.svg --precision bf16 --json

# 对指定图像进行速度与显存基准测试
unlimited-svg bench samples/bauhaus-poster.png --precision q4
```

---

## Rust 库集成示例

在 `Cargo.toml` 中引入 `unlimited-svg`（Apple Silicon macOS）：

```toml
[dependencies]
unlimited-svg = "0.1"
```

```rust
use unlimited_svg::{EngineConfig, Precision, SvgEngine, TraceOptions};

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let config = EngineConfig::default().with_precision(Precision::Q4);
    let mut engine = SvgEngine::from_pretrained(config).await?;

    let result = engine.trace_file("samples/prism-icon.png", &TraceOptions::default())?;
    if let Some(svg) = result.svg {
        std::fs::write("prism-icon.svg", svg)?;
        println!(
            "已生成 {} 字节（解码 {:.1} tok/s）",
            result.stats.map_or(0, |s| s.bytes),
            result.metrics.decode_tokens_per_sec,
        );
    }
    Ok(())
}
```

如需在生成过程中逐段预览或支持中途取消，可调用 `engine.trace_stream(...)`。

---

## HTTP 与 SSE 接口

运行 `unlimited-svg serve --port 8787` 后暴露以下端点：

| 路径 | 方法 | 说明 |
|---|---|---|
| `/` | `GET` | 内嵌 React 19 SVG Studio（内置 `/samples/*` 预置样本资源） |
| `/health` | `GET` | 返回 Metal 设备名、精度、AOT 库体积、GPU 驻留显存与 KV Cache 占用 |
| `/v1/trace` | `POST` | JSON `{ image_base64, filename, options }` -> 同步返回 `TraceResult` |
| `/v1/trace/upload` | `POST` | `multipart/form-data` 图片上传 -> 同步返回 `TraceResult` |
| `/v1/trace/stream` | `POST` | JSON `{ image_base64, filename, options }` -> SSE 流式推送 `stage` / `token` / `done` / `error` |
| `/v1/history` | `GET` | 列出本地 SQLite 历史记录（`~/.cache/unlimited-svg/studio.db`） |
| `/v1/history/{id}` | `GET` / `DELETE` | 读取完整 SVG/原图详情或删除历史条目 |

---

## Workspace 架构

```text
unlimited-svg-rs/
├── crates/
│   ├── core/             # unlimited-svg-core（#![forbid(unsafe_code)]）：领域类型、2048x2048 EXIF/灰底预处理、roxmltree SVG 统计
│   ├── metal-runtime/    # unlimited-svg-metal-runtime：唯一隔离的 objc2-metal FFI、5 套 Metal 4 AOT 着色器、常驻集、静态 Arena、并发 pread
│   └── unlimited-svg/    # unlimited-svg（#![forbid(unsafe_code)]）：HF 下载器、bicubic 预插值、DeepEncoder（SAM+CLIP）、12 层 MoE LLM、SvgEngine
├── apps/
│   ├── web/              # React 19 + TypeScript + Tailwind v4 Studio 前端（构建输出至 apps/server/assets）
│   ├── server/           # unlimited-svg-server：独立 GPU 线程 Actor、Axum HTTP/SSE 路由、SQLite 历史库、rust-embed 内嵌前端
│   └── cli/              # unlimited-svg-cli（二进制名 unlimited-svg）：trace / serve / doctor / bench / download
├── samples/              # 4 组原创预置样本位图 + 实测 Metal 4 生成的 SVG
└── docs/                 # 中英文双语 GitHub Pages 展示站点
```

---

## 致谢与许可

- **推理引擎、Metal 4 着色器、CLI 与 Studio**：采用 MIT 许可证，详见 [LICENSE.md](LICENSE.md)。
- **模型权重**：[`baidu/Unlimited-SVG`](https://huggingface.co/baidu/Unlimited-SVG)（运行时从 Hugging Face Hub 自动下载，遵循原模型许可证）。
