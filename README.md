<p align="center">
  <strong>English</strong> · <a href="README.zh-CN.md">简体中文</a> · <a href="https://tyrchen.github.io/unlimited-svg-rs/">Website</a> · <a href="https://github.com/tyrchen/unlimited-svg-rs/releases">Releases</a> · <a href="https://crates.io/crates/unlimited-svg">Crates.io</a>
</p>

# unlimited-svg-rs

[![Release](https://img.shields.io/github/v/release/tyrchen/unlimited-svg-rs?color=D97757&label=release)](https://github.com/tyrchen/unlimited-svg-rs/releases)
[![Crates.io](https://img.shields.io/crates/v/unlimited-svg?color=D97757)](https://crates.io/crates/unlimited-svg)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE.md)
[![Apple Silicon](https://img.shields.io/badge/Apple%20Silicon-Metal%204%20NAX-141413)](https://tyrchen.github.io/unlimited-svg-rs/)
[![Rust 2024](https://img.shields.io/badge/Rust-2024%20Edition-orange.svg)](rust-toolchain.toml)

**A pure Rust, Zero-MLX, zero-Python native Apple Metal 4 image-to-SVG inference engine, CLI, HTTP/SSE server, and embedded Web Studio for [`baidu/Unlimited-SVG`](https://huggingface.co/baidu/Unlimited-SVG).**

`unlimited-svg-rs` compiles **5 custom Apple Metal 4.0 compute shaders** AOT into a **193 KB `.metallib`** embedded directly inside a single **~16 MB self-contained binary** (linking Apple system frameworks only — **zero MLX, zero Python, zero PyTorch**). It converts raster PNG / JPEG / WebP / BMP images (icons, illustrations, isometric diagrams, geometric posters) into clean, semantic, editable `<svg>` with gradients, `<defs>`, `<g>` groups, and `<use>` reuse — reaching **270.7 tok/s** decode at a flat **3.83 GiB** GPU memory footprint on Apple M5 Pro (**16–24× faster** and **10–19× less memory** than PyTorch MPS, with **32/32 bit-exact greedy parity** against PyTorch FP32 CPU).

---

## Preset Samples Showcase

All 4 original sample images live in [`samples/`](samples/) and are bundled directly inside the embedded Web Studio so you can click and trace them offline on first launch. Every SVG below was generated locally on Apple M5 Pro (`--precision bf16`, `temperature = 0.0`, flat `7.29 GiB` GPU memory):

| Sample | Original Raster | Metal 4 Traced SVG | Output & Speed |
|---|---|---|---|
| **Prism Icon**<br>`samples/prism-icon.png` | <img src="docs/samples/prism-icon.jpg" width="210" alt="Prism Icon original" /> | <img src="samples/prism-icon.svg" width="210" alt="Prism Icon SVG" /> | **5.7 KB** · 93 elements (7 gradients, shadow filter)<br>2,213 tok @ **169.3 tok/s** (20.2 s) |
| **Alpine Sunset**<br>`samples/alpine-sunset.png` | <img src="docs/samples/alpine-sunset.jpg" width="210" alt="Alpine Sunset original" /> | <img src="samples/alpine-sunset.svg" width="210" alt="Alpine Sunset SVG" /> | **10.6 KB** · 105 elements (8 gradients, 40 `<use>`)<br>4,218 tok @ **161.0 tok/s** (33.1 s) |
| **Neural Chip**<br>`samples/neural-chip.png` | <img src="docs/samples/neural-chip.jpg" width="210" alt="Neural Chip original" /> | <img src="samples/neural-chip.svg" width="210" alt="Neural Chip SVG" /> | **13.2 KB** · 178 elements (7 gradients, 22 `<use>`)<br>5,211 tok @ **157.3 tok/s** (40.6 s) |
| **Bauhaus Arch**<br>`samples/bauhaus-poster.png` | <img src="docs/samples/bauhaus-poster.png" width="210" alt="Bauhaus Arch original" /> | <img src="samples/bauhaus-poster.svg" width="210" alt="Bauhaus Arch SVG" /> | **3.2 KB** · 41 elements (4 gradients)<br>1,252 tok @ **172.3 tok/s** (14.6 s) |

> Try interactive side-by-side split-slider comparisons live on the [GitHub Pages Website](https://tyrchen.github.io/unlimited-svg-rs/).

---

## Highlights

- **Zero-MLX Native Apple Metal 4 Engine (`193 KB` AOT Metallib)**:
  - **Zero-materialization SAM global FlashAttention** (`sam_flash_attn_relpos_bf16`): fuses online softmax with decomposed relative positional bias (`rel_pos_h`, `rel_pos_w`), completely eliminating the **12.8 GB** `4096 × 4096` attention matrix that causes PyTorch MPS memory spikes.
  - **Metal 4 NAX Matrix Acceleration**: uses `mpp::tensor_ops::matmul2d` on M5+ Neural Accelerators with automatic portable Metal 3.2 fallback for M1–M4 Macs.
  - **Fused 64-Expert Top-6 MoE & Single-CommandBuffer Decode**: fuses router softmax, `gate+up+SwiGLU`, and `down+weighted_combine+shared+residual` kernels; dispatches all 12 DeepseekV2 MoE layers plus GPU two-pass argmax (4-byte readback) in a single `MTLCommandBuffer`.
  - **Flat, Bounded GPU Memory**: pre-allocated `ScratchArena` + static `18,432`-token KV cache (`1.05 GiB`) + `MTLResidencySet` weight wiring prevent the 60–72 GiB PyTorch MPS memory bloat on long SVG decodes.
- **Load-Time GPU Online Quantization (`bf16` / `q8` / `q4`)**: Zero disk conversion required. Streams official `baidu/Unlimited-SVG` BF16 safetensors via parallel direct-`pread` (`0.71–1.08 s` cold load) and optionally quantizes LLM MoE + LM head weights on GPU to affine `Q8` (`5.03 GiB`) or `Q4` (`3.83 GiB`) while preserving full `BF16` DeepEncoder vision precision.
- **Exact Numerical Parity**: **32 / 32 bit-exact greedy token match** against PyTorch FP32 CPU reference in both `BF16` and `Q4` modes (`cargo run --release --example golden_parity`).
- **Embedded Web Studio with Built-In Preset Samples**: React 19 + Tailwind v4 tracing workbench bundled via `rust-embed` directly inside `unlimited-svg-server` / `unlimited-svg-cli` — featuring 4 instant preset samples, drag-and-drop / clipboard paste, live progressive SSE SVG rendering as paths stream in, Original vs SVG split slider, checkerboard / light / dark canvas backgrounds, zoom, element breakdown telemetry, and local SQLite history.
- **Composable Rust Library**: Core inference lives in `#![forbid(unsafe_code)]` crates (`unlimited-svg`, `unlimited-svg-core`) so host apps like Motif or desktop tools can call `SvgEngine::trace_file` / `trace_stream` in-process with zero subprocesses.

---

## Performance Benchmarks

Measured on **Apple M5 Pro (64 GiB unified memory)** running `baidu/Unlimited-SVG` (3.34B parameters, 12L SAM-ViT-B + 24L CLIP-L-14 DeepEncoder -> 1,057 visual tokens -> 12L DeepseekV2 64-expert Top-6 MoE):

| Image | Runtime / Precision | Cold Load | Vision | Prefill | Decode Speed | Tokens | Total Time | Peak GPU / RAM |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `chime-icon.png` | PyTorch MPS (`f32`) | ~18.0 s | — | — | ~11.0 tok/s | ~460 | ~60.0 s | **72.66 GiB** (OOM risk) |
| `chime-icon.png` | **`unlimited-svg-rs` `bf16`** | **1.08 s** | 5.55 s | 1.45 s | **178.9 tok/s** | 460 | **9.57 s** | **7.29 GiB** (flat) |
| `chime-icon.png` | **`unlimited-svg-rs` `q8`** | **0.78 s** | 5.38 s | 0.72 s | **232.5 tok/s** | 460 | **8.07 s** | **5.03 GiB** (flat) |
| `chime-icon.png` | **`unlimited-svg-rs` `q4`** | **0.71 s** | 5.42 s | 0.43 s | **270.7 tok/s** | 460 | **7.57 s** | **3.83 GiB** (flat) |
| `architecture-deployment.png` | PyTorch MPS (`f32`) | — | — | — | ~11.0 tok/s | 1,695 | 167.12 s | 64+ GiB |
| `architecture-deployment.png` | **`unlimited-svg-rs` `bf16`** | 1.08 s | 5.55 s | 1.45 s | **174.2 tok/s** | 1,695 | **16.64 s** | **7.29 GiB** (flat) |
| `mtn10.png` (complex artwork) | **`unlimited-svg-rs` `bf16`** | 1.08 s | 5.55 s | 1.45 s | **157.5 tok/s** | 5,980 | **44.69 s** | **7.29 GiB** (flat, 16 KB SVG) |

---

## Quickstart

### 1. Install

**Option A — Download prebuilt macOS Apple Silicon binary (recommended):**

```bash
curl -fsSL https://github.com/tyrchen/unlimited-svg-rs/releases/latest/download/unlimited-svg-v0.1.0-aarch64-apple-darwin.tar.gz \
  | tar -xz -C /usr/local/bin
```

**Option B — Install from `crates.io` (requires Xcode Metal toolchain on Apple Silicon):**

```bash
cargo install unlimited-svg-cli
```

**Option C — Build from source:**

```bash
git clone https://github.com/tyrchen/unlimited-svg-rs.git
cd unlimited-svg-rs
make install
```

### 2. Run CLI & Embedded Studio

Weights (`baidu/Unlimited-SVG`, ~6.7 GB) are automatically resolved from `~/.cache/huggingface/hub` or downloaded with resumable HTTP `Range` requests on first run (`HF_ENDPOINT` mirror supported):

```bash
# Inspect Metal 4 device, embedded AOT shader library, and local HF cache
unlimited-svg doctor

# Launch embedded Web Studio with 4 built-in preset samples (recommended Q4: 3.83 GiB, ~270 tok/s)
unlimited-svg serve --precision q4 --open

# Trace a single image from the command line
unlimited-svg trace samples/prism-icon.png -o prism-icon.svg --precision q4

# High-fidelity BF16 trace with JSON metrics output
unlimited-svg trace samples/alpine-sunset.png -o alpine-sunset.svg --precision bf16 --json

# Benchmark throughput & memory across precisions
unlimited-svg bench samples/bauhaus-poster.png --precision q4
```

---

## Rust Library Usage

Add `unlimited-svg` to your `Cargo.toml` (macOS Apple Silicon):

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
            "Generated {} bytes ({:.1} tok/s)",
            result.stats.map_or(0, |s| s.bytes),
            result.metrics.decode_tokens_per_sec,
        );
    }
    Ok(())
}
```

Use `engine.trace_stream(...)` for real-time token/SVG streaming with cancellation support.

---

## HTTP & SSE Server API

When running `unlimited-svg serve --port 8787`:

| Endpoint | Method | Description |
|---|---|---|
| `/` | `GET` | Embedded React 19 SVG Tracing Studio (with 4 preset samples at `/samples/*`) |
| `/health` | `GET` | Metal device name, precision, AOT metallib size, GPU residency & KV cache telemetry |
| `/v1/trace` | `POST` | JSON `{ image_base64, filename, options }` -> synchronous `TraceResult` |
| `/v1/trace/upload` | `POST` | `multipart/form-data` image upload -> synchronous `TraceResult` |
| `/v1/trace/stream` | `POST` | JSON `{ image_base64, filename, options }` -> SSE `stage` / `token` / `done` / `error` events |
| `/v1/history` | `GET` | List recent SQLite-persisted traces (`~/.cache/unlimited-svg/studio.db`) |
| `/v1/history/{id}` | `GET` / `DELETE` | Fetch full trace + source preview or delete a saved record |

---

## Workspace Architecture

```text
unlimited-svg-rs/
├── crates/
│   ├── core/             # unlimited-svg-core (#![forbid(unsafe_code)]): types, 2048x2048 EXIF/pad preprocessing, roxmltree SVG stats
│   ├── metal-runtime/    # unlimited-svg-metal-runtime: isolated objc2-metal FFI, 5 Metal 4 AOT shaders, residency, static arena, pread loader
│   └── unlimited-svg/    # unlimited-svg (#![forbid(unsafe_code)]): HF Hub, bicubic pre-interpolation, DeepEncoder (SAM+CLIP), 12L MoE LLM, SvgEngine
├── apps/
│   ├── web/              # React 19 + TypeScript + Tailwind v4 Studio UI (builds into apps/server/assets)
│   ├── server/           # unlimited-svg-server: dedicated OS-thread GPU actor, Axum HTTP/SSE routes, SQLite history, rust-embed Studio
│   └── cli/              # unlimited-svg-cli (`unlimited-svg` bin): trace / serve / doctor / bench / download
├── samples/              # 4 curated original raster samples + real Metal 4 traced SVGs
└── docs/                 # Bilingual EN / 简体中文 GitHub Pages showcase site
```

---

## Credits & License

- **Engine, Shaders, CLI & Studio**: MIT License — see [LICENSE.md](LICENSE.md).
- **Model Weights**: [`baidu/Unlimited-SVG`](https://huggingface.co/baidu/Unlimited-SVG) (downloaded directly from Hugging Face Hub at runtime; subject to the upstream model license).
