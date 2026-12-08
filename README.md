# unlimited-svg-rs

[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE.md)
[![Apple Silicon](https://img.shields.io/badge/Apple%20Silicon-Metal%204%20NAX-141413)](#performance-benchmarks)
[![Rust 2024](https://img.shields.io/badge/Rust-2024%20Edition-orange.svg)](rust-toolchain.toml)

**A pure Rust, Zero-MLX, zero-Python local image-to-SVG inference engine, embeddable Rust crate (`unlimited-svg`), HTTP/SSE server, unified CLI, and embedded Web Studio for [`baidu/Unlimited-SVG`](https://huggingface.co/baidu/Unlimited-SVG) on Apple Silicon (Native Metal 4 AOT).**

`unlimited-svg-rs` compiles all Vision (SAM-ViT-B + CLIP-L-14 + Projector) and 12-layer Sparse MoE compute shaders AOT into a **193 KB embedded Metal 4 `.metallib`** and bundles a React 19 **SVG Tracing Studio** right inside a single **16 MB** binary — zero Python, zero MLX, zero external `.metallib` or dylibs.

Compared with running `baidu/Unlimited-SVG` on PyTorch MPS (which suffers from a silent `masked_scatter_` broadcast bug, `8.7–11.2 tok/s` eager MoE loops, and `64–72+ GiB` allocator bloat), `unlimited-svg-rs` runs with **flat, bounded memory (`3.8–7.3 GiB`)** and achieves **`174–272 tok/s`** decode (**16–24× faster**) with **32/32 bit-exact greedy token parity** against PyTorch FP32 CPU reference.

---

## Highlights

- **Zero-MLX Native Apple Metal 4 AOT Engine (`193 KB` Embedded Metallib)**:
  - Zero-materialization SAM-ViT-B Online-Softmax FlashAttention with on-the-fly decomposed `rel_pos_h/w` (eliminates the `12.8 GB` `16,384 × 16,384` global attention matrix).
  - Metal 4 NAX `mpp::tensor_ops::matmul2d` tiled GEMM (with portable Metal 3.2 fallback) for DeepEncoder and prompt prefill.
  - End-to-end fused 64-expert Top-6 Softmax MoE (`router+softmax+topk6`, `gate+up+SwiGLU`, `down+weighted_combine+shared+residual`) + Split-KV Flash-Decoding executed in a **single `MTLCommandBuffer`** per decode token.
  - `MTLResidencySet` weight wiring + preallocated static KV cache (`18,432` tokens = `1.05 GiB`) and static `ScratchArena` — zero runtime GPU allocations.
- **Load-Time GPU Quantization (`--precision bf16 | q8 | q4`)**: Keep DeepEncoder in native `BF16` for crisp coordinates while compressing the 11 MoE layers and `lm_head` on GPU in `< 0.8 s` (`Q4` drops total GPU memory to **3.83 GiB** and hits **270+ tok/s**).
- **Embeddable Library Crates (`crates.io`-ready)**: Cleanly split into `unlimited-svg-core`, `unlimited-svg-metal-runtime` (the sole `unsafe` FFI boundary), and `unlimited-svg` (`#![forbid(unsafe_code)]`) so downstream Rust apps (such as `motif`) can trace images to editable SVG in 3 lines of Rust.
- **Unified Single-Binary CLI & Embedded Web Studio**: Run `unlimited-svg serve --open` for drag-and-drop / clipboard paste tracing, live progressive SVG rendering via SSE, interactive Original-vs-SVG split-slider comparison, element breakdown telemetry, and local SQLite history.

---

## Performance Benchmarks

Measured on an **Apple M5 Pro (64 GiB unified memory, macOS, Native Metal 4 AOT)** using `baidu/Unlimited-SVG` (3.34B total / ~0.57B active params/token):

| Sample | Engine & Precision | Cold Load | Vision (2048²) | Prefill (1,060t) | Decode Speed | Output Tokens | Total Time | GPU Memory |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `chime-icon.png` (512×512) | PyTorch 2.6 MPS `bf16` *(patched)* | 4.10 s | — | — | 11.2 tok/s | 460 | 41.10 s | ~15–72 GiB *(grows)* |
| `chime-icon.png` (512×512) | **`unlimited-svg-rs` `bf16`** | **1.08 s** | 5.55 s | 1.45 s | **178.9 tok/s** | 460 | **9.57 s** | **7.29 GiB** *(flat)* |
| `chime-icon.png` (512×512) | **`unlimited-svg-rs` `q8`** | **0.78 s** | 5.38 s | 0.72 s | **232.5 tok/s** | 460 | **8.07 s** | **5.03 GiB** *(flat)* |
| `chime-icon.png` (512×512) | **`unlimited-svg-rs` `q4`** | **0.71 s** | 5.42 s | 0.43 s | **270.7 tok/s** | 460 | **7.57 s** | **3.83 GiB** *(flat)* |
| `architecture-deployment.png` | PyTorch 2.6 MPS `bf16` *(patched)* | 4.10 s | — | — | 8.7 tok/s | 1,453 | 167.12 s | bloat |
| `architecture-deployment.png` | **`unlimited-svg-rs` `bf16`** | **0.57 s** | 5.52 s | 1.39 s | **174.2 tok/s** | 1,695 | **16.64 s** | **7.29 GiB** *(flat)* |
| `mtn10.png` (landscape artwork) | **`unlimited-svg-rs` `bf16`** | **0.56 s** | 5.41 s | 1.32 s | **157.5 tok/s** | 5,980 | **44.69 s** | **7.29 GiB** *(flat)* |

---

## Quick Start

### CLI & Studio

```bash
# Build frontend + install single binary (`~/.cargo/bin/unlimited-svg`)
make install

# Check Apple Silicon GPU, embedded Metal 4 library, and HF cache
unlimited-svg doctor

# Trace an image to SVG (auto-downloads `baidu/Unlimited-SVG` into ~/.cache/huggingface/hub)
unlimited-svg trace logo.png -o logo.svg --precision q4

# Launch the HTTP/SSE API server and open the embedded Web Studio
unlimited-svg serve --precision q4 --open
```

### Embedding as a Rust Library (e.g. from `motif`)

Add `unlimited-svg` to your `Cargo.toml`:

```toml
[dependencies]
unlimited-svg = "0.1"
```

Trace an image in Rust (`#![forbid(unsafe_code)]`):

```rust
use std::path::Path;
use unlimited_svg::{EngineConfig, Precision, SvgEngine, TraceOptions};

#[tokio::main]
async fn main() -> unlimited_svg::Result<()> {
    let config = EngineConfig::default().with_precision(Precision::Q4);
    let mut engine = SvgEngine::from_pretrained(config).await?;

    let result = engine.trace_file(Path::new("diagram.png"), &TraceOptions::default())?;
    if let Some(svg) = result.svg {
        std::fs::write("diagram.svg", svg)?;
    }
    Ok(())
}
```

### HTTP / SSE API

- `GET /health` — Apple Silicon device, precision, embedded metallib size, wired GPU memory, cold load time.
- `POST /v1/trace` — JSON `{ "image_base64": "...", "filename": "icon.png", "options": { ... } }` (returns `TraceResult` JSON, or raw SVG when `Accept: image/svg+xml`).
- `POST /v1/trace/upload` — `multipart/form-data` (`image` / `file`, `temperature`, `max_new_tokens`).
- `POST /v1/trace/stream` — Server-Sent Events streaming `vision_complete`, `token`, and `done` frames.
- `GET /v1/history`, `GET /v1/history/{id}`, `DELETE /v1/history/{id}` — local SQLite trace history.

---

## Workspace Crates

| Crate | Path | `unsafe` | Role |
| :--- | :--- | :---: | :--- |
| `unlimited-svg-core` | `crates/core` | `forbid` | Domain types, EXIF + alpha-flatten + 2048² bicubic preprocessing, SVG XML validation & element stats |
| `unlimited-svg-metal-runtime` | `crates/metal-runtime` | isolated | Native Apple Metal 4 AOT runtime, `MTLResidencySet`, `ScratchArena`, parallel `pread` loader, Vision + MoE shaders |
| `unlimited-svg` | `crates/unlimited-svg` | `forbid` | High-level `SvgEngine` facade, HF Hub auto-downloader, DeepEncoder & 12-layer MoE decoder |
| `unlimited-svg-server` | `apps/server` | `forbid` | Dedicated GPU Actor, Axum HTTP/SSE server, SQLite history store, `rust-embed` Studio |
| `unlimited-svg-cli` (`unlimited-svg`) | `apps/cli` | `forbid` | Unified single-binary CLI (`trace`, `serve`, `doctor`, `bench`, `download`) |

### Publishing Order to `crates.io`

```bash
cargo publish -p unlimited-svg-core
cargo publish -p unlimited-svg-metal-runtime
cargo publish -p unlimited-svg
cargo publish -p unlimited-svg-server
cargo publish -p unlimited-svg-cli
```

---

## License

MIT — see [LICENSE.md](LICENSE.md). Model weights for `baidu/Unlimited-SVG` are released by Baidu under the MIT License.
