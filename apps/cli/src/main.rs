//! Unified `unlimited-svg` CLI: image-to-SVG tracing, embedded Studio server, hardware doctor,
//! model download, and local benchmarks (`clade:DES-401`).
#![allow(
    clippy::print_stdout,
    clippy::print_stderr,
    clippy::disallowed_methods,
    clippy::disallowed_types
)]

use std::{
    io::{self, Write},
    net::SocketAddr,
    path::PathBuf,
    process::Command,
};

use anyhow::{Context, Result, bail};
use clap::{Parser, Subcommand, ValueEnum};
use unlimited_svg::{
    DEFAULT_MODEL_REPO, EngineConfig, Precision, StreamEvent, SvgEngine, TraceOptions,
    hub::{default_hf_hub_cache_dir, find_cached_snapshot, resolve_or_download},
};
use unlimited_svg_metal_runtime::MetalContext;
use unlimited_svg_server::{ServerConfig, run_server, store::HistoryStore};

#[derive(Debug, Clone, Copy, ValueEnum)]
enum PrecisionArg {
    /// Native BF16 weights (~7.3 GiB GPU memory, highest fidelity).
    Bf16,
    /// Load-time affine 8-bit quantization for MoE + lm_head (~4.8 GiB GPU memory).
    Q8,
    /// Load-time affine 4-bit quantization for MoE + lm_head (~3.8 GiB GPU memory, max speed).
    Q4,
}

impl From<PrecisionArg> for Precision {
    fn from(v: PrecisionArg) -> Self {
        match v {
            PrecisionArg::Bf16 => Self::Bf16,
            PrecisionArg::Q8 => Self::Q8,
            PrecisionArg::Q4 => Self::Q4,
        }
    }
}

#[derive(Debug, Parser)]
#[command(
    name = "unlimited-svg",
    version,
    about = "Zero-MLX Native Apple Metal 4 image-to-SVG tracer, HTTP/SSE server & Studio"
)]
struct Cli {
    /// Model repository ID or local directory path.
    #[arg(long, global = true, default_value = DEFAULT_MODEL_REPO, env = "UNLIMITED_SVG_MODEL")]
    model: String,

    /// Load-time decoder precision (vision tower always stays in native BF16).
    #[arg(long, global = true, value_enum, default_value_t = PrecisionArg::Bf16, env = "UNLIMITED_SVG_PRECISION")]
    precision: PrecisionArg,

    /// Preallocated static KV cache sequence length.
    #[arg(long, global = true, default_value_t = 18_432)]
    max_seq_len: usize,

    #[command(subcommand)]
    command: Commands,
}

#[derive(Debug, Subcommand)]
enum Commands {
    /// Trace an image file into an editable, XML-validated SVG.
    Trace {
        /// Input image path (PNG, JPEG, WebP, BMP, TIFF).
        input: PathBuf,
        /// Output `.svg` path (defaults to `<input_stem>.svg`, or `-` for stdout).
        #[arg(short, long)]
        output: Option<PathBuf>,
        /// Sampling temperature (`0.0` = greedy for icons/diagrams; `0.5-0.8` for photos).
        #[arg(short, long, default_value_t = 0.0)]
        temperature: f32,
        /// Nucleus top-p cutoff when `temperature > 0`.
        #[arg(long, default_value_t = 0.95)]
        top_p: f32,
        /// Maximum generated tokens.
        #[arg(long, default_value_t = 16_384)]
        max_tokens: usize,
        /// Optional RNG seed for stochastic sampling.
        #[arg(long)]
        seed: Option<u64>,
        /// Emit full JSON result (metrics + stats + SVG) to stdout.
        #[arg(long)]
        json: bool,
    },

    /// Start the HTTP/SSE API server and embedded Web Studio.
    Serve {
        /// Host address to bind.
        #[arg(long, default_value = "127.0.0.1")]
        host: String,
        /// TCP port to listen on.
        #[arg(short, long, default_value_t = 8787)]
        port: u16,
        /// SQLite history database path.
        #[arg(long)]
        db: Option<PathBuf>,
        /// Automatically open Unlimited-SVG Studio in the default browser.
        #[arg(long)]
        open: bool,
    },

    /// Verify Apple Silicon GPU, embedded Metal 4 AOT library, and local model cache.
    Doctor,

    /// Download `baidu/Unlimited-SVG` weights into the standard Hugging Face cache.
    Download,

    /// Benchmark cold load, vision encoding, prefill, and decode throughput on an image.
    Bench {
        /// Input image path to benchmark.
        input: PathBuf,
        /// Number of trace iterations.
        #[arg(long, default_value_t = 1)]
        runs: usize,
        /// Maximum tokens per run.
        #[arg(long, default_value_t = 16_384)]
        max_tokens: usize,
    },
}

#[tokio::main]
async fn main() -> Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("warn")),
        )
        .with_writer(io::stderr)
        .init();

    let cli = Cli::parse();
    let precision: Precision = cli.precision.into();

    match cli.command {
        Commands::Doctor => run_doctor(&cli.model),
        Commands::Download => {
            let files = resolve_or_download(Some(&cli.model)).await?;
            println!("Model ready at: {}", files.root_dir.display());
            println!("  weights:   {}", files.weights_path.display());
            println!("  tokenizer: {}", files.tokenizer_path.display());
            Ok(())
        }
        Commands::Trace {
            input,
            output,
            temperature,
            top_p,
            max_tokens,
            seed,
            json,
        } => {
            let cfg = EngineConfig::default()
                .with_model(&cli.model)
                .with_precision(precision)
                .with_max_seq_len(cli.max_seq_len);
            let mut engine = SvgEngine::from_pretrained(cfg).await?;
            let bytes = std::fs::read(&input)
                .with_context(|| format!("failed to read {}", input.display()))?;
            let mut opts = TraceOptions::default();
            opts.temperature = temperature;
            opts.top_p = top_p;
            opts.max_new_tokens = max_tokens;
            opts.seed = seed;

            let show_progress = !json && output.as_deref() != Some(std::path::Path::new("-"));
            let result = engine.trace_stream(&bytes, &opts, |evt| {
                if show_progress {
                    match evt {
                        StreamEvent::VisionComplete {
                            vision_ms,
                            prefill_ms,
                            ..
                        } => {
                            eprintln!(
                                "vision {:.0} ms · prefill {:.0} ms · decoding…",
                                vision_ms, prefill_ms
                            );
                        }
                        StreamEvent::Token {
                            tokens_generated,
                            tokens_per_sec,
                            ..
                        } if tokens_generated % 32 == 0 => {
                            eprint!(
                                "\r  tokens: {:>5} · {:>5.1} tok/s",
                                tokens_generated, tokens_per_sec
                            );
                            let _ = io::stderr().flush();
                        }
                        _ => {}
                    }
                }
                true
            })?;

            if show_progress {
                eprintln!();
            }

            if json {
                if let (Some(out_path), Some(svg)) = (&output, &result.svg)
                    && out_path != std::path::Path::new("-")
                {
                    std::fs::write(out_path, svg)
                        .with_context(|| format!("failed to write {}", out_path.display()))?;
                }
                println!("{}", serde_json::to_string_pretty(&result)?);
                return Ok(());
            }

            let Some(svg) = &result.svg else {
                bail!(
                    "model output did not contain a valid closed <svg>...</svg> (generated {} \
                     tokens)",
                    result.metrics.output_tokens
                );
            };

            let out_path = output.unwrap_or_else(|| input.with_extension("svg"));
            if out_path == std::path::Path::new("-") {
                println!("{svg}");
            } else {
                std::fs::write(&out_path, svg)
                    .with_context(|| format!("failed to write {}", out_path.display()))?;
                let els = result.stats.as_ref().map_or(0, |s| s.total_elements);
                eprintln!(
                    "Wrote {} ({:.1} KB, {} elements) in {:.2}s ({} tokens @ {:.1} tok/s, {})",
                    out_path.display(),
                    svg.len() as f64 / 1024.0,
                    els,
                    result.metrics.total_ms / 1000.0,
                    result.metrics.output_tokens,
                    result.metrics.decode_tokens_per_sec,
                    precision.as_str(),
                );
            }
            Ok(())
        }
        Commands::Serve {
            host,
            port,
            db,
            open,
        } => {
            let addr: SocketAddr = format!("{host}:{port}")
                .parse()
                .context("invalid --host / --port")?;
            let cfg = EngineConfig::default()
                .with_model(&cli.model)
                .with_precision(precision)
                .with_max_seq_len(cli.max_seq_len);
            eprintln!(
                "Loading {} ({}) on Apple Metal 4…",
                cli.model,
                precision.as_str()
            );
            let engine = SvgEngine::from_pretrained(cfg).await?;
            let d = engine.diagnostics();
            let url = format!("http://{addr}");
            eprintln!(
                "Unlimited-SVG Studio ready at {url} ({}, {:.2} GiB wired, loaded in {:.2}s)",
                d.device_name,
                d.residency_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
                d.load_ms / 1000.0,
            );
            if open {
                let _ = Command::new("open").arg(&url).spawn();
            }
            let db_path = db.unwrap_or_else(HistoryStore::default_path);
            run_server(engine, ServerConfig { addr, db_path }).await
        }
        Commands::Bench {
            input,
            runs,
            max_tokens,
        } => {
            let cfg = EngineConfig::default()
                .with_model(&cli.model)
                .with_precision(precision)
                .with_max_seq_len(cli.max_seq_len);
            let mut engine = SvgEngine::from_pretrained(cfg).await?;
            let d = engine.diagnostics();
            println!(
                "Device: {} | Precision: {} | Metallib: {} KB | Wired: {:.2} GiB | Total Metal: \
                 {:.2} GiB | Load: {:.2}s",
                d.device_name,
                d.precision.as_str(),
                d.aot_metallib_bytes / 1024,
                d.residency_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
                d.current_metal_allocated_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
                d.load_ms / 1000.0,
            );
            let mut opts = TraceOptions::default();
            opts.max_new_tokens = max_tokens;
            for r in 1..=runs {
                let res = engine.trace_file(&input, &opts)?;
                let m = &res.metrics;
                let els = res.stats.as_ref().map_or(0, |s| s.total_elements);
                let kb = res.svg.as_ref().map_or(0.0, |s| s.len() as f64 / 1024.0);
                println!(
                    "Run {r}/{runs}: vision={:.0}ms prefill={:.0}ms decode={:.0}ms total={:.2}s | \
                     {} tok ({:.1} tok/s) | {:.1} KB, {} els",
                    m.vision_ms,
                    m.prefill_ms,
                    m.decode_ms,
                    m.total_ms / 1000.0,
                    m.output_tokens,
                    m.decode_tokens_per_sec,
                    kb,
                    els
                );
            }
            Ok(())
        }
    }
}

fn run_doctor(model: &str) -> Result<()> {
    let ctx = MetalContext::new().context("failed to initialize Apple Metal 4 context")?;
    println!("Apple Metal 4 Runtime: OK");
    println!("  Device:            {}", ctx.device_name());
    println!(
        "  Recommended VRAM:  {:.1} GiB",
        ctx.recommended_max_working_set_bytes() as f64 / (1024.0 * 1024.0 * 1024.0)
    );
    println!(
        "  Embedded Metallib: {} KB",
        ctx.aot_metallib_bytes() / 1024
    );
    println!(
        "  HF Cache Dir:      {}",
        default_hf_hub_cache_dir().display()
    );
    if let Some(files) = find_cached_snapshot(model) {
        println!("  Cached Model:      FOUND ({})", files.root_dir.display());
    } else {
        println!("  Cached Model:      not yet cached (will auto-download `{model}` on first run)");
    }
    Ok(())
}
