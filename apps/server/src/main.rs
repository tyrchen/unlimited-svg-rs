//! Standalone `unlimited-svg-server` binary entry point.

use std::net::SocketAddr;

use unlimited_svg::{EngineConfig, SvgEngine};
use unlimited_svg_server::{ServerConfig, run_server, store::HistoryStore};

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("info")),
        )
        .init();

    let addr: SocketAddr = std::env::var("UNLIMITED_SVG_ADDR")
        .unwrap_or_else(|_| "127.0.0.1:8787".to_owned())
        .parse()?;
    let engine = SvgEngine::from_pretrained(EngineConfig::default()).await?;
    run_server(
        engine,
        ServerConfig {
            addr,
            db_path: HistoryStore::default_path(),
        },
    )
    .await
}
