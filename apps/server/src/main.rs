//! Entry point for the unlimited-svg-rs server.

mod telemetry;

use unlimited_svg_rs_core::VERSION;

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    telemetry::init()?;
    tracing::info!(version = VERSION, "server started");
    Ok(())
}
