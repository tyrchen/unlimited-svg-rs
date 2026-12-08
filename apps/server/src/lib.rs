//! Axum HTTP/SSE server and embedded Web Studio for `unlimited-svg-rs` (`clade:DES-401`).

pub mod actor;
pub mod store;

use std::{
    convert::Infallible,
    net::SocketAddr,
    path::PathBuf,
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
};

use axum::{
    Json, Router,
    body::Body,
    extract::{DefaultBodyLimit, Multipart, Path, State},
    http::{HeaderMap, StatusCode, Uri, header},
    response::{
        IntoResponse, Response,
        sse::{Event, KeepAlive, Sse},
    },
    routing::{delete, get, post},
};
use base64::{Engine as _, engine::general_purpose::STANDARD as BASE64};
use serde::{Deserialize, Serialize};
use tokio::net::TcpListener;
use tower_http::cors::{Any, CorsLayer};
use unlimited_svg::SvgEngine;
use unlimited_svg_core::{StreamEvent, TraceOptions};

use crate::{actor::EngineActor, store::HistoryStore};

#[allow(clippy::disallowed_methods, clippy::disallowed_types)]
mod studio_assets {
    use rust_embed::Embed;

    /// Static React 19 Studio UI assets embedded at compile time from `apps/server/assets`.
    #[derive(Embed)]
    #[folder = "assets"]
    pub struct StudioAssets;
}

use studio_assets::StudioAssets;

#[derive(Clone)]
struct AppState {
    actor: EngineActor,
    history: Arc<HistoryStore>,
}

/// Configuration for [`run_server`].
#[derive(Debug, Clone)]
pub struct ServerConfig {
    /// Socket bind address (e.g. `127.0.0.1:8787`).
    pub addr: SocketAddr,
    /// Path to SQLite history database.
    pub db_path: PathBuf,
}

#[derive(Debug, Serialize)]
struct HealthResponse {
    status: &'static str,
    device_name: String,
    precision: String,
    aot_metallib_kb: usize,
    residency_mib: u64,
    kv_cache_mib: usize,
    load_ms: f64,
}

#[derive(Debug, Deserialize)]
struct TraceJsonRequest {
    image_base64: String,
    #[serde(default = "default_filename")]
    filename: String,
    #[serde(default)]
    options: TraceOptions,
}

fn default_filename() -> String {
    "upload.png".to_owned()
}

/// Builds the Axum [`Router`] with all REST, SSE, and embedded Studio routes.
///
/// # Errors
///
/// Returns an error if the GPU actor thread or SQLite store fails to initialize.
pub fn build_router(engine: SvgEngine, db_path: &std::path::Path) -> anyhow::Result<Router> {
    let actor = EngineActor::spawn(engine)?;
    let history = Arc::new(HistoryStore::open(db_path)?);
    let state = AppState { actor, history };

    let cors = CorsLayer::new()
        .allow_origin(Any)
        .allow_methods(Any)
        .allow_headers(Any);

    Ok(Router::new()
        .route("/health", get(health_handler))
        .route("/v1/trace", post(trace_json_handler))
        .route("/v1/trace/upload", post(trace_multipart_handler))
        .route("/v1/trace/stream", post(trace_stream_handler))
        .route("/v1/history", get(history_list_handler))
        .route("/v1/history/{id}", get(history_get_handler))
        .route("/v1/history/{id}", delete(history_delete_handler))
        .fallback(get(studio_static_handler))
        .layer(DefaultBodyLimit::max(32 * 1024 * 1024))
        .layer(cors)
        .with_state(state))
}

/// Starts the HTTP/SSE + Web Studio server and runs until Ctrl+C.
///
/// # Errors
///
/// Returns an error on socket bind or serve failure.
pub async fn run_server(engine: SvgEngine, config: ServerConfig) -> anyhow::Result<()> {
    let router = build_router(engine, &config.db_path)?;
    let listener = TcpListener::bind(config.addr).await?;
    tracing::info!(addr = %config.addr, "Unlimited-SVG Studio server listening");
    axum::serve(listener, router)
        .with_graceful_shutdown(shutdown_signal())
        .await?;
    Ok(())
}

async fn shutdown_signal() {
    let _ = tokio::signal::ctrl_c().await;
}

async fn health_handler(State(state): State<AppState>) -> Json<HealthResponse> {
    let d = state.actor.diagnostics();
    Json(HealthResponse {
        status: "ok",
        device_name: d.device_name.clone(),
        precision: d.precision.as_str().to_owned(),
        aot_metallib_kb: d.aot_metallib_bytes / 1024,
        residency_mib: d.residency_bytes / (1024 * 1024),
        kv_cache_mib: d.kv_cache_bytes / (1024 * 1024),
        load_ms: d.load_ms,
    })
}

async fn trace_json_handler(
    State(state): State<AppState>,
    headers: HeaderMap,
    Json(req): Json<TraceJsonRequest>,
) -> Response {
    let raw_b64 = strip_data_url_prefix(&req.image_base64);
    let bytes = match BASE64.decode(raw_b64) {
        Ok(b) => b,
        Err(e) => return (StatusCode::BAD_REQUEST, format!("invalid base64: {e}")).into_response(),
    };
    let source_data_url = to_data_url(&req.filename, raw_b64);
    match state.actor.trace_sync(bytes, req.options).await {
        Ok(res) => {
            if res.svg.is_some() {
                let _ = state.history.insert(&req.filename, &source_data_url, &res);
            }
            let wants_svg = headers
                .get(header::ACCEPT)
                .and_then(|v| v.to_str().ok())
                .is_some_and(|v| v.contains("image/svg+xml"));
            if wants_svg && let Some(svg) = res.svg {
                return (
                    [(header::CONTENT_TYPE, "image/svg+xml; charset=utf-8")],
                    svg,
                )
                    .into_response();
            }
            Json(res).into_response()
        }
        Err(e) => (StatusCode::INTERNAL_SERVER_ERROR, e).into_response(),
    }
}

async fn trace_multipart_handler(
    State(state): State<AppState>,
    mut multipart: Multipart,
) -> Response {
    let mut file_bytes: Option<Vec<u8>> = None;
    let mut filename = default_filename();
    let mut options = TraceOptions::default();

    while let Ok(Some(field)) = multipart.next_field().await {
        let name = field.name().unwrap_or_default().to_owned();
        match name.as_str() {
            "image" | "file" => {
                if let Some(fname) = field.file_name() {
                    filename = fname.to_owned();
                }
                match field.bytes().await {
                    Ok(b) => file_bytes = Some(b.to_vec()),
                    Err(e) => return (StatusCode::BAD_REQUEST, e.to_string()).into_response(),
                }
            }
            "temperature" => {
                if let Ok(txt) = field.text().await
                    && let Ok(t) = txt.parse::<f32>()
                {
                    options.temperature = t;
                }
            }
            "max_new_tokens" => {
                if let Ok(txt) = field.text().await
                    && let Ok(m) = txt.parse::<usize>()
                {
                    options.max_new_tokens = m;
                }
            }
            _ => {}
        }
    }

    let Some(bytes) = file_bytes else {
        return (
            StatusCode::BAD_REQUEST,
            "missing 'image' or 'file' multipart field",
        )
            .into_response();
    };
    let source_data_url = to_data_url(&filename, &BASE64.encode(&bytes));
    match state.actor.trace_sync(bytes, options).await {
        Ok(res) => {
            if res.svg.is_some() {
                let _ = state.history.insert(&filename, &source_data_url, &res);
            }
            Json(res).into_response()
        }
        Err(e) => (StatusCode::INTERNAL_SERVER_ERROR, e).into_response(),
    }
}

async fn trace_stream_handler(
    State(state): State<AppState>,
    Json(req): Json<TraceJsonRequest>,
) -> Response {
    let raw_b64 = strip_data_url_prefix(&req.image_base64).to_owned();
    let bytes = match BASE64.decode(&raw_b64) {
        Ok(b) => b,
        Err(e) => return (StatusCode::BAD_REQUEST, format!("invalid base64: {e}")).into_response(),
    };
    let source_data_url = to_data_url(&req.filename, &raw_b64);
    let filename = req.filename;
    let history = Arc::clone(&state.history);

    let (rx, cancelled) = match state.actor.trace_stream(bytes, req.options).await {
        Ok(pair) => pair,
        Err(e) => return (StatusCode::INTERNAL_SERVER_ERROR, e).into_response(),
    };

    struct CancelOnDrop(Arc<AtomicBool>);
    impl Drop for CancelOnDrop {
        fn drop(&mut self) {
            self.0.store(true, Ordering::Relaxed);
        }
    }

    let stream = futures_util::stream::unfold(
        (
            rx,
            CancelOnDrop(cancelled),
            history,
            filename,
            source_data_url,
        ),
        |(mut rx, guard, history, filename, source_data_url)| async move {
            let next = rx.recv().await?;
            let evt: Result<Event, Infallible> = match next {
                Ok(se) => {
                    if let StreamEvent::Done { ref result } = se
                        && result.svg.is_some()
                    {
                        let _ = history.insert(&filename, &source_data_url, result);
                    }
                    let payload = serde_json::to_string(&se).unwrap_or_default();
                    Ok(Event::default().data(payload))
                }
                Err(msg) => {
                    let payload =
                        serde_json::json!({ "type": "error", "message": msg }).to_string();
                    Ok(Event::default().data(payload))
                }
            };
            Some((evt, (rx, guard, history, filename, source_data_url)))
        },
    );

    Sse::new(stream)
        .keep_alive(KeepAlive::default())
        .into_response()
}

async fn history_list_handler(State(state): State<AppState>) -> Response {
    match state.history.list() {
        Ok(items) => Json(items).into_response(),
        Err(e) => (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()).into_response(),
    }
}

async fn history_get_handler(State(state): State<AppState>, Path(id): Path<String>) -> Response {
    match state.history.get(&id) {
        Ok(Some(item)) => Json(item).into_response(),
        Ok(None) => StatusCode::NOT_FOUND.into_response(),
        Err(e) => (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()).into_response(),
    }
}

async fn history_delete_handler(State(state): State<AppState>, Path(id): Path<String>) -> Response {
    match state.history.delete(&id) {
        Ok(true) => StatusCode::NO_CONTENT.into_response(),
        Ok(false) => StatusCode::NOT_FOUND.into_response(),
        Err(e) => (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()).into_response(),
    }
}

async fn studio_static_handler(uri: Uri) -> Response {
    let path = uri.path().trim_start_matches('/');
    let key = if path.is_empty() { "index.html" } else { path };

    let asset = StudioAssets::get(key).or_else(|| StudioAssets::get("index.html"));
    let Some(content) = asset else {
        return (
            StatusCode::NOT_FOUND,
            "Studio assets not bundled (run `pnpm --dir apps/web build` before compiling)",
        )
            .into_response();
    };

    let mime = mime_guess::from_path(if StudioAssets::get(key).is_some() {
        key
    } else {
        "index.html"
    })
    .first_or_octet_stream();

    Response::builder()
        .status(StatusCode::OK)
        .header(header::CONTENT_TYPE, mime.as_ref())
        .body(Body::from(content.data.into_owned()))
        .unwrap_or_else(|_| StatusCode::INTERNAL_SERVER_ERROR.into_response())
}

fn strip_data_url_prefix(s: &str) -> &str {
    if s.starts_with("data:")
        && let Some(idx) = s.find(',')
    {
        return &s[idx + 1..];
    }
    s
}

fn to_data_url(filename: &str, raw_b64: &str) -> String {
    let mime = mime_guess::from_path(filename).first_or(mime_guess::mime::IMAGE_PNG);
    format!("data:{mime};base64,{raw_b64}")
}
