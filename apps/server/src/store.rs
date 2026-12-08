//! Local SQLite persistence for Unlimited-SVG Studio trace history.
#![allow(clippy::disallowed_methods, clippy::disallowed_types)]

use std::{
    path::{Path, PathBuf},
    sync::Mutex,
};

use rusqlite::{Connection, params};
use serde::Serialize;
use unlimited_svg_core::{SvgStats, TraceMetrics, TraceResult};
use uuid::Uuid;

/// Compact list entry returned by `GET /v1/history`.
#[derive(Debug, Clone, Serialize)]
pub struct HistorySummary {
    /// Unique trace UUID.
    pub id: String,
    /// Original filename.
    pub filename: String,
    /// Original image width.
    pub width: u32,
    /// Original image height.
    pub height: u32,
    /// Number of generated SVG tokens.
    pub output_tokens: usize,
    /// Sustained decode speed in tokens per second.
    pub decode_tps: f64,
    /// SVG UTF-8 byte size.
    pub svg_bytes: usize,
    /// RFC-3339-like UTC creation timestamp.
    pub created_at: String,
}

/// Full persisted trace entry returned by `GET /v1/history/{id}`.
#[derive(Debug, Clone, Serialize)]
pub struct HistoryDetail {
    /// Unique trace UUID.
    pub id: String,
    /// Original filename.
    pub filename: String,
    /// Original image width.
    pub width: u32,
    /// Original image height.
    pub height: u32,
    /// Data URL for displaying the source image in Studio.
    pub source_data_url: String,
    /// Extracted SVG markup.
    pub svg: String,
    /// Raw decoded output.
    pub raw_text: String,
    /// Optional SVG structural stats.
    pub stats: Option<SvgStats>,
    /// Optional performance telemetry.
    pub metrics: Option<TraceMetrics>,
    /// Output token count.
    pub output_tokens: usize,
    /// Decode speed.
    pub decode_tps: f64,
    /// SVG byte size.
    pub svg_bytes: usize,
    /// Creation timestamp.
    pub created_at: String,
}

/// Thread-safe SQLite store for Studio history.
#[derive(Debug)]
pub struct HistoryStore {
    conn: Mutex<Connection>,
}

impl HistoryStore {
    /// Opens or initializes the SQLite database at `path`.
    ///
    /// # Errors
    ///
    /// Returns an error if the parent directory or database cannot be created.
    pub fn open(path: &Path) -> anyhow::Result<Self> {
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        let conn = Connection::open(path)?;
        conn.execute_batch(
            "PRAGMA journal_mode = WAL;
             CREATE TABLE IF NOT EXISTS traces (
                id TEXT PRIMARY KEY,
                filename TEXT NOT NULL,
                width INTEGER NOT NULL,
                height INTEGER NOT NULL,
                source_data_url TEXT NOT NULL,
                svg TEXT NOT NULL,
                raw_text TEXT NOT NULL,
                stats_json TEXT,
                metrics_json TEXT,
                output_tokens INTEGER NOT NULL,
                decode_tps REAL NOT NULL,
                svg_bytes INTEGER NOT NULL,
                created_at TEXT NOT NULL DEFAULT (datetime('now'))
             );",
        )?;
        Ok(Self {
            conn: Mutex::new(conn),
        })
    }

    /// Default cache database path (`~/.cache/unlimited-svg/studio.db`).
    #[must_use]
    pub fn default_path() -> PathBuf {
        let home = std::env::var("HOME").unwrap_or_else(|_| ".".to_owned());
        PathBuf::from(home)
            .join(".cache")
            .join("unlimited-svg")
            .join("studio.db")
    }

    /// Persists a completed trace result, returning its generated UUID.
    ///
    /// # Errors
    ///
    /// Returns an error on SQLite or serialization failure.
    pub fn insert(
        &self,
        filename: &str,
        source_data_url: &str,
        result: &TraceResult,
    ) -> anyhow::Result<String> {
        let id = Uuid::new_v4().to_string();
        let svg = result.svg.as_deref().unwrap_or("");
        let stats_json = result
            .stats
            .as_ref()
            .map(serde_json::to_string)
            .transpose()?;
        let metrics_json = serde_json::to_string(&result.metrics)?;
        let conn = self
            .conn
            .lock()
            .map_err(|_| anyhow::anyhow!("history db lock poisoned"))?;
        conn.execute(
            "INSERT INTO traces
                (id, filename, width, height, source_data_url, svg, raw_text,
                 stats_json, metrics_json, output_tokens, decode_tps, svg_bytes)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12)",
            params![
                id,
                filename,
                result.input_dimensions.0,
                result.input_dimensions.1,
                source_data_url,
                svg,
                result.raw_text,
                stats_json,
                metrics_json,
                result.metrics.output_tokens as i64,
                result.metrics.decode_tokens_per_sec,
                svg.len() as i64,
            ],
        )?;
        Ok(id)
    }

    /// Lists up to 50 most recent trace summaries.
    ///
    /// # Errors
    ///
    /// Returns an error on SQLite query failure.
    pub fn list(&self) -> anyhow::Result<Vec<HistorySummary>> {
        let conn = self
            .conn
            .lock()
            .map_err(|_| anyhow::anyhow!("history db lock poisoned"))?;
        let mut stmt = conn.prepare(
            "SELECT id, filename, width, height, output_tokens, decode_tps, svg_bytes, created_at
             FROM traces ORDER BY rowid DESC LIMIT 50",
        )?;
        let rows = stmt.query_map([], |r| {
            Ok(HistorySummary {
                id: r.get(0)?,
                filename: r.get(1)?,
                width: r.get(2)?,
                height: r.get(3)?,
                output_tokens: r.get::<_, i64>(4)? as usize,
                decode_tps: r.get(5)?,
                svg_bytes: r.get::<_, i64>(6)? as usize,
                created_at: r.get(7)?,
            })
        })?;
        let mut out = Vec::new();
        for row in rows {
            out.push(row?);
        }
        Ok(out)
    }

    /// Loads one full trace entry by ID.
    ///
    /// # Errors
    ///
    /// Returns an error on SQLite failure.
    pub fn get(&self, id: &str) -> anyhow::Result<Option<HistoryDetail>> {
        let conn = self
            .conn
            .lock()
            .map_err(|_| anyhow::anyhow!("history db lock poisoned"))?;
        let mut stmt = conn.prepare(
            "SELECT id, filename, width, height, source_data_url, svg, raw_text,
                    stats_json, metrics_json, output_tokens, decode_tps, svg_bytes, created_at
             FROM traces WHERE id = ?1",
        )?;
        let mut rows = stmt.query(params![id])?;
        if let Some(r) = rows.next()? {
            let stats_json: Option<String> = r.get(7)?;
            let metrics_json: Option<String> = r.get(8)?;
            Ok(Some(HistoryDetail {
                id: r.get(0)?,
                filename: r.get(1)?,
                width: r.get(2)?,
                height: r.get(3)?,
                source_data_url: r.get(4)?,
                svg: r.get(5)?,
                raw_text: r.get(6)?,
                stats: stats_json.and_then(|s| serde_json::from_str(&s).ok()),
                metrics: metrics_json.and_then(|s| serde_json::from_str(&s).ok()),
                output_tokens: r.get::<_, i64>(9)? as usize,
                decode_tps: r.get(10)?,
                svg_bytes: r.get::<_, i64>(11)? as usize,
                created_at: r.get(12)?,
            }))
        } else {
            Ok(None)
        }
    }

    /// Deletes a trace entry by ID.
    ///
    /// # Errors
    ///
    /// Returns an error on SQLite failure.
    pub fn delete(&self, id: &str) -> anyhow::Result<bool> {
        let conn = self
            .conn
            .lock()
            .map_err(|_| anyhow::anyhow!("history db lock poisoned"))?;
        let changed = conn.execute("DELETE FROM traces WHERE id = ?1", params![id])?;
        Ok(changed > 0)
    }
}
