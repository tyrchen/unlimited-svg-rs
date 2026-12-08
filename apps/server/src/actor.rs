//! Dedicated GPU inference Actor isolating [`unlimited_svg::SvgEngine`] on one OS thread
//! (`clade:DES-401`, `AGENTS.md` Actor discipline).

use std::sync::{
    Arc,
    atomic::{AtomicBool, Ordering},
};

use flume::{Receiver, Sender};
use tokio::sync::{mpsc, oneshot};
use unlimited_svg::{EngineDiagnostics, SvgEngine};
use unlimited_svg_core::{StreamEvent, TraceOptions, TraceResult};

/// Message submitted to the GPU inference actor.
enum ActorMsg {
    TraceSync {
        image_bytes: Vec<u8>,
        options: TraceOptions,
        reply: oneshot::Sender<Result<TraceResult, String>>,
    },
    TraceStream {
        image_bytes: Vec<u8>,
        options: TraceOptions,
        tx: mpsc::UnboundedSender<Result<StreamEvent, String>>,
        cancelled: Arc<AtomicBool>,
    },
    Shutdown,
}

/// Cloneable handle for submitting tracing jobs to the background GPU Actor.
#[derive(Debug, Clone)]
pub struct EngineActor {
    tx: Sender<ActorMsg>,
    diagnostics: EngineDiagnostics,
}

impl EngineActor {
    /// Spawns a dedicated OS thread owning `engine` and returns a thread-safe [`EngineActor`]
    /// handle.
    ///
    /// # Errors
    ///
    /// Returns an error if the OS thread cannot be spawned.
    pub fn spawn(mut engine: SvgEngine) -> anyhow::Result<Self> {
        let diagnostics = engine.diagnostics();
        let (tx, rx): (Sender<ActorMsg>, Receiver<ActorMsg>) = flume::bounded(16);

        std::thread::Builder::new()
            .name("unlimited-svg-gpu-actor".to_owned())
            .spawn(move || {
                while let Ok(msg) = rx.recv() {
                    match msg {
                        ActorMsg::TraceSync {
                            image_bytes,
                            options,
                            reply,
                        } => {
                            let res = engine
                                .trace_bytes(&image_bytes, &options)
                                .map_err(|e| e.to_string());
                            let _ = reply.send(res);
                        }
                        ActorMsg::TraceStream {
                            image_bytes,
                            options,
                            tx,
                            cancelled,
                        } => {
                            let res = engine.trace_stream(&image_bytes, &options, |evt| {
                                if cancelled.load(Ordering::Relaxed) || tx.is_closed() {
                                    return false;
                                }
                                tx.send(Ok(evt)).is_ok()
                            });
                            if let Err(err) = res {
                                let _ = tx.send(Err(err.to_string()));
                            }
                        }
                        ActorMsg::Shutdown => break,
                    }
                }
            })?;

        Ok(Self { tx, diagnostics })
    }

    /// Cached engine startup diagnostics.
    #[must_use]
    pub const fn diagnostics(&self) -> &EngineDiagnostics {
        &self.diagnostics
    }

    /// Runs a single synchronous trace request on the GPU actor.
    ///
    /// # Errors
    ///
    /// Returns an error string if the actor shut down or inference failed.
    pub async fn trace_sync(
        &self,
        image_bytes: Vec<u8>,
        options: TraceOptions,
    ) -> Result<TraceResult, String> {
        let (reply_tx, reply_rx) = oneshot::channel();
        self.tx
            .send_async(ActorMsg::TraceSync {
                image_bytes,
                options,
                reply: reply_tx,
            })
            .await
            .map_err(|e| format!("engine actor unavailable: {e}"))?;
        reply_rx
            .await
            .map_err(|e| format!("engine actor dropped response: {e}"))?
    }

    /// Starts a streaming trace job, returning an event receiver and cancellation flag.
    ///
    /// # Errors
    ///
    /// Returns an error if the actor channel is closed.
    pub async fn trace_stream(
        &self,
        image_bytes: Vec<u8>,
        options: TraceOptions,
    ) -> Result<
        (
            mpsc::UnboundedReceiver<Result<StreamEvent, String>>,
            Arc<AtomicBool>,
        ),
        String,
    > {
        let (ev_tx, ev_rx) = mpsc::unbounded_channel();
        let cancelled = Arc::new(AtomicBool::new(false));
        self.tx
            .send_async(ActorMsg::TraceStream {
                image_bytes,
                options,
                tx: ev_tx,
                cancelled: Arc::clone(&cancelled),
            })
            .await
            .map_err(|e| format!("engine actor unavailable: {e}"))?;
        Ok((ev_rx, cancelled))
    }

    /// Requests clean shutdown of the GPU actor thread.
    pub fn shutdown(&self) {
        let _ = self.tx.try_send(ActorMsg::Shutdown);
    }
}
