//! Single-encoder Metal command batch recorder (`clade:DES-401`).
//!
//! Encodes an entire sequence of GPU dispatches (e.g., all 12 MoE decoder layers + `lm_head` +
//! `argmax`) into a single `MTLCommandBuffer` + single `MTLComputeCommandEncoder`.

use std::{fmt, ptr::NonNull};

use objc2::{
    rc::{Retained, autoreleasepool},
    runtime::ProtocolObject,
};
use objc2_metal::{
    MTLBarrierScope, MTLCommandBuffer, MTLCommandBufferStatus, MTLCommandEncoder, MTLCommandQueue,
    MTLComputeCommandEncoder, MTLComputePipelineState, MTLDispatchType, MTLSize,
};

use crate::{
    buffer::BufferView,
    context::ComputePipeline,
    error::{MetalError, Result},
};

/// One in-flight `MTLCommandBuffer` paired with an open `MTLComputeCommandEncoder`.
pub struct CommandBatch {
    cmd_buf: Retained<ProtocolObject<dyn MTLCommandBuffer>>,
    encoder: Option<Retained<ProtocolObject<dyn MTLComputeCommandEncoder>>>,
    concurrent: bool,
    last_pipeline: Option<*const ProtocolObject<dyn MTLComputePipelineState>>,
    dispatch_count: usize,
    dispatches_since_barrier: usize,
}

impl fmt::Debug for CommandBatch {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CommandBatch")
            .field("concurrent", &self.concurrent)
            .field("dispatch_count", &self.dispatch_count)
            .field("open", &self.encoder.is_some())
            .finish()
    }
}

impl CommandBatch {
    pub(crate) fn new(queue: &ProtocolObject<dyn MTLCommandQueue>) -> Result<Self> {
        Self::with_options(queue, false, false)
    }

    pub(crate) fn with_options(
        queue: &ProtocolObject<dyn MTLCommandQueue>,
        concurrent: bool,
        unretained: bool,
    ) -> Result<Self> {
        autoreleasepool(|_| {
            let cmd_buf = if unretained {
                queue.commandBufferWithUnretainedReferences()
            } else {
                queue.commandBuffer()
            }
            .ok_or_else(|| MetalError::CreationFailed("commandBuffer returned nil".to_owned()))?;
            let encoder = if concurrent {
                cmd_buf.computeCommandEncoderWithDispatchType(MTLDispatchType::Concurrent)
            } else {
                cmd_buf.computeCommandEncoder()
            }
            .ok_or_else(|| {
                MetalError::CreationFailed("computeCommandEncoder returned nil".to_owned())
            })?;
            Ok(Self {
                cmd_buf,
                encoder: Some(encoder),
                concurrent,
                last_pipeline: None,
                dispatch_count: 0,
                dispatches_since_barrier: 0,
            })
        })
    }

    fn enc(&self) -> Result<&ProtocolObject<dyn MTLComputeCommandEncoder>> {
        self.encoder
            .as_deref()
            .ok_or_else(|| MetalError::Execution("compute encoder already ended".to_owned()))
    }

    /// Inserts an explicit GPU buffer memory barrier when in concurrent dispatch mode.
    ///
    /// # Errors
    ///
    /// Returns [`MetalError::Execution`] if the encoder has already been ended.
    pub fn barrier(&mut self) -> Result<()> {
        if self.concurrent && self.dispatches_since_barrier > 0 {
            self.enc()?.memoryBarrierWithScope(MTLBarrierScope::Buffers);
            self.dispatches_since_barrier = 0;
        }
        Ok(())
    }

    /// Sets the active compute pipeline state (deduplicating consecutive identical pipelines).
    ///
    /// # Errors
    ///
    /// Returns [`MetalError::Execution`] if the encoder has already been ended.
    pub fn set_pipeline(&mut self, pipeline: &ComputePipeline) -> Result<()> {
        let ptr: *const ProtocolObject<dyn MTLComputePipelineState> = pipeline.raw();
        if self.last_pipeline == Some(ptr) {
            return Ok(());
        }
        self.enc()?.setComputePipelineState(pipeline.raw());
        self.last_pipeline = Some(ptr);
        Ok(())
    }

    /// Binds a [`BufferView`] at shader argument index `index`.
    ///
    /// # Errors
    ///
    /// Returns [`MetalError::Execution`] if the encoder has already been ended.
    pub fn set_buffer(&mut self, index: usize, view: BufferView<'_>) -> Result<()> {
        let enc = self.enc()?;
        // SAFETY: `view.raw()` is a live `MTLBuffer` and `view.offset()` is bounds-checked.
        #[allow(unsafe_code)]
        unsafe {
            enc.setBuffer_offset_atIndex(Some(view.raw()), view.offset(), index);
        }
        Ok(())
    }

    /// Copies a small `Copy` uniform struct (`<= 4 KiB`) inline into the command stream.
    ///
    /// # Errors
    ///
    /// Returns [`MetalError::InvalidArgs`] if `size_of::<T>() > 4096`.
    pub fn set_bytes<T: Copy>(&mut self, index: usize, value: &T) -> Result<()> {
        let len = std::mem::size_of::<T>();
        if len > 4096 {
            return Err(MetalError::InvalidArgs {
                kernel: "CommandBatch::set_bytes",
                reason: format!("inline constant struct {len}B exceeds 4096B Metal limit"),
            });
        }
        let enc = self.enc()?;
        let ptr = NonNull::from(value).cast::<std::ffi::c_void>();
        // SAFETY: `value` is a live `Copy` reference; Metal copies the bytes inline.
        #[allow(unsafe_code)]
        unsafe {
            enc.setBytes_length_atIndex(ptr, len, index);
        }
        Ok(())
    }

    /// Dispatches a non-uniform thread grid `grid` with threadgroup dimensions `tg`.
    ///
    /// # Errors
    ///
    /// Returns [`MetalError::Execution`] if the encoder has already been ended.
    pub fn dispatch_threads(
        &mut self,
        grid: (usize, usize, usize),
        tg: (usize, usize, usize),
    ) -> Result<()> {
        self.enc()?.dispatchThreads_threadsPerThreadgroup(
            MTLSize {
                width: grid.0,
                height: grid.1,
                depth: grid.2,
            },
            MTLSize {
                width: tg.0,
                height: tg.1,
                depth: tg.2,
            },
        );
        self.dispatch_count += 1;
        self.dispatches_since_barrier += 1;
        Ok(())
    }

    /// Dispatches `tgs` threadgroups each containing `tg` threads.
    ///
    /// # Errors
    ///
    /// Returns [`MetalError::Execution`] if the encoder has already been ended.
    pub fn dispatch_threadgroups(
        &mut self,
        tgs: (usize, usize, usize),
        tg: (usize, usize, usize),
    ) -> Result<()> {
        self.enc()?.dispatchThreadgroups_threadsPerThreadgroup(
            MTLSize {
                width: tgs.0,
                height: tgs.1,
                depth: tgs.2,
            },
            MTLSize {
                width: tg.0,
                height: tg.1,
                depth: tg.2,
            },
        );
        self.dispatch_count += 1;
        self.dispatches_since_barrier += 1;
        Ok(())
    }

    /// Number of compute dispatches recorded in this batch so far.
    #[must_use]
    pub const fn dispatch_count(&self) -> usize {
        self.dispatch_count
    }

    /// Ends encoding, commits the command buffer, and waits synchronously for GPU completion.
    ///
    /// # Errors
    ///
    /// Returns [`MetalError::Execution`] if the GPU reported a command buffer error.
    pub fn commit_and_wait(mut self) -> Result<()> {
        if let Some(enc) = self.encoder.take() {
            enc.endEncoding();
        }
        self.cmd_buf.commit();
        self.cmd_buf.waitUntilCompleted();
        if self.cmd_buf.status() == MTLCommandBufferStatus::Error {
            let reason = self.cmd_buf.error().map_or_else(
                || "unknown Metal GPU error".to_owned(),
                |e| e.localizedDescription().to_string(),
            );
            return Err(MetalError::Execution(reason));
        }
        Ok(())
    }
}
