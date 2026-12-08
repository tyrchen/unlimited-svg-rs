//! Native Apple Metal 4 device, command queue, embedded AOT library, residency set, and
//! cached compute pipeline manager (`clade:DES-401`).

use std::{collections::HashMap, fmt, sync::RwLock};

use dispatch2::DispatchData;
use objc2::{rc::Retained, runtime::ProtocolObject};
use objc2_foundation::NSString;
use objc2_metal::{
    MTLAllocation, MTLCommandQueue, MTLComputePipelineState, MTLCreateSystemDefaultDevice,
    MTLDevice, MTLLibrary, MTLResidencySet, MTLResidencySetDescriptor,
};

use crate::{
    arena::ScratchArena,
    buffer::{MetalBuffer, StorageMode},
    encoder::CommandBatch,
    error::{MetalError, Result},
};

/// Embedded AOT-compiled Metal 4 shader library (`build.rs` -> `xcrun metal -std=metal4.0`).
const AOT_METALLIB_BYTES: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/unlimited_svg_metal4.metallib"));

/// Cached compute pipeline handle.
pub struct ComputePipeline {
    raw: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    max_threads_per_tg: usize,
    simd_width: usize,
}

impl fmt::Debug for ComputePipeline {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ComputePipeline")
            .field("max_threads_per_tg", &self.max_threads_per_tg)
            .field("simd_width", &self.simd_width)
            .finish()
    }
}

// SAFETY: `MTLComputePipelineState` is immutable after creation and thread-safe.
#[allow(unsafe_code)]
unsafe impl Send for ComputePipeline {}
#[allow(unsafe_code)]
unsafe impl Sync for ComputePipeline {}

impl ComputePipeline {
    /// Raw Objective-C pipeline state.
    #[must_use]
    pub fn raw(&self) -> &ProtocolObject<dyn MTLComputePipelineState> {
        &self.raw
    }

    /// Maximum threads per threadgroup supported by this pipeline.
    #[must_use]
    pub const fn max_threads_per_tg(&self) -> usize {
        self.max_threads_per_tg
    }

    /// Hardware SIMD width (32 on Apple Silicon).
    #[must_use]
    pub const fn simd_width(&self) -> usize {
        self.simd_width
    }
}

/// Native Metal 4 GPU residency set keeping model weight buffers permanently wired in the
/// command queue's GPU page tables.
pub struct MetalResidencySet {
    raw: Retained<ProtocolObject<dyn MTLResidencySet>>,
    queue: Retained<ProtocolObject<dyn MTLCommandQueue>>,
    allocated_bytes: u64,
    buffer_count: usize,
}

impl fmt::Debug for MetalResidencySet {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("MetalResidencySet")
            .field("buffer_count", &self.buffer_count)
            .field("allocated_mib", &(self.allocated_bytes / (1024 * 1024)))
            .finish()
    }
}

// SAFETY: `MTLResidencySet` and `MTLCommandQueue` are thread-safe Metal runtime objects.
#[allow(unsafe_code)]
unsafe impl Send for MetalResidencySet {}
#[allow(unsafe_code)]
unsafe impl Sync for MetalResidencySet {}

impl Drop for MetalResidencySet {
    fn drop(&mut self) {
        self.queue.removeResidencySet(&self.raw);
        self.raw.endResidency();
    }
}

impl MetalResidencySet {
    /// Total bytes wired by this residency set.
    #[must_use]
    pub const fn allocated_bytes(&self) -> u64 {
        self.allocated_bytes
    }

    /// Number of buffers registered in this residency set.
    #[must_use]
    pub const fn buffer_count(&self) -> usize {
        self.buffer_count
    }
}

/// Top-level native Metal 4 execution context owning the GPU device, command queue, embedded
/// AOT shader library, and compiled compute pipeline cache.
pub struct MetalContext {
    device: Retained<ProtocolObject<dyn MTLDevice>>,
    queue: Retained<ProtocolObject<dyn MTLCommandQueue>>,
    library: Retained<ProtocolObject<dyn MTLLibrary>>,
    device_name: String,
    pipelines: RwLock<HashMap<String, Retained<ProtocolObject<dyn MTLComputePipelineState>>>>,
}

impl fmt::Debug for MetalContext {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("MetalContext")
            .field("device_name", &self.device_name)
            .field("aot_metallib_kb", &(AOT_METALLIB_BYTES.len() / 1024))
            .finish()
    }
}

// SAFETY: `MTLDevice`, `MTLCommandQueue`, and `MTLLibrary` are thread-safe; `pipelines` uses
// RwLock.
#[allow(unsafe_code)]
unsafe impl Send for MetalContext {}
#[allow(unsafe_code)]
unsafe impl Sync for MetalContext {}

impl MetalContext {
    /// Initializes the system default Apple Silicon Metal device, command queue, and embedded AOT
    /// Metal 4 `.metallib` with zero runtime shader compilation.
    ///
    /// # Errors
    ///
    /// Returns [`MetalError`] if no Metal device is present or the embedded library fails to load.
    pub fn new() -> Result<Self> {
        let device = MTLCreateSystemDefaultDevice().ok_or(MetalError::NoDevice)?;
        let device_name = device.name().to_string();

        let queue = device
            .newCommandQueue()
            .ok_or_else(|| MetalError::CreationFailed("newCommandQueue returned nil".to_owned()))?;

        let data = DispatchData::from_bytes(AOT_METALLIB_BYTES);
        let library =
            device
                .newLibraryWithData_error(&data)
                .map_err(|err| MetalError::Pipeline {
                    name: "unlimited_svg_metal4.metallib".to_owned(),
                    reason: err.localizedDescription().to_string(),
                })?;

        tracing::info!(
            device = %device_name,
            metallib_kb = AOT_METALLIB_BYTES.len() / 1024,
            "initialized native Metal 4 AOT runtime for Unlimited-SVG"
        );

        Ok(Self {
            device,
            queue,
            library,
            device_name,
            pipelines: RwLock::new(HashMap::new()),
        })
    }

    /// Host GPU name (e.g. `"Apple M5 Pro"`).
    #[must_use]
    pub fn device_name(&self) -> &str {
        &self.device_name
    }

    /// Raw `MTLDevice` protocol object.
    #[must_use]
    pub fn device(&self) -> &ProtocolObject<dyn MTLDevice> {
        &self.device
    }

    /// Embedded AOT Metal 4 library size in bytes.
    #[must_use]
    pub const fn aot_metallib_bytes(&self) -> usize {
        AOT_METALLIB_BYTES.len()
    }

    /// Current GPU memory allocated by this Metal device in bytes.
    #[must_use]
    pub fn current_allocated_bytes(&self) -> usize {
        self.device.currentAllocatedSize()
    }

    /// Apple Silicon recommended maximum GPU working-set size in bytes.
    #[must_use]
    pub fn recommended_max_working_set_bytes(&self) -> u64 {
        self.device.recommendedMaxWorkingSetSize()
    }

    /// Allocates a [`MetalBuffer`] on this device.
    ///
    /// # Errors
    ///
    /// Propagates Metal allocation errors.
    pub fn alloc_buffer(&self, len_bytes: usize, mode: StorageMode) -> Result<MetalBuffer> {
        MetalBuffer::alloc(&self.device, len_bytes, mode)
    }

    /// Allocates a [`StorageMode::Shared`] buffer populated from `data`.
    ///
    /// # Errors
    ///
    /// Propagates Metal allocation errors.
    pub fn buffer_from_slice<T: Copy>(&self, data: &[T]) -> Result<MetalBuffer> {
        MetalBuffer::from_slice(&self.device, data)
    }

    /// Allocates a static 256-byte-aligned [`ScratchArena`].
    ///
    /// # Errors
    ///
    /// Propagates Metal allocation errors.
    pub fn alloc_arena(&self, capacity_bytes: usize, mode: StorageMode) -> Result<ScratchArena> {
        ScratchArena::new(&self.device, capacity_bytes, mode)
    }

    /// Opens a single-encoder serial [`CommandBatch`].
    ///
    /// # Errors
    ///
    /// Returns [`MetalError::CreationFailed`] on command buffer/encoder allocation failure.
    pub fn begin_batch(&self) -> Result<CommandBatch> {
        CommandBatch::new(&self.queue)
    }

    /// Opens a single-encoder concurrent [`CommandBatch`] with optional unretained references.
    ///
    /// # Errors
    ///
    /// Returns [`MetalError::CreationFailed`] on command buffer/encoder allocation failure.
    pub fn begin_concurrent_batch(&self, unretained: bool) -> Result<CommandBatch> {
        CommandBatch::with_options(&self.queue, true, unretained)
    }

    /// Looks up or compiles a named compute kernel from the embedded AOT metallib.
    ///
    /// # Errors
    ///
    /// Returns [`MetalError::Pipeline`] if the function does not exist or fails pipeline creation.
    pub fn pipeline(&self, name: &str) -> Result<ComputePipeline> {
        if let Ok(guard) = self.pipelines.read()
            && let Some(raw) = guard.get(name)
        {
            return Ok(ComputePipeline {
                max_threads_per_tg: raw.maxTotalThreadsPerThreadgroup(),
                simd_width: raw.threadExecutionWidth(),
                raw: raw.clone(),
            });
        }

        let ns_name = NSString::from_str(name);
        let func =
            self.library
                .newFunctionWithName(&ns_name)
                .ok_or_else(|| MetalError::Pipeline {
                    name: name.to_owned(),
                    reason: "kernel function not found in embedded AOT metallib".to_owned(),
                })?;
        let raw = self
            .device
            .newComputePipelineStateWithFunction_error(&func)
            .map_err(|err| MetalError::Pipeline {
                name: name.to_owned(),
                reason: err.localizedDescription().to_string(),
            })?;

        let max_threads_per_tg = raw.maxTotalThreadsPerThreadgroup();
        let simd_width = raw.threadExecutionWidth();

        if let Ok(mut guard) = self.pipelines.write() {
            guard.insert(name.to_owned(), raw.clone());
        }

        Ok(ComputePipeline {
            raw,
            max_threads_per_tg,
            simd_width,
        })
    }

    /// Creates an `MTLResidencySet` wiring all supplied buffers onto the command queue.
    ///
    /// # Errors
    ///
    /// Returns [`MetalError::CreationFailed`] if residency set creation fails.
    pub fn create_residency_set(&self, buffers: &[&MetalBuffer]) -> Result<MetalResidencySet> {
        let desc = MTLResidencySetDescriptor::new();
        // SAFETY: `buffers.len().max(1)` is a non-zero initial residency capacity hint.
        #[allow(unsafe_code)]
        unsafe {
            desc.setInitialCapacity(buffers.len().max(1));
        }
        let set = self
            .device
            .newResidencySetWithDescriptor_error(&desc)
            .map_err(|err| {
                MetalError::CreationFailed(format!(
                    "newResidencySetWithDescriptor failed: {}",
                    err.localizedDescription()
                ))
            })?;

        let mut seen = std::collections::HashSet::with_capacity(buffers.len());
        for buf in buffers {
            let ptr = std::ptr::from_ref(buf.raw()).cast::<()>();
            if seen.insert(ptr) {
                let alloc: &ProtocolObject<dyn MTLAllocation> = ProtocolObject::from_ref(buf.raw());
                set.addAllocation(alloc);
            }
        }
        set.commit();
        set.requestResidency();
        self.queue.addResidencySet(&set);

        Ok(MetalResidencySet {
            allocated_bytes: set.allocatedSize(),
            buffer_count: seen.len(),
            raw: set,
            queue: self.queue.clone(),
        })
    }
}
