//! Managed Apple Metal GPU buffers (`Shared` / `Private` / `PrivateUntracked`)
//! and lightweight zero-allocation [`BufferView`] slices (`clade:DES-401`).

use std::{fmt, marker::PhantomData};

use objc2::{rc::Retained, runtime::ProtocolObject};
use objc2_metal::{MTLBuffer, MTLDevice, MTLResourceOptions};

use crate::error::{MetalError, Result};

/// Storage placement for a [`MetalBuffer`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StorageMode {
    /// Unified CPU+GPU shared memory (zero-copy host read/write on Apple Silicon).
    Shared,
    /// GPU-private memory (highest hardware compression & bandwidth for weights / KV cache).
    Private,
    /// GPU-private memory with `HazardTrackingModeUntracked` for concurrent encoders with
    /// explicit buffer memory barriers.
    PrivateUntracked,
}

impl StorageMode {
    const fn to_mtl_options(self) -> MTLResourceOptions {
        match self {
            Self::Shared => MTLResourceOptions::StorageModeShared,
            Self::Private => MTLResourceOptions::StorageModePrivate,
            Self::PrivateUntracked => MTLResourceOptions::StorageModePrivate
                .union(MTLResourceOptions::HazardTrackingModeUntracked),
        }
    }
}

/// Owned Metal GPU memory buffer (or zero-copy sub-slice sharing the same underlying `MTLBuffer`).
pub struct MetalBuffer {
    raw: Retained<ProtocolObject<dyn MTLBuffer>>,
    base_offset: usize,
    len_bytes: usize,
    mode: StorageMode,
}

impl fmt::Debug for MetalBuffer {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("MetalBuffer")
            .field("base_offset", &self.base_offset)
            .field("len_bytes", &self.len_bytes)
            .field("mode", &self.mode)
            .finish()
    }
}

// SAFETY: `MTLBuffer` on Apple Silicon is thread-safe for concurrent GPU reads; mutable host
// slices require `&mut self`.
#[allow(unsafe_code)]
unsafe impl Send for MetalBuffer {}
#[allow(unsafe_code)]
unsafe impl Sync for MetalBuffer {}

impl MetalBuffer {
    /// Allocates a Metal GPU buffer of `len_bytes` (minimum 16 bytes for Metal alignment).
    ///
    /// # Errors
    ///
    /// Returns [`MetalError::Allocation`] if Metal refuses the allocation.
    pub fn alloc(
        device: &ProtocolObject<dyn MTLDevice>,
        len_bytes: usize,
        mode: StorageMode,
    ) -> Result<Self> {
        let alloc_len = len_bytes.max(16);
        let raw = device
            .newBufferWithLength_options(alloc_len, mode.to_mtl_options())
            .ok_or_else(|| {
                MetalError::Allocation(format!("failed to allocate {alloc_len} bytes ({mode:?})"))
            })?;
        Ok(Self {
            raw,
            base_offset: 0,
            len_bytes,
            mode,
        })
    }

    /// Allocates a [`StorageMode::Shared`] GPU buffer initialized from a host typed slice.
    ///
    /// # Errors
    ///
    /// Returns [`MetalError::Allocation`] if Metal refuses the allocation.
    pub fn from_slice<T: Copy>(device: &ProtocolObject<dyn MTLDevice>, data: &[T]) -> Result<Self> {
        let len_bytes = std::mem::size_of_val(data);
        let mut buf = Self::alloc(device, len_bytes, StorageMode::Shared)?;
        if len_bytes > 0 {
            let dst = buf.as_mut_bytes()?;
            // SAFETY: `T: Copy` has valid initialized bytes for `len_bytes`; `dst` is a distinct
            // newly allocated shared Metal buffer of size >= `len_bytes`.
            #[allow(unsafe_code)]
            unsafe {
                std::ptr::copy_nonoverlapping(
                    data.as_ptr().cast::<u8>(),
                    dst.as_mut_ptr(),
                    len_bytes,
                );
            }
        }
        Ok(buf)
    }

    /// Returns a zero-copy owned sub-slice sharing the same underlying `MTLBuffer`.
    ///
    /// # Errors
    ///
    /// Returns [`MetalError::InvalidArgs`] if the range exceeds `self.len_bytes`.
    pub fn slice_owned(&self, rel_offset: usize, len_bytes: usize) -> Result<Self> {
        if rel_offset
            .checked_add(len_bytes)
            .is_none_or(|end| end > self.len_bytes)
        {
            return Err(MetalError::InvalidArgs {
                kernel: "MetalBuffer::slice_owned",
                reason: format!(
                    "slice [{rel_offset}..+{len_bytes}] out of bounds for buffer of {} bytes",
                    self.len_bytes
                ),
            });
        }
        Ok(Self {
            raw: self.raw.clone(),
            base_offset: self.base_offset + rel_offset,
            len_bytes,
            mode: self.mode,
        })
    }

    /// Base byte offset inside the underlying `MTLBuffer`.
    #[must_use]
    pub const fn base_offset(&self) -> usize {
        self.base_offset
    }

    /// Logical length in bytes.
    #[must_use]
    pub const fn len_bytes(&self) -> usize {
        self.len_bytes
    }

    /// Storage mode.
    #[must_use]
    pub const fn mode(&self) -> StorageMode {
        self.mode
    }

    /// Raw Objective-C `MTLBuffer` protocol reference.
    #[must_use]
    pub fn raw(&self) -> &ProtocolObject<dyn MTLBuffer> {
        &self.raw
    }

    /// Returns a full-buffer [`BufferView`].
    #[must_use]
    pub fn view(&self) -> BufferView<'_> {
        BufferView {
            raw: &self.raw,
            offset: self.base_offset,
            len_bytes: self.len_bytes,
            _marker: PhantomData,
        }
    }

    /// Returns a bounds-checked sub-range [`BufferView`].
    ///
    /// # Errors
    ///
    /// Returns [`MetalError::InvalidArgs`] if out of bounds.
    pub fn view_range(&self, rel_offset: usize, len_bytes: usize) -> Result<BufferView<'_>> {
        if rel_offset
            .checked_add(len_bytes)
            .is_none_or(|end| end > self.len_bytes)
        {
            return Err(MetalError::InvalidArgs {
                kernel: "MetalBuffer::view_range",
                reason: format!(
                    "view [{rel_offset}..+{len_bytes}] out of bounds for buffer of {} bytes",
                    self.len_bytes
                ),
            });
        }
        Ok(BufferView {
            raw: &self.raw,
            offset: self.base_offset + rel_offset,
            len_bytes,
            _marker: PhantomData,
        })
    }

    /// Returns a host read-only byte slice for [`StorageMode::Shared`] buffers.
    ///
    /// # Errors
    ///
    /// Returns [`MetalError::InvalidArgs`] if this buffer is GPU-private.
    pub fn as_bytes(&self) -> Result<&[u8]> {
        if self.mode != StorageMode::Shared {
            return Err(MetalError::InvalidArgs {
                kernel: "MetalBuffer::as_bytes",
                reason: "cannot read host bytes from a Private MetalBuffer".to_owned(),
            });
        }
        let ptr = self.raw.contents().as_ptr().cast::<u8>();
        // SAFETY: `StorageModeShared` buffers expose valid CPU-accessible memory of at least
        // `base_offset + len_bytes`.
        #[allow(unsafe_code)]
        Ok(unsafe { std::slice::from_raw_parts(ptr.add(self.base_offset), self.len_bytes) })
    }

    /// Returns a host mutable byte slice for [`StorageMode::Shared`] buffers.
    ///
    /// # Errors
    ///
    /// Returns [`MetalError::InvalidArgs`] if this buffer is GPU-private.
    pub fn as_mut_bytes(&mut self) -> Result<&mut [u8]> {
        if self.mode != StorageMode::Shared {
            return Err(MetalError::InvalidArgs {
                kernel: "MetalBuffer::as_mut_bytes",
                reason: "cannot write host bytes to a Private MetalBuffer".to_owned(),
            });
        }
        let ptr = self.raw.contents().as_ptr().cast::<u8>();
        // SAFETY: `&mut self` guarantees exclusive host access to this shared Metal buffer.
        #[allow(unsafe_code)]
        Ok(unsafe { std::slice::from_raw_parts_mut(ptr.add(self.base_offset), self.len_bytes) })
    }

    /// Copies typed values from a shared GPU buffer into a host `Vec<T>`.
    ///
    /// # Errors
    ///
    /// Returns [`MetalError::InvalidArgs`] if the buffer is private or too small.
    pub fn read_vec<T: Copy + Default>(&self, count: usize) -> Result<Vec<T>> {
        let bytes = self.as_bytes()?;
        let need = count * std::mem::size_of::<T>();
        if bytes.len() < need {
            return Err(MetalError::InvalidArgs {
                kernel: "MetalBuffer::read_vec",
                reason: format!("buffer has {}B, need {need}B", bytes.len()),
            });
        }
        let mut out = vec![T::default(); count];
        if need > 0 {
            // SAFETY: `T: Copy`, source and destination do not overlap and are valid for `need`.
            #[allow(unsafe_code)]
            unsafe {
                std::ptr::copy_nonoverlapping(bytes.as_ptr(), out.as_mut_ptr().cast::<u8>(), need);
            }
        }
        Ok(out)
    }

    /// Writes a typed slice into the start of a shared GPU buffer.
    ///
    /// # Errors
    ///
    /// Returns [`MetalError::InvalidArgs`] if the buffer is private or too small.
    pub fn write_slice<T: Copy>(&mut self, data: &[T]) -> Result<()> {
        let need = std::mem::size_of_val(data);
        let dst = self.as_mut_bytes()?;
        if dst.len() < need {
            return Err(MetalError::InvalidArgs {
                kernel: "MetalBuffer::write_slice",
                reason: format!("buffer has {}B, need {need}B", dst.len()),
            });
        }
        if need > 0 {
            // SAFETY: `T: Copy`, non-overlapping regions of size `need`.
            #[allow(unsafe_code)]
            unsafe {
                std::ptr::copy_nonoverlapping(data.as_ptr().cast::<u8>(), dst.as_mut_ptr(), need);
            }
        }
        Ok(())
    }
}

/// Zero-allocation borrowed slice of a [`MetalBuffer`] for shader argument binding.
#[derive(Clone, Copy)]
pub struct BufferView<'a> {
    raw: &'a ProtocolObject<dyn MTLBuffer>,
    offset: usize,
    len_bytes: usize,
    _marker: PhantomData<&'a ()>,
}

impl fmt::Debug for BufferView<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("BufferView")
            .field("offset", &self.offset)
            .field("len_bytes", &self.len_bytes)
            .finish()
    }
}

impl<'a> BufferView<'a> {
    /// Raw `MTLBuffer` reference.
    #[must_use]
    pub const fn raw(&self) -> &'a ProtocolObject<dyn MTLBuffer> {
        self.raw
    }

    /// Byte offset inside `raw`.
    #[must_use]
    pub const fn offset(&self) -> usize {
        self.offset
    }

    /// Logical slice byte length.
    #[must_use]
    pub const fn len_bytes(&self) -> usize {
        self.len_bytes
    }

    /// Sub-slices this view with bounds checking.
    ///
    /// # Errors
    ///
    /// Returns [`MetalError::InvalidArgs`] if out of bounds.
    pub fn subview(&self, rel_offset: usize, len_bytes: usize) -> Result<Self> {
        if rel_offset
            .checked_add(len_bytes)
            .is_none_or(|end| end > self.len_bytes)
        {
            return Err(MetalError::InvalidArgs {
                kernel: "BufferView::subview",
                reason: format!(
                    "subview [{rel_offset}..+{len_bytes}] out of bounds for view of {} bytes",
                    self.len_bytes
                ),
            });
        }
        Ok(Self {
            raw: self.raw,
            offset: self.offset + rel_offset,
            len_bytes,
            _marker: PhantomData,
        })
    }
}
