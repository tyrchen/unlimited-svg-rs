//! Static 256-byte-aligned GPU scratchpad arena (`clade:DES-401`).
//!
//! Pre-allocates one contiguous [`MetalBuffer`] for intermediate activations so vision encoding,
//! prompt prefill, and autoregressive decode execute with zero dynamic GPU memory allocations.

use objc2::runtime::ProtocolObject;
use objc2_metal::MTLDevice;

use crate::{
    buffer::{BufferView, MetalBuffer, StorageMode},
    error::{MetalError, Result},
};

/// Hardware Metal buffer alignment for sub-allocations (256 bytes).
pub const ARENA_ALIGN: usize = 256;

/// Handle describing a pre-carved slot inside a [`ScratchArena`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ArenaSlot {
    /// Byte offset from the base of the backing [`MetalBuffer`].
    pub offset: usize,
    /// Logical byte size requested by the caller.
    pub len_bytes: usize,
}

/// Static GPU scratchpad arena backed by a single [`MetalBuffer`].
#[derive(Debug)]
pub struct ScratchArena {
    buf: MetalBuffer,
    cursor: usize,
    peak: usize,
}

impl ScratchArena {
    /// Allocates a new scratchpad arena of `capacity_bytes` (rounded up to [`ARENA_ALIGN`]).
    ///
    /// # Errors
    ///
    /// Propagates Metal allocation errors.
    pub fn new(
        device: &ProtocolObject<dyn MTLDevice>,
        capacity_bytes: usize,
        mode: StorageMode,
    ) -> Result<Self> {
        let cap = align_up(capacity_bytes.max(ARENA_ALIGN), ARENA_ALIGN);
        let buf = MetalBuffer::alloc(device, cap, mode)?;
        Ok(Self {
            buf,
            cursor: 0,
            peak: 0,
        })
    }

    /// Reserves a 256-byte-aligned slot of `len_bytes` from the arena.
    ///
    /// # Errors
    ///
    /// Returns [`MetalError::Allocation`] if the arena runs out of capacity.
    pub fn reserve(&mut self, len_bytes: usize) -> Result<ArenaSlot> {
        let start = align_up(self.cursor, ARENA_ALIGN);
        let aligned_len = align_up(len_bytes.max(16), ARENA_ALIGN);
        let end = start
            .checked_add(aligned_len)
            .ok_or_else(|| MetalError::Allocation("ScratchArena cursor overflow".to_owned()))?;
        if end > self.buf.len_bytes() {
            return Err(MetalError::Allocation(format!(
                "ScratchArena exhausted: requested {len_bytes}B at {start}, capacity {}B",
                self.buf.len_bytes()
            )));
        }
        self.cursor = end;
        if end > self.peak {
            self.peak = end;
        }
        Ok(ArenaSlot {
            offset: start,
            len_bytes,
        })
    }

    /// Saves the current bump cursor so non-overlapping phases can alias arena memory.
    #[must_use]
    pub const fn checkpoint(&self) -> usize {
        self.cursor
    }

    /// Rewinds the bump cursor to a prior [`Self::checkpoint`] mark while preserving `peak`.
    pub const fn rewind_to(&mut self, mark: usize) {
        self.cursor = mark;
    }

    /// Resets the bump cursor and peak watermark to zero.
    pub const fn reset(&mut self) {
        self.cursor = 0;
        self.peak = 0;
    }

    /// Peak bytes reserved across all phases.
    #[must_use]
    pub const fn peak_bytes(&self) -> usize {
        self.peak
    }

    /// Backing buffer total capacity in bytes.
    #[must_use]
    pub const fn capacity_bytes(&self) -> usize {
        self.buf.len_bytes()
    }

    /// Returns a [`BufferView`] referencing a previously reserved [`ArenaSlot`].
    ///
    /// # Errors
    ///
    /// Propagates bounds errors if the slot was not created from this arena.
    pub fn view(&self, slot: ArenaSlot) -> Result<BufferView<'_>> {
        self.buf.view_range(slot.offset, slot.len_bytes)
    }

    /// Reference to the underlying [`MetalBuffer`].
    #[must_use]
    pub const fn buffer(&self) -> &MetalBuffer {
        &self.buf
    }
}

const fn align_up(value: usize, align: usize) -> usize {
    let rem = value % align;
    if rem == 0 {
        value
    } else {
        value + (align - rem)
    }
}
