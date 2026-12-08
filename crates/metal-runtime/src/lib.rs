//! Zero-MLX native Apple Metal 4 AOT runtime for `unlimited-svg-rs` (`clade:DES-401`).
//!
//! This crate isolates all `objc2-metal` FFI calls behind a safe, bounds-checked API. All
//! higher-level crates (`unlimited-svg`, `unlimited-svg-server`, `unlimited-svg-cli`) enforce
//! `#![forbid(unsafe_code)]`.

pub mod arena;
pub mod buffer;
pub mod context;
pub mod encoder;
pub mod error;
pub mod loader;
pub mod ops;
pub mod quant;

pub use arena::{ARENA_ALIGN, ArenaSlot, ScratchArena};
pub use buffer::{BufferView, MetalBuffer, StorageMode};
pub use context::{ComputePipeline, MetalContext, MetalResidencySet};
pub use encoder::CommandBatch;
pub use error::{MetalError, Result};
pub use loader::{SafetensorsReader, TensorInfo};
pub use quant::{QUANT_GROUP_SIZE, WeightMatrix};
