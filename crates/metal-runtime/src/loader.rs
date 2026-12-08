//! Direct-`pread` safetensors weight loader for `baidu/Unlimited-SVG` (`clade:DES-401`).
//!
//! Parses the JSON header without mapping or buffering the entire 6.67 GB file in heap RAM,
//! reads each tensor directly into a Metal buffer (and packs 64 routed MoE experts per layer into
//! single contiguous 3D buffers for zero-loop fused GPU execution).
#![allow(clippy::disallowed_methods, clippy::disallowed_types)]

use std::{
    collections::HashMap,
    fs::File,
    io::{Read, Seek, SeekFrom},
    os::unix::fs::FileExt,
    path::{Path, PathBuf},
};

use serde::Deserialize;

use crate::{
    buffer::{MetalBuffer, StorageMode},
    context::MetalContext,
    error::{MetalError, Result},
};

/// Parsed metadata for a single tensor in a `.safetensors` file.
#[derive(Debug, Clone)]
pub struct TensorInfo {
    /// Safetensors dtype string (e.g. `"BF16"`, `"F32"`).
    pub dtype: String,
    /// Tensor dimensions.
    pub shape: Vec<usize>,
    /// Absolute byte offset in the `.safetensors` file.
    pub file_offset: u64,
    /// Byte length of the raw tensor payload.
    pub byte_len: usize,
}

#[derive(Debug, Deserialize)]
struct RawTensorEntry {
    dtype: String,
    shape: Vec<usize>,
    data_offsets: [u64; 2],
}

/// Direct-`pread` reader for a `.safetensors` checkpoint file.
#[derive(Debug)]
pub struct SafetensorsReader {
    path: PathBuf,
    file: File,
    tensors: HashMap<String, TensorInfo>,
}

impl SafetensorsReader {
    /// Opens a `.safetensors` file and parses only its JSON header (ignores optional
    /// `__metadata__`).
    ///
    /// # Errors
    ///
    /// Returns [`MetalError::Io`] or [`MetalError::WeightLoad`] if header parsing fails.
    pub fn open(path: &Path) -> Result<Self> {
        let mut file = File::open(path)?;
        let mut len_buf = [0u8; 8];
        file.read_exact(&mut len_buf)?;
        let header_len = u64::from_le_bytes(len_buf);
        if header_len == 0 || header_len > 256 * 1024 * 1024 {
            return Err(MetalError::WeightLoad(format!(
                "invalid safetensors header length {header_len} in {}",
                path.display()
            )));
        }

        let mut header_bytes = vec![0u8; header_len as usize];
        file.read_exact(&mut header_bytes)?;
        let data_start = 8 + header_len;

        let raw_map: HashMap<String, serde_json::Value> = serde_json::from_slice(&header_bytes)
            .map_err(|e| MetalError::WeightLoad(format!("invalid safetensors JSON header: {e}")))?;

        let mut tensors = HashMap::with_capacity(raw_map.len());
        for (name, val) in raw_map {
            if name == "__metadata__" {
                continue;
            }
            let entry: RawTensorEntry = serde_json::from_value(val).map_err(|e| {
                MetalError::WeightLoad(format!("malformed tensor entry '{name}': {e}"))
            })?;
            let [start, end] = entry.data_offsets;
            if end < start {
                return Err(MetalError::WeightLoad(format!(
                    "negative byte span for tensor '{name}'"
                )));
            }
            tensors.insert(
                name,
                TensorInfo {
                    dtype: entry.dtype,
                    shape: entry.shape,
                    file_offset: data_start + start,
                    byte_len: (end - start) as usize,
                },
            );
        }

        // Reset cursor just in case; all payload reads use `read_exact_at` (`pread`).
        file.seek(SeekFrom::Start(0))?;

        Ok(Self {
            path: path.to_path_buf(),
            file,
            tensors,
        })
    }

    /// Path to the backing `.safetensors` file.
    #[must_use]
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Total number of tensors in this checkpoint.
    #[must_use]
    pub fn len(&self) -> usize {
        self.tensors.len()
    }

    /// Returns `true` if no tensors were parsed.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.tensors.is_empty()
    }

    /// Looks up metadata for a named tensor.
    ///
    /// # Errors
    ///
    /// Returns [`MetalError::WeightLoad`] if missing.
    pub fn info(&self, name: &str) -> Result<&TensorInfo> {
        self.tensors
            .get(name)
            .ok_or_else(|| MetalError::WeightLoad(format!("missing tensor '{name}'")))
    }

    /// Reads a tensor's raw bytes into a host `Vec<u8>`.
    ///
    /// # Errors
    ///
    /// Returns [`MetalError::WeightLoad`] or [`MetalError::Io`].
    pub fn read_raw_bytes(&self, name: &str) -> Result<(TensorInfo, Vec<u8>)> {
        let info = self.info(name)?.clone();
        let mut buf = vec![0u8; info.byte_len];
        self.file.read_exact_at(&mut buf, info.file_offset)?;
        Ok((info, buf))
    }

    /// Reads a `BF16` tensor into host `Vec<f32>` (used at load time for CPU pre-interpolation of
    /// fixed 2048x2048 vision positional embeddings).
    ///
    /// # Errors
    ///
    /// Returns [`MetalError::WeightLoad`] if dtype is not `BF16` or `F32`.
    pub fn read_f32(&self, name: &str) -> Result<(TensorInfo, Vec<f32>)> {
        let (info, raw) = self.read_raw_bytes(name)?;
        let out = match info.dtype.as_str() {
            "BF16" => raw
                .as_chunks::<2>()
                .0
                .iter()
                .map(|c| half::bf16::from_le_bytes(*c).to_f32())
                .collect(),
            "F32" => raw
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| f32::from_le_bytes(*c))
                .collect(),
            other => {
                return Err(MetalError::WeightLoad(format!(
                    "unsupported dtype '{other}' for read_f32 on '{name}'"
                )));
            }
        };
        Ok((info, out))
    }

    /// Directly `pread`s a `BF16` tensor straight into a `StorageMode::Shared` Metal GPU buffer.
    ///
    /// # Errors
    ///
    /// Returns [`MetalError`] if the tensor is missing, wrong dtype, or allocation fails.
    pub fn load_bf16_buffer(
        &self,
        ctx: &MetalContext,
        name: &str,
    ) -> Result<(TensorInfo, MetalBuffer)> {
        let info = self.info(name)?.clone();
        if info.dtype != "BF16" {
            return Err(MetalError::WeightLoad(format!(
                "expected BF16 for '{name}', found {}",
                info.dtype
            )));
        }
        let mut buf = ctx.alloc_buffer(info.byte_len, StorageMode::Shared)?;
        let dst = buf.as_mut_bytes()?;
        self.file
            .read_exact_at(&mut dst[..info.byte_len], info.file_offset)?;
        Ok((info, buf))
    }

    /// Directly `pread`s `count` per-expert tensors (e.g.
    /// `model.layers.1.mlp.experts.{e}.gate_proj.weight`) into ONE contiguous stacked
    /// `StorageMode::Shared` GPU buffer of shape `[count, rows, cols]`.
    ///
    /// # Errors
    ///
    /// Returns [`MetalError`] if any expert tensor is missing or mismatched in byte size.
    pub fn load_stacked_bf16_experts(
        &self,
        ctx: &MetalContext,
        names: &[String],
    ) -> Result<(Vec<usize>, MetalBuffer)> {
        if names.is_empty() {
            return Err(MetalError::WeightLoad(
                "empty expert tensor list".to_owned(),
            ));
        }
        let first = self.info(&names[0])?.clone();
        if first.dtype != "BF16" {
            return Err(MetalError::WeightLoad(format!(
                "expected BF16 for '{}', found {}",
                names[0], first.dtype
            )));
        }
        let elem_bytes = first.byte_len;
        let total_bytes = elem_bytes * names.len();
        let mut buf = ctx.alloc_buffer(total_bytes, StorageMode::Shared)?;
        let dst = buf.as_mut_bytes()?;

        for (idx, name) in names.iter().enumerate() {
            let info = self.info(name)?;
            if info.byte_len != elem_bytes || info.dtype != "BF16" {
                return Err(MetalError::WeightLoad(format!(
                    "expert tensor '{name}' shape/dtype mismatch (expected {}B BF16)",
                    elem_bytes
                )));
            }
            let off = idx * elem_bytes;
            self.file
                .read_exact_at(&mut dst[off..off + elem_bytes], info.file_offset)?;
        }

        let mut stacked_shape = Vec::with_capacity(first.shape.len() + 1);
        stacked_shape.push(names.len());
        stacked_shape.extend_from_slice(&first.shape);
        Ok((stacked_shape, buf))
    }
}
