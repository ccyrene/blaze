//! Tensor type - owns data on the heap as raw bytes

use crate::{DType, Error, Result};
use serde::{Deserialize, Serialize};

/// Shape + dtype metadata (no data)
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TensorMeta {
    pub shape: Vec<usize>,
    pub dtype: DType,
}

impl TensorMeta {
    pub fn new(shape: Vec<usize>, dtype: DType) -> Self {
        Self { shape, dtype }
    }

    pub fn numel(&self) -> usize {
        self.shape.iter().product()
    }

    pub fn size_in_bytes(&self) -> usize {
        self.numel() * self.dtype.size_in_bytes()
    }

    pub fn validate(&self) -> Result<()> {
        for &d in &self.shape {
            if d == 0 {
                return Err(Error::InvalidShape("dimension cannot be zero".to_string()));
            }
        }
        Ok(())
    }

    pub fn reshape(&self, new_shape: Vec<usize>) -> Result<TensorMeta> {
        let new_numel: usize = new_shape.iter().product();
        if new_numel != self.numel() {
            return Err(Error::InvalidShape(format!(
                "cannot reshape {} elements into shape {:?}",
                self.numel(),
                new_shape
            )));
        }
        Ok(TensorMeta::new(new_shape, self.dtype))
    }
}

/// A convenient type alias for dynamic tensor shapes
pub type TensorShape = Vec<usize>;

/// Tensor that owns its data as raw bytes
///
/// This is the "interchange" tensor used in Graph.constants and executor I/O.
/// Actual computation uses CpuTensor (ndarray-backed) in the runtime.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Tensor {
    meta: TensorMeta,
    data: Vec<u8>,
    // Optional human-readable name
    name: Option<String>,
}

impl Tensor {
    /// Create a zero-filled tensor
    pub fn zeros(shape: Vec<usize>, dtype: DType) -> Result<Self> {
        let meta = TensorMeta::new(shape, dtype);
        meta.validate()?;
        let data = vec![0u8; meta.size_in_bytes()];
        Ok(Self { meta, data, name: None })
    }

    /// Create from raw bytes (copies)
    pub fn from_raw_bytes(shape: Vec<usize>, dtype: DType, bytes: &[u8]) -> Result<Self> {
        let meta = TensorMeta::new(shape, dtype);
        meta.validate()?;
        let expected = meta.size_in_bytes();
        if bytes.len() != expected {
            return Err(Error::InvalidShape(format!(
                "expected {} bytes for shape {:?} dtype {:?}, got {}",
                expected, meta.shape, meta.dtype, bytes.len()
            )));
        }
        Ok(Self { meta, data: bytes.to_vec(), name: None })
    }

    /// Create from f32 slice
    pub fn from_f32_slice(shape: Vec<usize>, values: &[f32]) -> Result<Self> {
        let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
        Self::from_raw_bytes(shape, DType::F32, &bytes)
    }

    pub fn shape(&self) -> &[usize] {
        &self.meta.shape
    }

    pub fn dtype(&self) -> DType {
        self.meta.dtype
    }

    pub fn meta(&self) -> &TensorMeta {
        &self.meta
    }

    pub fn numel(&self) -> usize {
        self.meta.numel()
    }

    pub fn to_raw_bytes(&self) -> Vec<u8> {
        self.data.clone()
    }

    pub fn as_bytes(&self) -> &[u8] {
        &self.data
    }

    /// Interpret as f32 slice (returns error if dtype != F32)
    pub fn to_f32(&self) -> Result<Vec<f32>> {
        if self.meta.dtype != DType::F32 {
            return Err(Error::InvalidDType {
                expected: DType::F32,
                actual: self.meta.dtype,
            });
        }
        let values: Vec<f32> = self.data
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
            .collect();
        Ok(values)
    }

    pub fn name(&self) -> Option<&str> {
        self.name.as_deref()
    }

    pub fn set_name(&mut self, name: impl Into<String>) {
        self.name = Some(name.into());
    }
}
