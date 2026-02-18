
```path/to/home/rungrod/blaze/crates/blaze-core/src/tensor.rs//! Tensor Type Definitions
//!
//! This module provides the core tensor types and metadata structures used throughout
//! the Blaze framework. Tensors are the fundamental data structure for neural network
//! computations, representing multi-dimensional arrays with specific data types.

use std::fmt;
use std::ops::Deref;
use ndarray::{ArrayD, IxDyn, Shape, StrideShape};

use crate::dtype::DType;
use crate::Error;

/// Represents the shape of a tensor as a vector of dimensions
pub type TensorShape = Vec<usize>;

/// Metadata describing a tensor without its data
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct TensorMeta {
    /// The shape of the tensor
    pub shape: TensorShape,
    /// The data type of the tensor
    pub dtype: DType,
    /// Optional name for the tensor (useful for graph inputs/outputs)
    pub name: Option<String>,
}

impl TensorMeta {
    /// Creates a new tensor metadata
    pub fn new(shape: TensorShape, dtype: DType) -> Self {
        Self {
            shape,
            dtype,
            name: None,
        }
    }

    /// Creates a new tensor metadata with a name
    pub fn with_name(shape: TensorShape, dtype: DType, name: impl Into<String>) -> Self {
        Self {
            shape,
            dtype,
            name: Some(name.into()),
        }
    }

    /// Returns the number of dimensions (rank) of the tensor
    #[inline]
    pub fn rank(&self) -> usize {
        self.shape.len()
    }

    /// Returns the total number of elements in the tensor
    #[inline]
    pub fn num_elements(&self) -> usize {
        self.shape.iter().product()
    }

    /// Returns the size in bytes of the tensor data
    #[inline]
    pub fn size_in_bytes(&self) -> usize {
        self.num_elements() * self.dtype.size_in_bytes()
    }

    /// Returns true if the tensor is a scalar (rank 0)
    #[inline]
    pub fn is_scalar(&self) -> bool {
        self.rank() == 0
    }

    /// Returns true if the tensor is a 1D vector
    #[inline]
    pub fn is_vector(&self) -> bool {
        self.rank() == 1
    }

    /// Returns true if the tensor is 2D (matrix)
    #[inline]
    pub fn is_matrix(&self) -> bool {
        self.rank() == 2
    }

    /// Validates that the shape is valid (no zero dimensions unless it's a scalar)
    pub fn validate(&self) -> Result<()> {
        for (dim_idx, &dim) in self.shape.iter().enumerate() {
            if dim == 0 {
                return Err(Error::InvalidShape(format!(
                    "Dimension {} cannot be zero",
                    dim_idx
                )));
            }
        }
        Ok(())
    }

    /// Reshapes the tensor metadata, returning an error if the new shape
    /// has a different number of elements
    pub fn reshape(&self, new_shape: TensorShape) -> Result<TensorMeta> {
        let new_num_elements: usize = new_shape.iter().product();
        if new_num_elements != self.num_elements() {
            return Err(Error::InvalidShape(format!(
                "Cannot reshape from {:?} ({} elements) to {:?} ({} elements)",
                self.shape,
                self.num_elements(),
                new_shape,
                new_num_elements
            )));
        }
        Ok(TensorMeta {
            shape: new_shape,
            dtype: self.dtype,
            name: self.name.clone(),
        })
    }
}

impl fmt::Display for TensorMeta {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "Tensor(shape={:?}, dtype={}",
            self.shape, self.dtype
        )?;
        if let Some(name) = &self.name {
            write!(f, ", name={}", name)?;
        }
        write!(f, ")")
    }
}

/// A multi-dimensional array with a specific data type
///
/// This is the main tensor type used throughout Blaze. It combines metadata
/// with actual data storage using ndarray for efficient operations.
#[derive(Clone)]
pub struct Tensor {
    /// Tensor metadata
    meta: TensorMeta,
    /// The underlying data array
    data: TensorData,
}

/// Enum representing the actual tensor data storage
#[derive(Clone)]
enum TensorData {
    /// 32-bit floating point data
    F32(ArrayD<f32>),
    /// 16-bit floating point data (stored as f32 for simplicity)
    F16(ArrayD<f32>),
    /// Brain floating point data (stored as f32 for simplicity)
    BF16(ArrayD<f32>),
    /// 64-bit floating point data
    F64(ArrayD<f64>),
    /// 8-bit signed integer data
    I8(ArrayD<i8>),
    /// 8-bit unsigned integer data
    U8(ArrayD<u8>),
    /// 16-bit signed integer data
    I16(ArrayD<i16>),
    /// 16-bit unsigned integer data
    U16(ArrayD<u16>),
    /// 32-bit signed integer data
    I32(ArrayD<i32>),
    /// 32-bit unsigned integer data
    U32(ArrayD<u32>),
    /// 64-bit signed integer data
    I64(ArrayD<i64>),
    /// 64-bit unsigned integer data
    U64(ArrayD<u64>),
    /// Boolean data
    Bool(ArrayD<bool>),
}

impl Tensor {
    /// Creates a new tensor from raw data bytes
    ///
    /// # Arguments
    /// * `shape` - The shape of the tensor
    /// * `dtype` - The data type
    /// * `data` - Raw bytes containing the tensor data
    ///
    /// # Returns
    /// A new Tensor or an error if the data doesn't match the expected size
    pub fn from_raw_bytes(shape: TensorShape, dtype: DType, data: &[u8]) -> Result<Self> {
        let meta = TensorMeta::new(shape.clone(), dtype);
        meta.validate()?;

        let expected_bytes = meta.size_in_bytes();
        if data.len() != expected_bytes {
            return Err(Error::InvalidShape(format!(
                "Data size mismatch: expected {} bytes, got {} bytes",
                expected_bytes,
                data.len()
            )));
        }

        unsafe {
            Self::from_raw_bytes_unchecked(shape, dtype, data)
        }
    }

    /// Creates a new tensor from raw bytes without checking size
    ///
    /// # Safety
    /// Caller must ensure that data has exactly the right number of bytes
    unsafe fn from_raw_bytes_unchecked(shape: TensorShape, dtype: DType, data: &[u8]) -> Result<Self> {
        let shape_dyn: IxDyn = shape.clone().into();

        let tensor_data = match dtype {
            DType::F32 => {
                let ptr = data.as_ptr() as *const f32;
                let len = data.len() / std::mem::size_of::<f32>();
                let slice = std::slice::from_raw_parts(ptr, len);
                TensorData::F32(ArrayD::from_shape_vec(shape_dyn, slice.to_vec())
                    .map_err(|e| Error::InvalidShape(e.to_string()))?)
            }
            DType::F16 => {
                // For now, store F16 as F32 internally
                let ptr = data.as_ptr() as *const f32;
                let len = data.len() / std::mem::size_of::<f32>();
                let slice = std::slice::from_raw_parts(ptr, len);
                TensorData::F16(ArrayD::from_shape_vec(shape_dyn, slice.to_vec())
                    .map_err(|e| Error::InvalidShape(e.to_string()))?)
            }
            DType::BF16 => {
                // For now, store BF16 as F32 internally
                let ptr = data.as_ptr() as *const f32;
                let len = data.len() / std::mem::size_of::<f32>();
                let slice = std::slice::from_raw_parts(ptr, len);
                TensorData::BF16(ArrayD::from_shape_vec(shape_dyn, slice.to_vec())
                    .map_err(|e| Error::InvalidShape(e.to_string()))?)
            }
            DType::F64 => {
                let ptr = data.as_ptr() as *const f64;
                let len = data.len() / std::mem::size_of::<f64>();
                let slice = std::slice::from_raw_parts(ptr, len);
                TensorData::F64(ArrayD::from_shape_vec(shape_dyn, slice.to_vec())
                    .map_err(|e| Error::InvalidShape(e.to_string()))?)
            }
            DType::I8 => {
                let slice = std::slice::from_raw_parts(data.as_ptr(), data.len());
                TensorData::I8(ArrayD::from_shape_vec(shape_dyn, slice.to_vec())
                    .map_err(|e| Error::InvalidShape(e.to_string()))?)
            }
            DType::U8 => {
                let slice = std::slice::from_raw_parts(data.as_ptr(), data.len());
                TensorData::U8(ArrayD::from_shape_vec(shape_dyn, slice.to_vec())
                    .map_err(|e| Error::InvalidShape(e.to_string()))?)
            }
            DType::I16 => {
                let ptr = data.as_ptr() as *const i16;
                let len = data.len() / std::mem::size_of::<i16>();
                let slice = std::slice::from_raw_parts(ptr, len);
                TensorData::I16(ArrayD::from_shape_vec(shape_dyn, slice.to_vec())
                    .map_err(|e| Error::InvalidShape(e.to_string()))?)
            }
            DType::U16 => {
                let ptr = data.as_ptr() as *const u16;
                let len = data.len() / std::mem::size_of::<u16>();
                let slice = std::slice::from_raw_parts(ptr, len);
                TensorData::U16(ArrayD::from_shape_vec(shape_dyn, slice.to_vec())
                    .map_err(|e| Error::InvalidShape(e.to_string()))?)
            }
            DType::I32 => {
                let ptr = data.as_ptr() as *const i32;
                let len = data.len() / std::mem::size_of::<i32>();
                let slice = std::slice::from_raw_parts(ptr, len);
                TensorData::I32(ArrayD::from_shape_vec(shape_dyn, slice.to_vec())
                    .map_err(|e| Error::InvalidShape(e.to_string()))?)
            }
            DType::U32 => {
                let ptr = data.as_ptr() as *const u32;
                let len = data.len() / std::mem::size_of::<u32>();
                let slice = std::slice::from_raw_parts(ptr, len);
                TensorData::U32(ArrayD::from_shape_vec(shape_dyn, slice.to_vec())
                    .map_err(|e| Error::InvalidShape(e.to_string()))?)
            }
            DType::I64 => {
                let ptr = data.as_ptr() as *const i64;
                let len = data.len() / std::mem::size_of::<i64>();
                let slice = std::slice::from_raw_parts(ptr, len);
                TensorData::I64(ArrayD::from_shape_vec(shape_dyn, slice.to_vec())
                    .map_err(|e| Error::InvalidShape(e.to_string()))?)
            }
            DType::U64 => {
                let ptr = data.as_ptr() as *const u64;
                let len = data.len() / std::mem::size_of::<u64>();
                let slice = std::slice::from_raw_parts(ptr, len);
                TensorData::U64(ArrayD::from_shape_vec(shape_dyn, slice.to_vec())
                    .map_err(|e| Error::InvalidShape(e.to_string()))?)
            }
            DType::Bool => {
                let slice = std::slice::from_raw_parts(data.as_ptr(), data.len());
                TensorData::Bool(ArrayD::from_shape_vec(shape_dyn, slice.to_vec())
                    .map_err(|e| Error::InvalidShape(e.to_string()))?)
            }
        };

        Ok(Tensor {
            meta: TensorMeta::new(shape, dtype),
            data: tensor_data,
        })
    }

    /// Creates a new tensor with zeros
    pub fn zeros(shape: TensorShape, dtype: DType) -> Result<Self> {
        let meta = TensorMeta::new(shape.clone(), dtype);
        meta.validate()?;

        let shape_dyn: IxDyn = shape.into();

        let tensor_data = match dtype {
            DType::F32 => TensorData::F32(ArrayD::zeros(shape_dyn)),
            DType::F16 => TensorData::F16(ArrayD::zeros(shape_dyn)),
            DType::BF16 => TensorData::BF16(ArrayD::zeros(shape_dyn)),
            DType::F64 => TensorData::F64(ArrayD::zeros(shape_dyn)),
            DType::I8 => TensorData::I8(ArrayD::zeros(shape_dyn)),
            DType::U8 => TensorData::U8(ArrayD::zeros(shape_dyn)),
            DType::I16 => TensorData::I16(ArrayD::zeros(shape_dyn)),
            DType::U16 => TensorData::U16(ArrayD::zeros(shape_dyn)),
            DType::I32 => TensorData::I32(ArrayD::zeros(shape_dyn)),
            DType::U32 => TensorData::U32(ArrayD::zeros(shape_dyn)),
            DType::I64 => TensorData::I64(ArrayD::zeros(shape_dyn)),
            DType::U64 => TensorData::U64(ArrayD::zeros(shape_dyn)),
            DType::Bool => TensorData::Bool(ArrayD::zeros(shape_dyn)),
        };

        Ok(Tensor {
            meta,
            data: tensor_data,
        })
    }

    /// Returns the tensor metadata
    pub fn meta(&self) -> &TensorMeta {
        &self.meta
    }

    /// Returns the shape of the tensor
    pub fn shape(&self) -> &[usize] {
        &self.meta.shape
    }

    /// Returns the data type of the tensor
    pub fn dtype(&self) -> DType {
        self.meta.dtype
    }

    /// Returns the number of elements in the tensor
    pub fn num_elements(&self) -> usize {
        self.meta.num_elements()
    }

    /// Returns the size in bytes of the tensor data
    pub fn size_in_bytes(&self) -> usize {
        self.meta.size_in_bytes()
    }

    /// Converts the tensor to raw bytes
    pub fn to_raw_bytes(&self) -> Vec<u8> {
        match &self.data {
            TensorData::F32(arr) => {
                let bytes: &[u8] = unsafe {
                    std::slice::from_raw_parts(
                        arr.as_slice().as_ptr() as *const u8,
                        arr.len() * std::mem::size_of::<f32>()
                    )
                };
                bytes.to_vec()
            }
            TensorData::F16(arr) | TensorData::BF16(arr) => {
                // For now, F16/BF16 stored as F32
                let bytes: &[u8] = unsafe {
                    std::slice::from_raw_parts(
                        arr.as_slice().as_ptr() as *const u8,
                        arr.len() * std::mem::size_of::<f32>()
                    )
                };
                bytes.to_vec()
            }
            TensorData::F64(arr) => {
                let bytes: &[u8] = unsafe {
                    std::slice::from_raw_parts(
                        arr.as_slice().as_ptr() as *const u8,
                        arr.len() * std::mem::size_of::<f64>()
                    )
                };
                bytes.to_vec()
            }
            TensorData::I8(arr) => arr.as_slice().to_vec(),
            TensorData::U8(arr) => arr.as_slice().to_vec(),
            TensorData::I16(arr) => {
                let bytes: &[u8] = unsafe {
                    std::slice::from_raw_parts(
                        arr.as_slice().as_ptr() as *const u8,
                        arr.len() * std::mem::size_of::<i16>()
                    )
                };
                bytes.to_vec()
            }
            TensorData::U16(arr) => {
                let bytes: &[u8] = unsafe {
                    std::slice::from_raw_parts(
                        arr.as_slice().as_ptr() as *const u8,
                        arr.len() * std::mem::size_of::<u16>()
                    )
                };
                bytes.to_vec()
            }
            TensorData::I32(arr) => {
                let bytes: &[u8] = unsafe {
                    std::slice::from_raw_parts(
                        arr.as_slice().as_ptr() as *const u8,
                        arr.len() * std::mem::size_of::<i32>()
                    )
                };
                bytes.to_vec()
            }
            TensorData::U32(arr) => {
                let bytes: &[u8] = unsafe {
                    std::slice::from_raw_parts(
                        arr.as_slice().as_ptr() as *const u8,
                        arr.len() * std::mem::size_of::<u32>()
                    )
                };
                bytes.to_vec()
            }
            TensorData::I64(arr) => {
                let bytes: &[u8] = unsafe {
                    std::slice::from_raw_parts(
                        arr.as_slice().as_ptr() as *const u8,
                        arr.len() * std::mem::size_of::<i64>()
                    )
                };
                bytes.to_vec()
            }
            TensorData::U64(arr) => {
                let bytes: &[u8] = unsafe {
                    std::slice::from_raw_parts(
                        arr.as_slice().as_ptr() as *const u8,
                        arr.len() * std::mem::size_of::<u64>()
                    )
                };
                bytes.to_vec()
            }
            TensorData::Bool(arr) => {
                arr.as_slice().iter().map(|&b| if b { 1u8 } else { 0 }).collect()
            }
        }
    }

    /// Converts the tensor to f32, converting if necessary
    pub fn to_f32(&self) -> Result<Vec<f32>> {
        match &self.data {
            TensorData::F32(arr) => Ok(arr.as_slice().to_vec()),
            TensorData::F16(arr) | TensorData::BF16(arr) => Ok(arr.as_slice().to_vec()),
            TensorData::F64(arr) => Ok(arr.iter().map(|&x| x as f32).collect()),
            TensorData::I8(arr) => Ok(arr.iter().map(|&x| x as f32).collect()),
            TensorData::U8(arr) => Ok(arr.iter().map(|&x| x as f32).collect()),
            TensorData::I16(arr) => Ok(arr.iter().map(|&x| x as f32).collect()),
            TensorData::U16(arr) => Ok(arr.iter().map(|&x| x as f32).collect()),
            TensorData::I32(arr) => Ok(arr.iter().map(|&x| x as f32).collect()),
            TensorData::U32(arr) => Ok(arr.iter().map(|&x| x as f32).collect()),
            TensorData::I64(arr) => Ok(arr.iter().map(|&x| x as f32).collect()),
            TensorData::U64(arr) => Ok(arr.iter().map(|&x| x as f32).collect()),
            TensorData::Bool(arr) => Ok(arr.iter().map(|&x| if x { 1.0 } else { 0.0 }).collect()),
        }
    }

    /// Sets the name of the tensor
    pub fn set_name(&mut self, name: impl Into<String>) {
        self.meta.name = Some(name.into());
    }

    /// Gets the name of the tensor
    pub fn name(&self) -> Option<&str> {
        self.meta.name.as_deref()
    }
}

impl fmt::Debug for Tensor {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Tensor({})", self.meta)?;
        Ok(())
    }
}

impl fmt::Display for Tensor {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.meta)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_tensor_meta() {
        let meta = TensorMeta::new(vec![2, 3, 4], DType::F32);
        assert_eq!(meta.rank(), 3);
        assert_eq!(meta.num_elements(), 24);
        assert_eq!(meta.size_in_bytes(), 96);
        assert!(!meta.is_scalar());
        assert!(!meta.is_vector());
        assert!(!meta.is_matrix());
    }

    #[test]
    fn test_tensor_zeros() {
        let tensor = Tensor::zeros(vec![2, 3], DType::F32).unwrap();
        assert_eq!(tensor.shape(), &[2, 3]);
        assert_eq!(tensor.num_elements(), 6);
        assert_eq!(tensor.dtype(), DType::F32);
    }

    #[test]
    fn test_tensor_zeros_f64() {
        let tensor = Tensor::zeros(vec![1, 2, 3], DType::F64).unwrap();
        assert_eq!(tensor.shape(), &[1, 2, 3]);
        assert_eq!(tensor.dtype(), DType::F64);
    }

    #[test]
    fn test_tensor_from_raw_bytes() {
        let data: Vec<f32> = vec![1.0, 2.0, 3.0, 4.0];
        let bytes: &[u8] = unsafe {
            std::slice::from_raw_parts(
                data.as_ptr() as *const u8,
                data.len() * std::mem::size_of::<f32>()
            )
        };

        let tensor = Tensor::from_raw_bytes(vec![2, 2], DType::F32, bytes).unwrap();
        assert_eq!(tensor.shape(), &[2, 2]);
        assert_eq!(tensor.num_elements(), 4);

        let result = tensor.to_f32().unwrap();
        assert_eq!(result, vec![1.0, 2.0, 3.0, 4.0]);
    }

    #[test]
    fn test_invalid_shape() {
        let result = Tensor::zeros(vec![2, 0, 3], DType::F32);
        assert!(result.is_err());
    }

    #[test]
    fn test_tensor_meta_reshape() {
        let meta = TensorMeta::new(vec![2, 3, 4], DType::F32);
        let reshaped = meta.reshape(vec![6, 4]).unwrap();
        assert_eq!(reshaped.shape, vec![6, 4]);
        assert_eq!(reshaped.num_elements(), 24);

        let invalid_reshape = meta.reshape(vec![5, 4]);
        assert!(invalid_reshape.is_err());
    }

    #[test]
    fn test_tensor_bytes_roundtrip() {
        let original = Tensor::zeros(vec![2, 2, 2], DType::F32).unwrap();
        let bytes = original.to_raw_bytes();
        let restored = Tensor::from_raw_bytes(vec![2, 2, 2], DType::F32, &bytes).unwrap();
        assert_eq!(original.shape(), restored.shape());
        assert_eq!(original.dtype(), restored.dtype());
    }

    #[test]
    fn test_tensor_name() {
        let mut tensor = Tensor::zeros(vec![1], DType::F32).unwrap();
        tensor.set_name("input");
        assert_eq!(tensor.name(), Some("input"));
    }

    #[test]
    fn test_tensor_to_f32_conversion() {
        let data: Vec<i32> = vec![1, 2, 3, 4];
        let bytes: &[u8] = unsafe {
            std::slice::from_raw_parts(
                data.as_ptr() as *const u8,
                data.len() * std::mem::size_of::<i32>()
            )
        };

        let tensor = Tensor::from_raw_bytes(vec![4], DType::I32, bytes).unwrap();
        let f32_data = tensor.to_f32().unwrap();
        assert_eq!(f32_data, vec![1.0, 2.0, 3.0, 4.0]);
    }

    #[test]
    fn test_tensor_bool_conversion() {
        let data: Vec<bool> = vec![true, false, true, true];
        let bytes: Vec<u8> = data.iter().map(|&b| if b { 1 } else { 0 }).collect();

        let tensor = Tensor::from_raw_bytes(vec![4], DType::Bool, &bytes).unwrap();
        let f32_data = tensor.to_f32().unwrap();
        assert_eq!(f32_data, vec![1.0, 0.0, 1.0, 1.0]);
    }
}
