//! CPU Tensor Implementation
//!
//! This module provides a concrete implementation of tensors for CPU execution.
//! It uses ndarray for efficient multi-dimensional array operations and
//! supports various tensor manipulations and computations.

use ndarray::{ArrayD, ArrayViewD, Axis, IxDyn, ShapeBuilder};
use std::sync::Arc;

use crate::dtype::DType;
use crate::tensor::{Tensor, TensorMeta};
use crate::Error;
use crate::Result;

/// CPU-backed tensor implementation
///
/// This struct provides CPU-specific tensor operations using ndarray as the
/// underlying storage mechanism for efficient multi-dimensional array computations.
#[derive(Clone)]
pub struct CpuTensor {
    /// The underlying data array
    data: ArrayD<f32>,
    /// Tensor metadata
    meta: TensorMeta,
}

impl CpuTensor {
    /// Creates a new CPU tensor from raw data
    pub fn from_raw(data: ArrayD<f32>, meta: TensorMeta) -> Self {
        Self { data, meta }
    }

    /// Returns a reference to the underlying data array
    pub fn data(&self) -> &ArrayD<f32> {
        &self.data
    }

    /// Returns a mutable reference to the underlying data array
    pub fn data_mut(&mut self) -> &mut ArrayD<f32> {
        &mut self.data
    }

    /// Returns the tensor metadata
    pub fn meta(&self) -> &TensorMeta {
        &self.meta
    }

    /// Returns the shape of the tensor
    pub fn shape(&self) -> &[usize] {
        &self.meta.shape
    }

    /// Element-wise addition
    pub fn add(&self, other: &CpuTensor) -> Result<CpuTensor> {
        if self.shape() != other.shape() {
            return Err(Error::ShapeMismatch(format!(
                "Cannot add tensors with shapes {:?} and {:?}",
                self.shape(),
                other.shape()
            )));
        }

        let result = &self.data + &other.data;
        Ok(CpuTensor {
            data: result,
            meta: self.meta.clone(),
        })
    }

    /// Element-wise subtraction
    pub fn sub(&self, other: &CpuTensor) -> Result<CpuTensor> {
        if self.shape() != other.shape() {
            return Err(Error::ShapeMismatch(format!(
                "Cannot subtract tensors with shapes {:?} and {:?}",
                self.shape(),
                other.shape()
            )));
        }

        let result = &self.data - &other.data;
        Ok(CpuTensor {
            data: result,
            meta: self.meta.clone(),
        })
    }

    /// Element-wise multiplication
    pub fn mul(&self, other: &CpuTensor) -> Result<CpuTensor> {
        if self.shape() != other.shape() {
            return Err(Error::ShapeMismatch(format!(
                "Cannot multiply tensors with shapes {:?} and {:?}",
                self.shape(),
                other.shape()
            )));
        }

        let result = &self.data * &other.data;
        Ok(CpuTensor {
            data: result,
            meta: self.meta.clone(),
        })
    }

    /// Element-wise division
    pub fn div(&self, other: &CpuTensor) -> Result<CpuTensor> {
        if self.shape() != other.shape() {
            return Err(Error::ShapeMismatch(format!(
                "Cannot divide tensors with shapes {:?} and {:?}",
                self.shape(),
                other.shape()
            )));
        }

        let result = &self.data / &other.data;
        Ok(CpuTensor {
            data: result,
            meta: self.meta.clone(),
        })
    }

    /// Matrix multiplication
    pub fn matmul(&self, other: &CpuTensor) -> Result<CpuTensor> {
        let self_shape = self.shape();
        let other_shape = other.shape();

        if self_shape.len() != 2 || other_shape.len() != 2 {
            return Err(Error::InvalidShape(
                "Matrix multiplication requires 2D tensors".to_string(),
            ));
        }

        if self_shape[1] != other_shape[0] {
            return Err(Error::ShapeMismatch(format!(
                "Cannot multiply matrices with shapes {:?} and {:?}",
                self_shape, other_shape
            )));
        }

        let m = self_shape[0];
        let k = self_shape[1];
        let n = other_shape[1];

        let mut result = ArrayD::zeros(IxDyn(&[m, n]));

        for i in 0..m {
            for j in 0..n {
                let mut sum = 0.0;
                for kk in 0..k {
                    sum += self.data[[i, kk]] * other.data[[kk, j]];
                }
                result[[i, j]] = sum;
            }
        }

        let new_meta = TensorMeta::new(vec![m, n], DType::F32);

        Ok(CpuTensor {
            data: result,
            meta: new_meta,
        })
    }

    /// Transposes the tensor
    pub fn transpose(&self) -> Result<CpuTensor> {
        if self.shape().len() != 2 {
            return Err(Error::InvalidShape(
                "Transpose operation requires 2D tensor".to_string(),
            ));
        }

        let shape = self.shape();
        let new_shape = vec![shape[1], shape[0]];
        let mut result = ArrayD::zeros(IxDyn(&new_shape));

        for i in 0..shape[0] {
            for j in 0..shape[1] {
                result[[j, i]] = self.data[[i, j]];
            }
        }

        let new_meta = TensorMeta::new(new_shape, DType::F32);

        Ok(CpuTensor {
            data: result,
            meta: new_meta,
        })
    }

    /// Reduces the tensor along an axis
    pub fn reduce_sum(&self, axis: usize) -> Result<CpuTensor> {
        let shape = self.shape();
        if axis >= shape.len() {
            return Err(Error::InvalidShape(format!(
                "Axis {} is out of bounds for tensor with rank {}",
                axis,
                shape.len()
            )));
        }

        let mut new_shape: Vec<usize> = shape.to_vec();
        new_shape.remove(axis);
        new_shape.insert(axis, 1);

        let mut result = ArrayD::<f32>::zeros(new_shape.clone());

        // Simple implementation: sum along the specified axis
        let mut idx = vec![0usize; shape.len()];
        loop {
            let mut sum = 0.0;
            for i in 0..shape[axis] {
                idx[axis] = i;
                unsafe {
                    sum += self.data[&*idx];
                }
            }

            let mut result_idx: Vec<usize> = idx.clone();
            result_idx.remove(axis);
            result_idx.insert(axis, 0);

            // Use dynamic indexing with IxDyn
            let idx_dyn = IxDyn(&result_idx);
            result[idx_dyn] = sum;

            // Increment indices
            let mut carry = true;
            for i in (0..shape.len()).rev() {
                if i == axis {
                    continue;
                }
                if carry {
                    idx[i] += 1;
                    if idx[i] >= shape[i] {
                        idx[i] = 0;
                    } else {
                        carry = false;
                    }
                }
            }

            if carry {
                break;
            }
        }

        let new_meta = TensorMeta::new(new_shape, DType::F32);

        Ok(CpuTensor {
            data: result,
            meta: new_meta,
        })
    }

    /// Applies ReLU activation
    pub fn relu(&self) -> CpuTensor {
        let result = self.data.mapv(|x| if x > 0.0 { x } else { 0.0 });
        CpuTensor {
            data: result,
            meta: self.meta.clone(),
        }
    }

    /// Applies sigmoid activation
    pub fn sigmoid(&self) -> CpuTensor {
        let result = self.data.mapv(|x| 1.0 / (1.0 + (-x).exp()));
        CpuTensor {
            data: result,
            meta: self.meta.clone(),
        }
    }

    /// Applies tanh activation
    pub fn tanh(&self) -> CpuTensor {
        let result = self.data.mapv(|x| x.tanh());
        CpuTensor {
            data: result,
            meta: self.meta.clone(),
        }
    }
}
