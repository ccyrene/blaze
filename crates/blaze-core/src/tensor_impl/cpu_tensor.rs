```path/to/blaze/crates/blaze-core/src/tensor_impl/cpu_tensor.rs//! CPU Tensor Implementation
//!
//! This module provides a concrete implementation of tensors for CPU execution.
//! It uses ndarray for efficient multi-dimensional array operations and
//! supports various tensor manipulations and computations.

use ndarray::{ArrayD, Axis, ArrayViewD, IxDyn, ShapeBuilder};
use std::sync::Arc;

use crate::dtype::DType;
use crate::tensor::{Tensor, TensorMeta};
use crate::Result;

/// CPU-backed tensor implementation
///
/// This struct wraps an ndarray to provide tensor operations optimized for
/// CPU execution. It uses Arc for efficient cloning and zero-copy views.
#[derive(Debug, Clone)]
pub struct CpuTensor {
    /// The underlying ndarray data
    data: ArrayD<f32>,
    /// Tensor metadata
    meta: TensorMeta,
}

impl CpuTensor {
    /// Creates a new CPU tensor from raw data
    pub fn from_data(data: Vec<f32>, shape: Vec<usize>) -> Result<Self> {
        let meta = TensorMeta::new(shape.clone(), DType::F32);
        meta.validate()?;

        let array = ArrayD::from_shape_vec(IxDyn(&shape), data)
            .map_err(|e| crate::Error::InvalidShape(format!("Failed to create tensor: {}", e)))?;

        Ok(Self {
            data: array,
            meta,
        })
    }

    /// Creates a new CPU tensor from an existing array
    pub fn from_array(array: ArrayD<f32>) -> Self {
        let shape: Vec<usize> = array.shape().to_vec();
        let meta = TensorMeta::new(shape, DType::F32);

        Self {
            data: array,
            meta,
        }
    }

    /// Creates a new CPU tensor from a view (zero-copy when possible)
    pub fn from_view(view: ArrayViewD<f32>) -> Result<Self> {
        let shape: Vec<usize> = view.shape().to_vec();
        let meta = TensorMeta::new(shape, DType::F32);
        meta.validate()?;

        Ok(Self {
            data: view.to_owned(),
            meta,
        })
    }

    /// Creates a zero-filled tensor
    pub fn zeros(shape: Vec<usize>) -> Result<Self> {
        let meta = TensorMeta::new(shape.clone(), DType::F32);
        meta.validate()?;

        let array = ArrayD::zeros(IxDyn(&shape));

        Ok(Self {
            data: array,
            meta,
        })
    }

    /// Creates a one-filled tensor
    pub fn ones(shape: Vec<usize>) -> Result<Self> {
        let meta = TensorMeta::new(shape.clone(), DType::F32);
        meta.validate()?;

        let array = ArrayD::ones(IxDyn(&shape));

        Ok(Self {
            data: array,
            meta,
        })
    }

    /// Creates a tensor filled with a specific value
    pub fn full(shape: Vec<usize>, value: f32) -> Result<Self> {
        let meta = TensorMeta::new(shape.clone(), DType::F32);
        meta.validate()?;

        let array = ArrayD::from_elem(IxDyn(&shape), value);

        Ok(Self {
            data: array,
            meta,
        })
    }

    /// Creates a tensor from a slice with specified shape
    pub fn from_slice(slice: &[f32], shape: Vec<usize>) -> Result<Self> {
        let meta = TensorMeta::new(shape.clone(), DType::F32);
        meta.validate()?;

        let expected_len: usize = shape.iter().product();
        if slice.len() != expected_len {
            return Err(crate::Error::InvalidShape(format!(
                "Slice length {} doesn't match shape {:?} (expected {} elements)",
                slice.len(),
                shape,
                expected_len
            )));
        }

        let array = ArrayD::from_shape_vec(IxDyn(&shape), slice.to_vec())
            .map_err(|e| crate::Error::InvalidShape(format!("Failed to create tensor from slice: {}", e)))?;

        Ok(Self {
            data: array,
            meta,
        })
    }

    /// Returns a view of this tensor (zero-copy)
    pub fn view(&self) -> ArrayViewD<f32> {
        self.data.view()
    }

    /// Returns a mutable view of this tensor (zero-copy)
    pub fn view_mut(&mut self) -> ndarray::ArrayViewMutD<f32> {
        self.data.view_mut()
    }

    /// Returns a reference to the underlying ndarray
    pub fn array(&self) -> &ArrayD<f32> {
        &self.data
    }

    /// Returns a mutable reference to the underlying ndarray
    pub fn array_mut(&mut self) -> &mut ArrayD<f32> {
        &mut self.data
    }

    /// Returns the tensor metadata
    pub fn meta(&self) -> &TensorMeta {
        &self.meta
    }

    /// Returns the tensor shape
    pub fn shape(&self) -> &[usize] {
        self.data.shape()
    }

    /// Returns the number of dimensions (rank)
    pub fn ndim(&self) -> usize {
        self.data.ndim()
    }

    /// Returns the total number of elements
    pub fn len(&self) -> usize {
        self.data.len()
    }

    /// Returns true if the tensor is empty
    pub fn is_empty(&self) -> bool {
        self.data.is_empty()
    }

    /// Converts the tensor to a flat vector
    pub fn to_vec(&self) -> Vec<f32> {
        self.data.as_slice().unwrap().to_vec()
    }

    /// Converts the tensor to raw bytes
    pub fn to_bytes(&self) -> Vec<u8> {
        unsafe {
            let slice = self.data.as_slice().unwrap();
            let len = slice.len() * std::mem::size_of::<f32>();
            let bytes: &[u8] = std::slice::from_raw_parts(
                slice.as_ptr() as *const u8,
                len,
            );
            bytes.to_vec()
        }
    }

    /// Reshapes the tensor in place
    pub fn reshape(&mut self, new_shape: Vec<usize>) -> Result<()> {
        self.meta = self.meta.reshape(new_shape.clone())?;

        self.data = self.data.into_shape(IxDyn(&new_shape))
            .map_err(|e| crate::Error::InvalidShape(format!("Failed to reshape: {}", e)))?;

        Ok(())
    }

    /// Returns a reshaped copy of this tensor
    pub fn reshaped(&self, new_shape: Vec<usize>) -> Result<Self> {
        let new_meta = self.meta.reshape(new_shape.clone())?;

        let reshaped = self.data.clone().into_shape(IxDyn(&new_shape))
            .map_err(|e| crate::Error::InvalidShape(format!("Failed to reshape: {}", e)))?;

        Ok(Self {
            data: reshaped,
            meta: new_meta,
        })
    }

    /// Transposes the tensor
    pub fn transpose(&self, axes: Vec<usize>) -> Result<Self> {
        if axes.is_empty() {
            // Reverse axes
            let reversed: Vec<usize> = (0..self.ndim()).rev().collect();
            return self.permute(reversed);
        }

        if axes.len() != self.ndim() {
            return Err(crate::Error::InvalidShape(format!(
                "Transpose: expected {} axes, got {}",
                self.ndim(),
                axes.len()
            )));
        }

        self.permute(axes)
    }

    /// Permutes the dimensions of the tensor
    pub fn permute(&self, axes: Vec<usize>) -> Result<Self> {
        if axes.len() != self.ndim() {
            return Err(crate::Error::InvalidShape(format!(
                "Permute: expected {} axes, got {}",
                self.ndim(),
                axes.len()
            )));
        }

        // Validate axes are unique and in range
        let mut seen = vec![false; self.ndim()];
        for &axis in &axes {
            if axis >= self.ndim() {
                return Err(crate::Error::InvalidShape(format!(
                    "Permute: axis {} out of range (0..{})",
                    axis,
                    self.ndim()
                )));
            }
            if seen[axis] {
                return Err(crate::Error::InvalidShape(format!(
                    "Permute: axis {} appears multiple times",
                    axis
                )));
            }
            seen[axis] = true;
        }

        // Perform permutation by swapping axes
        let mut result = self.data.clone();
        for (i, &axis) in axes.iter().enumerate() {
            if i != axis {
                result = result.swap_axes(ndarray::Axis(i), ndarray::Axis(axis));
            }
        }

        let new_shape: Vec<usize> = axes.iter().map(|&i| self.shape()[i]).collect();
        let meta = TensorMeta::new(new_shape, DType::F32);

        Ok(Self {
            data: result,
            meta,
        })
    }

    /// Flattens the tensor to 1D
    pub fn flatten(&self) -> Result<Self> {
        let flat = self.data.clone().into_shape(IxDyn(&[self.len()]))
            .map_err(|e| crate::Error::InvalidShape(format!("Failed to flatten: {}", e)))?;

        Ok(Self {
            data: flat,
            meta: TensorMeta::new(vec![self.len()], DType::F32),
        })
    }

    /// Sums all elements in the tensor
    pub fn sum(&self) -> f32 {
        self.data.sum()
    }

    /// Computes the mean of all elements
    pub fn mean(&self) -> f32 {
        if self.is_empty() {
            0.0
        } else {
            self.data.mean().unwrap_or(0.0)
        }
    }

    /// Computes the maximum element
    pub fn max(&self) -> f32 {
        if self.is_empty() {
            f32::NEG_INFINITY
        } else {
            self.data.iter().cloned().fold(f32::NEG_INFINITY, f32::max)
        }
    }

    /// Computes the minimum element
    pub fn min(&self) -> f32 {
        if self.is_empty() {
            f32::INFINITY
        } else {
            self.data.iter().cloned().fold(f32::INFINITY, f32::min)
        }
    }

    /// Adds another tensor element-wise
    pub fn add(&self, other: &CpuTensor) -> Result<CpuTensor> {
        let output = &self.data + &other.data;
        Ok(Self::from_array(output))
    }

    /// Subtracts another tensor element-wise
    pub fn sub(&self, other: &CpuTensor) -> Result<CpuTensor> {
        let output = &self.data - &other.data;
        Ok(Self::from_array(output))
    }

    /// Multiplies with another tensor element-wise
    pub fn mul(&self, other: &CpuTensor) -> Result<CpuTensor> {
        let output = &self.data * &other.data;
        Ok(Self::from_array(output))
    }

    /// Divides by another tensor element-wise
    pub fn div(&self, other: &CpuTensor) -> Result<CpuTensor> {
        // Check for division by zero
        if other.data.iter().any(|&x| x == 0.0) {
            return Err(crate::Error::InvalidShape("Division by zero".to_string()));
        }

        let output = &self.data / &other.data;
        Ok(Self::from_array(output))
    }

    /// Computes element-wise ReLU: max(0, x)
    pub fn relu(&self) -> CpuTensor {
        let output = self.data.mapv(|x| x.max(0.0));
        Self::from_array(output)
    }

    /// Computes element-wise sigmoid: 1 / (1 + exp(-x))
    pub fn sigmoid(&self) -> CpuTensor {
        let output = self.data.mapv(|x| 1.0 / (1.0 + (-x).exp()));
        Self::from_array(output)
    }

    /// Computes element-wise tanh
    pub fn tanh(&self) -> CpuTensor {
        let output = self.data.mapv(|x| x.tanh());
        Self::from_array(output)
    }

    /// Performs matrix multiplication
    ///
    /// Supports:
    /// - 2D x 2D: standard matrix multiplication
    /// - 1D x 2D: vector-matrix multiplication
    /// - 2D x 1D: matrix-vector multiplication
    /// - 1D x 1D: dot product
    pub fn matmul(&self, other: &CpuTensor) -> Result<CpuTensor> {
        use crate::ops::MatMulOp;

        let op = MatMulOp;
        let result = op.execute(&[&self.data, &other.data])
            .map_err(|e| crate::Error::InvalidShape(format!("MatMul failed: {}", e)))?;

        Ok(Self::from_array(result[0].clone()))
    }

    /// Slices the tensor
    pub fn slice(&self, ranges: Vec<std::ops::Range<usize>>) -> Result<CpuTensor> {
        if ranges.len() != self.ndim() {
            return Err(crate::Error::InvalidShape(format!(
                "Slice: expected {} ranges, got {}",
                self.ndim(),
                ranges.len()
            )));
        }

        let mut view = self.data.view();
        for (i, range) in ranges.iter().enumerate() {
            view = view.slice_axis(Axis(i), ndarray::Slice::from(range.clone()));
        }

        let new_shape: Vec<usize> = view.shape().to_vec();
        let meta = TensorMeta::new(new_shape, DType::F32);

        Ok(Self {
            data: view.to_owned(),
            meta,
        })
    }

    /// Indexes the tensor with a multi-dimensional index
    pub fn index(&self, index: &[usize]) -> Result<f32> {
        if index.len() != self.ndim() {
            return Err(crate::Error::InvalidShape(format!(
                "Index: expected {} indices, got {}",
                self.ndim(),
                index.len()
            )));
        }

        // Validate indices are in bounds
        for (i, &idx) in index.iter().enumerate() {
            if idx >= self.shape()[i] {
                return Err(crate::Error::InvalidShape(format!(
                    "Index {} out of bounds at dimension {}: {} >= {}",
                    idx, i, self.shape()[i]
                )));
            }
        }

        Ok(self.data[index])
    }

    /// Sets a value at a specific index
    pub fn set(&mut self, index: &[usize], value: f32) -> Result<()> {
        if index.len() != self.ndim() {
            return Err(crate::Error::InvalidShape(format!(
                "Set: expected {} indices, got {}",
                self.ndim(),
                index.len()
            )));
        }

        // Validate indices are in bounds
        for (i, &idx) in index.iter().enumerate() {
            if idx >= self.shape()[i] {
                return Err(crate::Error::InvalidShape(format!(
                    "Index {} out of bounds at dimension {}: {} >= {}",
                    idx, i, self.shape()[i]
                )));
            }
        }

        self.data[index] = value;
        Ok(())
    }

    /// Converts this CPU tensor to a generic Tensor
    pub fn to_tensor(&self) -> Tensor {
        let bytes = self.to_bytes();
        let shape: Vec<usize> = self.shape().to_vec();

        Tensor::from_raw_bytes(shape, DType::F32, &bytes).unwrap()
    }

    /// Creates a CPU tensor from a generic Tensor
    pub fn from_tensor(tensor: &Tensor) -> Result<Self> {
        if tensor.dtype() != DType::F32 {
            return Err(crate::Error::InvalidDType {
                expected: DType::F32,
                actual: tensor.dtype(),
            });
        }

        let shape: Vec<usize> = tensor.shape().to_vec();
        let data = tensor.to_f32()?;

        Self::from_data(data, shape)
    }

    /// Clones the tensor data
    pub fn clone_data(&self) -> ArrayD<f32> {
        self.data.clone()
    }

    /// Returns whether this tensor is contiguous in memory
    pub fn is_contiguous(&self) -> bool {
        self.data.is_standard_layout()
    }

    /// Computes the size in bytes
    pub fn size_in_bytes(&self) -> usize {
        self.len() * std::mem::size_of::<f32>()
    }

    /// Broadcasts this tensor to a target shape
    pub fn broadcast_to(&self, shape: Vec<usize>) -> Result<Self> {
        // Validate broadcasting
        let self_shape = self.shape();
        let min_rank = self_shape.len().min(shape.len());

        for i in 0..min_rank {
            let self_dim = self_shape[self_shape.len() - 1 - i];
            let target_dim = shape[shape.len() - 1 - i];

            if self_dim != target_dim && self_dim != 1 && target_dim != 1 {
                return Err(crate::Error::ShapeMismatch(format!(
                    "Cannot broadcast shape {:?} to {:?}",
                    self_shape, shape
                )));
            }
        }

        let broadcasted = self.data.broadcast(IxDyn(&shape))
            .map_err(|e| crate::Error::ShapeMismatch(format!("Broadcast failed: {}", e)))?
            .to_owned();

        let meta = TensorMeta::new(shape, DType::F32);

        Ok(Self {
            data: broadcasted,
            meta,
        })
    }

    /// Computes the dot product with another tensor
    pub fn dot(&self, other: &CpuTensor) -> Result<f32> {
        if self.ndim() != 1 || other.ndim() != 1 {
            return Err(crate::Error::InvalidShape(
                "Dot product requires 1D tensors".to_string(),
            ));
        }

        if self.len() != other.len() {
            return Err(crate::Error::ShapeMismatch(format!(
                "Dot product length mismatch: {} != {}",
                self.len(),
                other.len()
            )));
        }

        let result = self.data.iter()
            .zip(other.data.iter())
            .map(|(&a, &b)| a * b)
            .sum();

        Ok(result)
    }

    /// Applies a function element-wise to the tensor
    pub fn map<F>(&self, f: F) -> CpuTensor
    where
        F: Fn(f32) -> f32 + Sync + Send,
    {
        let output = self.data.mapv(f);
        Self::from_array(output)
    }

    /// Applies a function element-wise with index information
    pub fn indexed_map<F>(&self, f: F) -> CpuTensor
    where
        F: Fn(usize) -> f32 + Sync + Send,
    {
        let data_slice = self.data.as_slice().unwrap();
        let output: Vec<f32> = data_slice.iter().enumerate().map(|(i, _)| f(i)).collect();

        Self::from_data(output, self.shape().to_vec()).unwrap()
    }

    /// Computes the standard deviation of all elements
    pub fn std(&self) -> f32 {
        if self.len() <= 1 {
            0.0
        } else {
            let mean = self.mean();
            let variance = self.data.iter()
                .map(|&x| (x - mean).powi(2))
                .sum::<f32>() / self.len() as f32;
            variance.sqrt()
        }
    }

    /// Computes the variance of all elements
    pub fn var(&self) -> f32 {
        if self.len() <= 1 {
            0.0
        } else {
            let mean = self.mean();
            self.data.iter()
                .map(|&x| (x - mean).powi(2))
                .sum::<f32>() / self.len() as f32
        }
    }

    /// Normalizes the tensor (subtracts mean and divides by std)
    pub fn normalize(&self) -> CpuTensor {
        let mean = self.mean();
        let std = self.std();

        if std == 0.0 {
            // Return zeros if std is 0
            Self::zeros(self.shape().to_vec()).unwrap()
        } else {
            self.map(|x| (x - mean) / std)
        }
    }

    /// Clips values to a range
    pub fn clip(&self, min: f32, max: f32) -> CpuTensor {
        self.map(|x| x.max(min).min(max))
    }

    /// Computes element-wise absolute value
    pub fn abs(&self) -> CpuTensor {
        self.map(|x| x.abs())
    }

    /// Computes element-wise square
    pub fn square(&self) -> CpuTensor {
        self.map(|x| x * x)
    }

    /// Computes element-wise square root
    pub fn sqrt(&self) -> CpuTensor {
        self.map(|x| x.sqrt())
    }

    /// Computes element-wise natural logarithm
    pub fn log(&self) -> CpuTensor {
        self.map(|x| x.ln())
    }

    /// Computes element-wise exponential
    pub fn exp(&self) -> CpuTensor {
        self.map(|x| x.exp())
    }

    /// Computes the sum along a specific axis
    pub fn sum_axis(&self, axis: usize) -> Result<CpuTensor> {
        if axis >= self.ndim() {
            return Err(crate::Error::InvalidShape(format!(
                "Axis {} out of range (0..{})",
                axis,
                self.ndim()
            )));
        }

        let sum = self.data.sum_axis(Axis(axis));
        let new_shape: Vec<usize> = sum.shape().to_vec();

        Ok(Self::from_array(sum))
    }

    /// Computes the mean along a specific axis
    pub fn mean_axis(&self, axis: usize) -> Result<CpuTensor> {
        if axis >= self.ndim() {
            return Err(crate::Error::InvalidShape(format!(
                "Axis {} out of range (0..{})",
                axis,
                self.ndim()
            )));
        }

        let mean = self.data.mean_axis(Axis(axis)).unwrap();
        let new_shape: Vec<usize> = mean.shape().to_vec();

        Ok(Self::from_array(mean))
    }

    /// Computes the max along a specific axis
    pub fn max_axis(&self, axis: usize) -> Result<CpuTensor> {
        if axis >= self.ndim() {
            return Err(crate::Error::InvalidShape(format!(
                "Axis {} out of range (0..{})",
                axis,
                self.ndim()
            )));
        }

        let max = self.data.fold_axis(Axis(axis), f32::NEG_INFINITY, |a, b| a.max(*b));
        let new_shape: Vec<usize> = max.shape().to_vec();

        Ok(Self::from_array(max))
    }

    /// Computes the min along a specific axis
    pub fn min_axis(&self, axis: usize) -> Result<CpuTensor> {
        if axis >= self.ndim() {
            return Err(crate::Error::InvalidShape(format!(
                "Axis {} out of range (0..{})",
                axis,
                self.ndim()
            )));
        }

        let min = self.data.fold_axis(Axis(axis), f32::INFINITY, |a, b| a.min(*b));
        let new_shape: Vec<usize> = min.shape().to_vec();

        Ok(Self::from_array(min))
    }

    /// Returns a string representation of the tensor
    pub fn to_string(&self, max_elements: usize) -> String {
        let elements: Vec<f32> = self.data.iter()
            .take(max_elements)
            .cloned()
            .collect();

        if self.len() > max_elements {
            format!("{:?}... ({} elements)", elements, self.len())
        } else {
            format!("{:?} ({} elements)", elements, self.len())
        }
    }
}

impl std::fmt::Display for CpuTensor {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "CpuTensor(shape={:?}, dtype={})", self.shape(), self.meta.dtype)
    }
}

impl From<ArrayD<f32>> for CpuTensor {
    fn from(array: ArrayD<f32>) -> Self {
        Self::from_array(array)
    }
}

impl From<CpuTensor> for ArrayD<f32> {
    fn from(tensor: CpuTensor) -> Self {
        tensor.data
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_zeros() {
        let tensor = CpuTensor::zeros(vec![2, 3]).unwrap();
        assert_eq!(tensor.shape(), &[2, 3]);
        assert_eq!(tensor.len(), 6);
        assert_eq!(tensor.sum(), 0.0);
    }

    #[test]
    fn test_ones() {
        let tensor = CpuTensor::ones(vec![2, 2]).unwrap();
        assert_eq!(tensor.shape(), &[2, 2]);
        assert_eq!(tensor.sum(), 4.0);
    }

    #[test]
    fn test_full() {
        let tensor = CpuTensor::full(vec![2, 2], 5.0).unwrap();
        assert_eq!(tensor.shape(), &[2, 2]);
        assert_eq!(tensor.sum(), 20.0);
    }

    #[test]
    fn test_from_data() {
        let data = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
        let tensor = CpuTensor::from_data(data, vec![2, 3]).unwrap();
        assert_eq!(tensor.shape(), &[2, 3]);
        assert_eq!(tensor.to_vec(), vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
    }

    #[test]
    fn test_reshape() {
        let tensor = CpuTensor::from_data(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0], vec![2, 3]).unwrap();
        let reshaped = tensor.reshaped(vec![3, 2]).unwrap();
        assert_eq!(reshaped.shape(), &[3, 2]);
        assert_eq!(reshaped.to_vec(), vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
    }

    #[test]
    fn test_add() {
        let t1 = CpuTensor::from_data(vec![1.0, 2.0], vec![2]).unwrap();
        let t2 = CpuTensor::from_data(vec![3.0, 4.0], vec![2]).unwrap();
        let result = t1.add(&t2).unwrap();
        assert_eq!(result.to_vec(), vec![4.0, 6.0]);
    }

    #[test]
    fn test_sub() {
        let t1 = CpuTensor::from_data(vec![5.0, 7.0], vec![2]).unwrap();
        let t2 = CpuTensor::from_data(vec![2.0, 3.0], vec![2]).unwrap();
        let result = t1.sub(&t2).unwrap();
        assert_eq!(result.to_vec(), vec![3.0, 4.0]);
    }

    #[test]
    fn test_mul() {
        let t1 = CpuTensor::from_data(vec![2.0, 3.0], vec![2]).unwrap();
        let t2 = CpuTensor::from_data(vec![4.0, 5.0], vec![2]).unwrap();
        let result = t1.mul(&t2).unwrap();
        assert_eq!(result.to_vec(), vec![8.0, 15.0]);
    }

    #[test]
    fn test_div() {
        let t1 = CpuTensor::from_data(vec![10.0, 15.0], vec![2]).unwrap();
        let t2 = CpuTensor::from_data(vec![2.0, 3.0], vec![2]).unwrap();
        let result = t1.div(&t2).unwrap();
        assert_eq!(result.to_vec(), vec![5.0, 5.0]);
    }

    #[test]
    fn test_relu() {
        let tensor = CpuTensor::from_data(vec![-1.0, 0.0, 1.0], vec![3]).unwrap();
        let result = tensor.relu();
        assert_eq!(result.to_vec(), vec![0.0, 0.0, 1.0]);
    }

    #[test]
    fn test_sigmoid() {
        let tensor = CpuTensor::from_data(vec![0.0, 1.0, -1.0], vec![3]).unwrap();
        let result = tensor.sigmoid();
        // Sigmoid(0) = 0.5
        assert!((result.index(&[0]).unwrap() - 0.5).abs() < 1e-6);
        // All values should be in (0, 1)
        for &val in result.to_vec().iter() {
            assert!(val > 0.0 && val < 1.0);
        }
    }

    #[test]
    fn test_sum() {
        let tensor = CpuTensor::from_data(vec![1.0, 2.0, 3.0, 4.0], vec![4]).unwrap();
        assert_eq!(tensor.sum(), 10.0);
    }

    #[test]
    fn test_mean() {
        let tensor = CpuTensor::from_data(vec![1.0, 2.0, 3.0, 4.0], vec![4]).unwrap();
        assert_eq!(tensor.mean(), 2.5);
    }

    #[test]
    fn test_max() {
        let tensor = CpuTensor::from_data(vec![1.0, 5.0, 3.0, 2.0], vec![4]).unwrap();
        assert_eq!(tensor.max(), 5.0);
    }

    #[test]
    fn test_min() {
        let tensor = CpuTensor::from_data(vec![1.0, 5.0, 3.0, 2.0], vec![4]).unwrap();
        assert_eq!(tensor.min(), 1.0);
    }

    #[test]
    fn test_matmul_2d() {
        let t1 = CpuTensor::from_data(vec![1.0, 2.0, 3.0, 4.0], vec![2, 2]).unwrap();
        let t2 = CpuTensor::from_data(vec![5.0, 6.0, 7.0, 8.0], vec![2, 2]).unwrap();
        let result = t1.matmul(&t2).unwrap();
        // [1*5+2*7, 1*6+2*8] = [19, 22]
        // [3*5+4*7, 3*6+4*8] = [43, 50]
        assert_eq!(result.shape(), &[2, 2]);
        assert!((result.index(&[0, 0]).unwrap() - 19.0).abs() < 1e-5);
        assert!((result.index(&[0, 1]).unwrap() - 22.0).abs() < 1e-5);
        assert!((result.index(&[1, 0]).unwrap() - 43.0).abs() < 1e-5);
        assert!((result.index(&[1, 1]).unwrap() - 50.0).abs() < 1e-5);
    }

    #[test]
    fn test_matmul_vector() {
        let t1 = CpuTensor::from_data(vec![1.0, 2.0], vec![2]).unwrap();
        let t2 = CpuTensor::from_data(vec![3.0, 4.0, 5.0, 6.0], vec![2, 2]).unwrap();
        let result = t1.matmul(&t2).unwrap();
        // [1*3+2*5, 1*4+2*6] = [13, 16]
        assert_eq!(result.shape(), &[2]);
        assert!((result.index(&[0]).unwrap() - 13.0).abs() < 1e-5);
        assert!((result.index(&[1]).unwrap() - 16.0).abs() < 1e-5);
    }

    #[test]
    fn test_dot() {
        let t1 = CpuTensor::from_data(vec![1.0, 2.0, 3.0], vec![3]).unwrap();
        let t2 = CpuTensor::from_data(vec![4.0, 5.0, 6.0], vec![3]).unwrap();
        let result = t1.dot(&t2).unwrap();
        assert_eq!(result, 32.0); // 1*4 + 2*5 + 3*6 = 32
    }

    #[test]
    fn test_normalize() {
        let tensor = CpuTensor::from_data(vec![1.0, 2.0, 3.0], vec![3]).unwrap();
        let normalized = tensor.normalize();
        // Mean = 2, Std = sqrt((1+0+1)/3) = sqrt(2/3) ≈ 0.816
        // Normalized: [(1-2)/0.816, (2-2)/0.816, (3-2)/0.816]
        //           ≈ [-1.225, 0, 1.225]
        assert!((normalized.mean() - 0.0).abs() < 1e-5);
        assert!((normalized.std() - 1.0).abs() < 1e-5);
    }

    #[test]
    fn test_clip() {
        let tensor = CpuTensor::from_data(vec![-5.0, 0.0, 5.0, 10.0], vec![4]).unwrap();
        let clipped = tensor.clip(0.0, 5.0);
        assert_eq!(clipped.to_vec(), vec![0.0, 0.0, 5.0, 5.0]);
    }

    #[test]
    fn test_transpose() {
        let tensor = CpuTensor::from_data(vec![1.0, 2.0, 3.0, 4.0], vec![2, 2]).unwrap();
        let transposed = tensor.transpose(vec![]).unwrap();
        assert_eq!(transposed.shape(), &[2, 2]);
        assert_eq!(transposed.to_vec(), vec![1.0, 3.0, 2.0, 4.0]);
    }

    #[test]
    fn test_flatten() {
        let tensor = CpuTensor::from_data(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0], vec![2, 3]).unwrap();
        let flattened = tensor.flatten().unwrap();
        assert_eq!(flattened.shape(), &[6]);
        assert_eq!(flattened.to_vec(), vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
    }

    #[test]
    fn test_sum_axis() {
        let tensor = CpuTensor::from_data(vec![1.0, 2.0, 3.0, 4.0], vec![2, 2]).unwrap();
        let sum_axis = tensor.sum_axis(0).unwrap();
        assert_eq!(sum_axis.shape(), &[2]);
        assert_eq!(sum_axis.to_vec(), vec![4.0, 6.0]);
    }

    #[test]
    fn test_mean_axis() {
        let tensor = CpuTensor::from_data(vec![1.0, 2.0, 3.0, 4.0], vec![2, 2]).unwrap();
        let mean_axis = tensor.mean_axis(0).unwrap();
        assert_eq!(mean_axis.shape(), &[2]);
        assert_eq!(mean_axis.to_vec(), vec![2.0, 3.0]);
    }

    #[test]
    fn test_invalid_shape() {
        let result = CpuTensor::from_data(vec![1.0, 2.0], vec![2, 2]);
        assert!(result.is_err());
    }

    #[test]
    fn test_index() {
        let tensor = CpuTensor::from_data(vec![1.0, 2.0, 3.0, 4.0], vec![2, 2]).unwrap();
        assert_eq!(tensor.index(&[0, 0]).unwrap(), 1.0);
        assert_eq!(tensor.index(&[0, 1]).unwrap(), 2.0);
        assert_eq!(tensor.index(&[1, 0]).unwrap(), 3.0);
        assert_eq!(tensor.index(&[1, 1]).unwrap(), 4.0);
    }

    #[test]
    fn test_set() {
        let mut tensor = CpuTensor::from_data(vec![1.0, 2.0, 3.0, 4.0], vec![2, 2]).unwrap();
        tensor.set(&[0, 1], 99.0).unwrap();
        assert_eq!(tensor.index(&[0, 1]).unwrap(), 99.0);
        assert_eq!(tensor.to_vec(), vec![1.0, 99.0, 3.0, 4.0]);
    }

    #[test]
    fn test_to_bytes() {
        let tensor = CpuTensor::from_data(vec![1.0, 2.0, 3.0], vec![3]).unwrap();
        let bytes = tensor.to_bytes();
        assert_eq!(bytes.len(), 12); // 3 * 4 bytes per f32

        // Convert back and verify
        let restored = unsafe {
            let float_ptr = bytes.as_ptr() as *const f32;
            std::slice::from_raw_parts(float_ptr, 3)
        };
        assert_eq!(restored, &[1.0, 2.0, 3.0]);
    }

    #[test]
    fn test_is_contiguous() {
        let tensor = CpuTensor::zeros(vec![2, 3]).unwrap();
        assert!(tensor.is_contiguous());
    }

    #[test]
    fn test_size_in_bytes() {
        let tensor = CpuTensor::zeros(vec![2, 3, 4]).unwrap();
        assert_eq!(tensor.size_in_bytes(), 2 * 3 * 4 * 4); // 24 elements * 4 bytes
    }

    #[test]
    fn test_broadcast_to() {
        let tensor = CpuTensor::from_data(vec![1.0, 2.0], vec![2]).unwrap();
        let broadcasted = tensor.broadcast_to(vec![2, 2]).unwrap();
        assert_eq!(broadcasted.shape(), &[2, 2]);
        // First row should be [1, 2], second row should also be [1, 2]
        assert_eq!(broadcasted.to_vec(), vec![1.0, 2.0, 1.0, 2.0]);
    }

    #[test]
    fn test_map() {
        let tensor = CpuTensor::from_data(vec![1.0, 2.0, 3.0], vec![3]).unwrap();
        let result = tensor.map(|x| x * 2.0);
        assert_eq!(result.to_vec(), vec![2.0, 4.0, 6.0]);
    }

    #[test]
    fn test_abs() {
        let tensor = CpuTensor::from_data(vec![-1.0, 2.0, -3.0], vec![3]).unwrap();
        let result = tensor.abs();
        assert_eq!(result.to_vec(), vec![1.0, 2.0, 3.0]);
    }

    #[test]
    fn test_square() {
        let tensor = CpuTensor::from_data(vec![1.0, 2.0, 3.0], vec![3]).unwrap();
        let result = tensor.square();
        assert_eq!(result.to_vec(), vec![1.0, 4.0, 9.0]);
    }

    #[test]
    fn test_sqrt() {
        let tensor = CpuTensor::from_data(vec![1.0, 4.0, 9.0], vec![3]).unwrap();
        let result = tensor.sqrt();
        assert!((result.index(&[0]).unwrap() - 1.0).abs() < 1e-5);
        assert!((result.index(&[1]).unwrap() - 2.0).abs() < 1e-5);
        assert!((result.index(&[2]).unwrap() - 3.0).abs() < 1e-5);
    }

    #[test]
    fn test_log() {
        let tensor = CpuTensor::from_data(vec![1.0, 2.0, 3.0], vec![3]).unwrap();
        let result = tensor.log();
        assert!((result.index(&[0]).unwrap() - 0.0).abs() < 1e-5);
        assert!((result.index(&[1]).unwrap() - 2.0_f32.ln()).abs() < 1e-5);
        assert!((result.index(&[2]).unwrap() - 3.0_f32.ln()).abs() < 1e-5);
    }

    #[test]
    fn test_exp() {
        let tensor = CpuTensor::from_data(vec![0.0, 1.0], vec![2]).unwrap();
        let result = tensor.exp();
        assert!((result.index(&[0]).unwrap() - 1.0).abs() < 1e-5);
        assert!((result.index(&[1]).unwrap() - 2.7182818).abs() < 1e-5);
    }
}
