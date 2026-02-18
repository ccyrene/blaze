```path/to/blaze/crates/blaze-core/src/ops/reduce.rs//! Reduction Operations
//!
//! This module contains implementations of reduction operations that
//! compute scalar or reduced-dimension values from tensors.

use ndarray::{ArrayD, Axis, Zip};
use std::iter::FromIterator;

use super::ExecutableOp;

/// Reduce sum along specified dimensions
#[derive(Debug, Clone)]
pub struct ReduceSumOp {
    pub dims: Vec<usize>,
    pub keepdim: bool,
}

impl ReduceSumOp {
    pub fn new(dims: Vec<usize>, keepdim: bool) -> Self {
        Self { dims, keepdim }
    }
}

impl ExecutableOp for ReduceSumOp {
    fn name(&self) -> &str {
        "ReduceSum"
    }

    fn num_inputs(&self) -> usize {
        1
    }

    fn num_outputs(&self) -> usize {
        1
    }

    fn infer_output_shapes(&self, input_shapes: &[&[usize]]) -> Result<Vec<Vec<usize>>, String> {
        if input_shapes.len() != 1 {
            return Err(format!("ReduceSum expects 1 input, got {}", input_shapes.len()));
        }

        let input_shape = input_shapes[0];
        let mut output_shape = input_shape.to_vec();

        if self.dims.is_empty() {
            // Reduce all dimensions
            if self.keepdim {
                output_shape = vec![1; input_shape.len()];
            } else {
                output_shape = vec![1];
            }
        } else {
            // Reduce specified dimensions
            for &dim in &self.dims {
                if dim >= input_shape.len() {
                    return Err(format!(
                        "Dimension {} out of bounds for tensor with rank {}",
                        dim,
                        input_shape.len()
                    ));
                }
                if self.keepdim {
                    output_shape[dim] = 1;
                } else {
                    output_shape[dim] = 0;
                }
            }
            if !self.keepdim {
                output_shape.retain(|&x| x > 0);
            }
        }

        Ok(vec![output_shape])
    }

    fn execute(&self, inputs: &[&ArrayD<f32>]) -> Result<Vec<ArrayD<f32>>, String> {
        if inputs.len() != 1 {
            return Err(format!("ReduceSum expects 1 input, got {}", inputs.len()));
        }

        let input = inputs[0];

        if self.dims.is_empty() {
            // Sum all elements
            let sum = input.sum();
            if self.keepdim {
                let shape: Vec<usize> = input.shape().iter().map(|_| 1).collect();
                let mut output = ArrayD::zeros(shape);
                output.as_slice_mut().unwrap()[0] = sum;
                Ok(vec![output])
            } else {
                let output = ArrayD::from_elem(vec![1], sum);
                Ok(vec![output])
            }
        } else {
            // Sum along specified axes
            let mut result = input.clone();
            let mut axes = self.dims.clone();
            axes.sort();
            axes.reverse(); // Process from highest to lowest to maintain correct indices

            for (i, &axis) in axes.iter().enumerate() {
                let adjusted_axis = axis - i; // Adjust for previously removed axes
                if adjusted_axis < result.ndim() {
                    result = result.sum_axis(Axis(adjusted_axis));
                }
            }

            if self.keepdim {
                // Add dimensions of size 1 back
                let mut output_shape = input.shape().to_vec();
                for &dim in &self.dims {
                    if dim < output_shape.len() {
                        output_shape[dim] = 1;
                    }
                }
                result = result.into_shape(output_shape).map_err(|e| e.to_string())?;
            }

            Ok(vec![result])
        }
    }
}

/// Reduce mean along specified dimensions
#[derive(Debug, Clone)]
pub struct ReduceMeanOp {
    pub dims: Vec<usize>,
    pub keepdim: bool,
}

impl ReduceMeanOp {
    pub fn new(dims: Vec<usize>, keepdim: bool) -> Self {
        Self { dims, keepdim }
    }
}

impl ExecutableOp for ReduceMeanOp {
    fn name(&self) -> &str {
        "ReduceMean"
    }

    fn num_inputs(&self) -> usize {
        1
    }

    fn num_outputs(&self) -> usize {
        1
    }

    fn infer_output_shapes(&self, input_shapes: &[&[usize]]) -> Result<Vec<Vec<usize>>, String> {
        if input_shapes.len() != 1 {
            return Err(format!("ReduceMean expects 1 input, got {}", input_shapes.len()));
        }

        let input_shape = input_shapes[0];
        let mut output_shape = input_shape.to_vec();

        if self.dims.is_empty() {
            // Reduce all dimensions
            if self.keepdim {
                output_shape = vec![1; input_shape.len()];
            } else {
                output_shape = vec![1];
            }
        } else {
            // Reduce specified dimensions
            for &dim in &self.dims {
                if dim >= input_shape.len() {
                    return Err(format!(
                        "Dimension {} out of bounds for tensor with rank {}",
                        dim,
                        input_shape.len()
                    ));
                }
                if self.keepdim {
                    output_shape[dim] = 1;
                } else {
                    output_shape[dim] = 0;
                }
            }
            if !self.keepdim {
                output_shape.retain(|&x| x > 0);
            }
        }

        Ok(vec![output_shape])
    }

    fn execute(&self, inputs: &[&ArrayD<f32>]) -> Result<Vec<ArrayD<f32>>, String> {
        if inputs.len() != 1 {
            return Err(format!("ReduceMean expects 1 input, got {}", inputs.len()));
        }

        let input = inputs[0];

        if self.dims.is_empty() {
            // Mean of all elements
            let mean = input.mean().unwrap_or(0.0);
            if self.keepdim {
                let shape: Vec<usize> = input.shape().iter().map(|_| 1).collect();
                let mut output = ArrayD::zeros(shape);
                output.as_slice_mut().unwrap()[0] = mean;
                Ok(vec![output])
            } else {
                let output = ArrayD::from_elem(vec![1], mean);
                Ok(vec![output])
            }
        } else {
            // Mean along specified axes
            let mut result = input.clone();
            let mut axes = self.dims.clone();
            axes.sort();
            axes.reverse(); // Process from highest to lowest

            for (i, &axis) in axes.iter().enumerate() {
                let adjusted_axis = axis - i;
                if adjusted_axis < result.ndim() {
                    let sum = result.sum_axis(Axis(adjusted_axis));
                    let count = input.shape()[axis] as f32;
                    result = sum.mapv(|x| x / count);
                }
            }

            if self.keepdim {
                let mut output_shape = input.shape().to_vec();
                for &dim in &self.dims {
                    if dim < output_shape.len() {
                        output_shape[dim] = 1;
                    }
                }
                result = result.into_shape(output_shape).map_err(|e| e.to_string())?;
            }

            Ok(vec![result])
        }
    }
}

/// Reduce max along specified dimensions
#[derive(Debug, Clone)]
pub struct ReduceMaxOp {
    pub dims: Vec<usize>,
    pub keepdim: bool,
}

impl ReduceMaxOp {
    pub fn new(dims: Vec<usize>, keepdim: bool) -> Self {
        Self { dims, keepdim }
    }
}

impl ExecutableOp for ReduceMaxOp {
    fn name(&self) -> &str {
        "ReduceMax"
    }

    fn num_inputs(&self) -> usize {
        1
    }

    fn num_outputs(&self) -> usize {
        1
    }

    fn infer_output_shapes(&self, input_shapes: &[&[usize]]) -> Result<Vec<Vec<usize>>, String> {
        if input_shapes.len() != 1 {
            return Err(format!("ReduceMax expects 1 input, got {}", input_shapes.len()));
        }

        let input_shape = input_shapes[0];
        let mut output_shape = input_shape.to_vec();

        if self.dims.is_empty() {
            if self.keepdim {
                output_shape = vec![1; input_shape.len()];
            } else {
                output_shape = vec![1];
            }
        } else {
            for &dim in &self.dims {
                if dim >= input_shape.len() {
                    return Err(format!(
                        "Dimension {} out of bounds for tensor with rank {}",
                        dim,
                        input_shape.len()
                    ));
                }
                if self.keepdim {
                    output_shape[dim] = 1;
                } else {
                    output_shape[dim] = 0;
                }
            }
            if !self.keepdim {
                output_shape.retain(|&x| x > 0);
            }
        }

        Ok(vec![output_shape])
    }

    fn execute(&self, inputs: &[&ArrayD<f32>]) -> Result<Vec<ArrayD<f32>>, String> {
        if inputs.len() != 1 {
            return Err(format!("ReduceMax expects 1 input, got {}", inputs.len()));
        }

        let input = inputs[0];

        if self.dims.is_empty() {
            // Max of all elements
            let max = input.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
            if self.keepdim {
                let shape: Vec<usize> = input.shape().iter().map(|_| 1).collect();
                let mut output = ArrayD::zeros(shape);
                output.as_slice_mut().unwrap()[0] = max;
                Ok(vec![output])
            } else {
                let output = ArrayD::from_elem(vec![1], max);
                Ok(vec![output])
            }
        } else {
            // Max along specified axes
            let mut result = input.clone();
            let mut axes = self.dims.clone();
            axes.sort();
            axes.reverse();

            for (i, &axis) in axes.iter().enumerate() {
                let adjusted_axis = axis - i;
                if adjusted_axis < result.ndim() {
                    result = result.fold_axis(Axis(adjusted_axis), f32::NEG_INFINITY, |&a, &b| a.max(b));
                }
            }

            if self.keepdim {
                let mut output_shape = input.shape().to_vec();
                for &dim in &self.dims {
                    if dim < output_shape.len() {
                        output_shape[dim] = 1;
                    }
                }
                result = result.into_shape(output_shape).map_err(|e| e.to_string())?;
            }

            Ok(vec![result])
        }
    }
}

/// Reduce min along specified dimensions
#[derive(Debug, Clone)]
pub struct ReduceMinOp {
    pub dims: Vec<usize>,
    pub keepdim: bool,
}

impl ReduceMinOp {
    pub fn new(dims: Vec<usize>, keepdim: bool) -> Self {
        Self { dims, keepdim }
    }
}

impl ExecutableOp for ReduceMinOp {
    fn name(&self) -> &str {
        "ReduceMin"
    }

    fn num_inputs(&self) -> usize {
        1
    }

    fn num_outputs(&self) -> usize {
        1
    }

    fn infer_output_shapes(&self, input_shapes: &[&[usize]]) -> Result<Vec<Vec<usize>>, String> {
        if input_shapes.len() != 1 {
            return Err(format!("ReduceMin expects 1 input, got {}", input_shapes.len()));
        }

        let input_shape = input_shapes[0];
        let mut output_shape = input_shape.to_vec();

        if self.dims.is_empty() {
            if self.keepdim {
                output_shape = vec![1; input_shape.len()];
            } else {
                output_shape = vec![1];
            }
        } else {
            for &dim in &self.dims {
                if dim >= input_shape.len() {
                    return Err(format!(
                        "Dimension {} out of bounds for tensor with rank {}",
                        dim,
                        input_shape.len()
                    ));
                }
                if self.keepdim {
                    output_shape[dim] = 1;
                } else {
                    output_shape[dim] = 0;
                }
            }
            if !self.keepdim {
                output_shape.retain(|&x| x > 0);
            }
        }

        Ok(vec![output_shape])
    }

    fn execute(&self, inputs: &[&ArrayD<f32>]) -> Result<Vec<ArrayD<f32>>, String> {
        if inputs.len() != 1 {
            return Err(format!("ReduceMin expects 1 input, got {}", inputs.len()));
        }

        let input = inputs[0];

        if self.dims.is_empty() {
            // Min of all elements
            let min = input.iter().cloned().fold(f32::INFINITY, f32::min);
            if self.keepdim {
                let shape: Vec<usize> = input.shape().iter().map(|_| 1).collect();
                let mut output = ArrayD::zeros(shape);
                output.as_slice_mut().unwrap()[0] = min;
                Ok(vec![output])
            } else {
                let output = ArrayD::from_elem(vec![1], min);
                Ok(vec![output])
            }
        } else {
            // Min along specified axes
            let mut result = input.clone();
            let mut axes = self.dims.clone();
            axes.sort();
            axes.reverse();

            for (i, &axis) in axes.iter().enumerate() {
                let adjusted_axis = axis - i;
                if adjusted_axis < result.ndim() {
                    result = result.fold_axis(Axis(adjusted_axis), f32::INFINITY, |&a, &b| a.min(b));
                }
            }

            if self.keepdim {
                let mut output_shape = input.shape().to_vec();
                for &dim in &self.dims {
                    if dim < output_shape.len() {
                        output_shape[dim] = 1;
                    }
                }
                result = result.into_shape(output_shape).map_err(|e| e.to_string())?;
            }

            Ok(vec![result])
        }
    }
}

/// ArgMax: returns indices of maximum values along a dimension
#[derive(Debug, Clone)]
pub struct ArgMaxOp {
    pub dim: usize,
    pub keepdim: bool,
}

impl ArgMaxOp {
    pub fn new(dim: usize, keepdim: bool) -> Self {
        Self { dim, keepdim }
    }
}

impl ExecutableOp for ArgMaxOp {
    fn name(&self) -> &str {
        "ArgMax"
    }

    fn num_inputs(&self) -> usize {
        1
    }

    fn num_outputs(&self) -> usize {
        1
    }

    fn infer_output_shapes(&self, input_shapes: &[&[usize]]) -> Result<Vec<Vec<usize>>, String> {
        if input_shapes.len() != 1 {
            return Err(format!("ArgMax expects 1 input, got {}", input_shapes.len()));
        }

        let input_shape = input_shapes[0];
        if self.dim >= input_shape.len() {
            return Err(format!(
                "Dimension {} out of bounds for tensor with rank {}",
                self.dim,
                input_shape.len()
            ));
        }

        let mut output_shape = input_shape.to_vec();
        if self.keepdim {
            output_shape[self.dim] = 1;
        } else {
            output_shape.remove(self.dim);
        }

        Ok(vec![output_shape])
    }

    fn execute(&self, inputs: &[&ArrayD<f32>]) -> Result<Vec<ArrayD<f32>>, String> {
        if inputs.len() != 1 {
            return Err(format!("ArgMax expects 1 input, got {}", inputs.len()));
        }

        let input = inputs[0];

        // Use ndarray's argmax_axis
        let mut indices = input.map_axis(Axis(self.dim), |view| {
            view.iter()
                .enumerate()
                .max_by(|(_, a), (_, b)| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal))
                .map(|(i, _)| i as f32)
                .unwrap_or(0.0)
        });

        if self.keepdim {
            let mut output_shape = input.shape().to_vec();
            output_shape[self.dim] = 1;
            indices = indices.into_shape(output_shape).map_err(|e| e.to_string())?;
        }

        Ok(vec![indices])
    }
}

/// ArgMin: returns indices of minimum values along a dimension
#[derive(Debug, Clone)]
pub struct ArgMinOp {
    pub dim: usize,
    pub keepdim: bool,
}

impl ArgMinOp {
    pub fn new(dim: usize, keepdim: bool) -> Self {
        Self { dim, keepdim }
    }
}

impl ExecutableOp for ArgMinOp {
    fn name(&self) -> &str {
        "ArgMin"
    }

    fn num_inputs(&self) -> usize {
        1
    }

    fn num_outputs(&self) -> usize {
        1
    }

    fn infer_output_shapes(&self, input_shapes: &[&[usize]]) -> Result<Vec<Vec<usize>>, String> {
        if input_shapes.len() != 1 {
            return Err(format!("ArgMin expects 1 input, got {}", input_shapes.len()));
        }

        let input_shape = input_shapes[0];
        if self.dim >= input_shape.len() {
            return Err(format!(
                "Dimension {} out of bounds for tensor with rank {}",
                self.dim,
                input_shape.len()
            ));
        }

        let mut output_shape = input_shape.to_vec();
        if self.keepdim {
            output_shape[self.dim] = 1;
        } else {
            output_shape.remove(self.dim);
        }

        Ok(vec![output_shape])
    }

    fn execute(&self, inputs: &[&ArrayD<f32>]) -> Result<Vec<ArrayD<f32>>, String> {
        if inputs.len() != 1 {
            return Err(format!("ArgMin expects 1 input, got {}", inputs.len()));
        }

        let input = inputs[0];

        let mut indices = input.map_axis(Axis(self.dim), |view| {
            view.iter()
                .enumerate()
                .min_by(|(_, a), (_, b)| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal))
                .map(|(i, _)| i as f32)
                .unwrap_or(0.0)
        });

        if self.keepdim {
            let mut output_shape = input.shape().to_vec();
            output_shape[self.dim] = 1;
            indices = indices.into_shape(output_shape).map_err(|e| e.to_string())?;
        }

        Ok(vec![indices])
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::arr2;

    #[test]
    fn test_reduce_sum_all() {
        let op = ReduceSumOp::new(vec![], false);
        let input = arr2(&[[1.0, 2.0], [3.0, 4.0]]).into_dyn();
        let result = op.execute(&[&input]).unwrap();
        assert_eq!(result[0].len(), 1);
        assert_eq!(result[0][[]], 10.0);
    }

    #[test]
    fn test_reduce_sum_axis() {
        let op = ReduceSumOp::new(vec![0], false);
        let input = arr2(&[[1.0, 2.0], [3.0, 4.0]]).into_dyn();
        let result = op.execute(&[&input]).unwrap();
        let expected = ndarray::Array1::from_vec(vec![4.0, 6.0]).into_dyn();
        assert_eq!(result[0], expected);
    }

    #[test]
    fn test_reduce_sum_axis_keepdim() {
        let op = ReduceSumOp::new(vec![1], true);
        let input = arr2(&[[1.0, 2.0], [3.0, 4.0]]).into_dyn();
        let result = op.execute(&[&input]).unwrap();
        let expected = arr2(&[[3.0], [7.0]]).into_dyn();
        assert_eq!(result[0], expected);
    }

    #[test]
    fn test_reduce_mean_all() {
        let op = ReduceMeanOp::new(vec![], false);
        let input = arr2(&[[1.0, 2.0], [3.0, 4.0]]).into_dyn();
        let result = op.execute(&[&input]).unwrap();
        assert_eq!(result[0][[]], 2.5);
    }

    #[test]
    fn test_reduce_mean_axis() {
        let op = ReduceMeanOp::new(vec![0], false);
        let input = arr2(&[[1.0, 2.0], [3.0, 4.0]]).into_dyn();
        let result = op.execute(&[&input]).unwrap();
        let expected = ndarray::Array1::from_vec(vec![2.0, 3.0]).into_dyn();
        assert_eq!(result[0], expected);
    }

    #[test]
    fn test_reduce_max_all() {
        let op = ReduceMaxOp::new(vec![], false);
        let input = arr2(&[[1.0, 2.0], [3.0, 4.0]]).into_dyn();
        let result = op.execute(&[&input]).unwrap();
        assert_eq!(result[0][[]], 4.0);
    }

    #[test]
    fn test_reduce_max_axis() {
        let op = ReduceMaxOp::new(vec![0], false);
        let input = arr2(&[[1.0, 2.0], [3.0, 4.0]]).into_dyn();
        let result = op.execute(&[&input]).unwrap();
        let expected = ndarray::Array1::from_vec(vec![3.0, 4.0]).into_dyn();
        assert_eq!(result[0], expected);
    }

    #[test]
    fn test_reduce_min_all() {
        let op = ReduceMinOp::new(vec![], false);
        let input = arr2(&[[1.0, 2.0], [3.0, 4.0]]).into_dyn();
        let result = op.execute(&[&input]).unwrap();
        assert_eq!(result[0][[]], 1.0);
    }

    #[test]
    fn test_reduce_min_axis() {
        let op = ReduceMinOp::new(vec![1], false);
        let input = arr2(&[[1.0, 2.0], [3.0, 4.0]]).into_dyn();
        let result = op.execute(&[&input]).unwrap();
        let expected = ndarray::Array1::from_vec(vec![1.0, 3.0]).into_dyn();
        assert_eq!(result[0], expected);
    }

    #[test]
    fn test_argmax_axis() {
        let op = ArgMaxOp::new(0, false);
        let input = arr2(&[[1.0, 2.0], [3.0, 4.0]]).into_dyn();
        let result = op.execute(&[&input]).unwrap();
        let expected = ndarray::Array1::from_vec(vec![1.0, 1.0]).into_dyn();
        assert_eq!(result[0], expected);
    }

    #[test]
    fn test_argmax_axis_keepdim() {
        let op = ArgMaxOp::new(1, true);
        let input = arr2(&[[1.0, 2.0], [3.0, 4.0]]).into_dyn();
        let result = op.execute(&[&input]).unwrap();
        let expected = arr2(&[[1.0], [1.0]]).into_dyn();
        assert_eq!(result[0], expected);
    }

    #[test]
    fn test_argmin_axis() {
        let op = ArgMinOp::new(1, false);
        let input = arr2(&[[1.0, 2.0], [3.0, 0.0]]).into_dyn();
        let result = op.execute(&[&input]).unwrap();
        let expected = ndarray::Array1::from_vec(vec![0.0, 1.0]).into_dyn();
        assert_eq!(result[0], expected);
    }

    #[test]
    fn test_infer_output_shapes() {
        let op = ReduceSumOp::new(vec![0], false);
        let shapes = vec![&[3, 4, 5][..]];
        let result = op.infer_output_shapes(&shapes).unwrap();
        assert_eq!(result, vec![vec![4, 5]]);

        let op2 = ReduceMeanOp::new(vec![1], true);
        let result2 = op2.infer_output_shapes(&shapes).unwrap();
        assert_eq!(result2, vec![vec![3, 1, 5]]);
    }

    #[test]
    fn test_out_of_bounds_dim() {
        let op = ReduceSumOp::new(vec![5], false);
        let input = arr2(&[[1.0, 2.0], [3.0, 4.0]]).into_dyn();
        let result = op.execute(&[&input]);
        assert!(result.is_err());
    }

    #[test]
    fn test_multiple_dims_reduction() {
        let op = ReduceSumOp::new(vec![0, 1], false);
        let input = arr2(&[[1.0, 2.0], [3.0, 4.0]]).into_dyn();
        let result = op.execute(&[&input]).unwrap();
        assert_eq!(result[0].len(), 1);
        assert_eq!(result[0][[]], 10.0);
    }
}
