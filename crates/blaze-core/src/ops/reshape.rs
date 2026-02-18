```path/to/blaze/crates/blaze-core/src/ops/reshape.rs//! Tensor Reshape Operations
//!
//! This module contains implementations of tensor shape manipulation operations
//! such as reshape, flatten, transpose, squeeze, and unsqueeze.

use ndarray::{ArrayD, Axis, Dim};
use std::convert::TryFrom;

use super::ExecutableOp;

/// Attributes for Reshape operation
#[derive(Debug, Clone)]
pub struct ReshapeAttrs {
    /// Target shape (may contain -1 for inferred dimension)
    pub shape: Vec<isize>,
}

impl ReshapeAttrs {
    pub fn new(shape: Vec<isize>) -> Self {
        Self { shape }
    }
}

/// Reshape operation: changes the shape of a tensor without changing the data
#[derive(Debug, Clone)]
pub struct ReshapeOp {
    pub attrs: ReshapeAttrs,
}

impl ReshapeOp {
    pub fn new(shape: Vec<isize>) -> Self {
        Self {
            attrs: ReshapeAttrs::new(shape),
        }
    }
}

impl ExecutableOp for ReshapeOp {
    fn name(&self) -> &str {
        "Reshape"
    }

    fn num_inputs(&self) -> usize {
        1
    }

    fn num_outputs(&self) -> usize {
        1
    }

    fn infer_output_shapes(&self, input_shapes: &[&[usize]]) -> Result<Vec<Vec<usize>>, String> {
        if input_shapes.len() != 1 {
            return Err(format!(
                "Reshape expects 1 input, got {}",
                input_shapes.len()
            ));
        }

        let input_shape = input_shapes[0];
        let target_shape = &self.attrs.shape;

        // Calculate total number of elements in input
        let total_elements: usize = input_shape.iter().product();

        // Resolve -1 in target shape
        let mut output_shape = Vec::new();
        let mut inferred_dim_idx = None;

        for (i, &dim) in target_shape.iter().enumerate() {
            if dim == -1 {
                if inferred_dim_idx.is_some() {
                    return Err(
                        "Reshape: only one dimension can be inferred (-1)".to_string(),
                    );
                }
                inferred_dim_idx = Some(i);
                output_shape.push(0); // Placeholder
            } else if dim < 0 {
                return Err(format!(
                    "Reshape: invalid dimension size {} (negative values other than -1 are not allowed)",
                    dim
                ));
            } else {
                output_shape.push(dim as usize);
            }
        }

        // Calculate inferred dimension
        if let Some(idx) = inferred_dim_idx {
            let known_size: usize = output_shape.iter().filter(|&&x| x != 0).product();
            if total_elements % known_size != 0 {
                return Err(format!(
                    "Reshape: cannot infer dimension. Total elements {} cannot be evenly divided by known product {}",
                    total_elements,
                    known_size
                ));
            }
            output_shape[idx] = total_elements / known_size;
        } else {
            // Verify shapes match
            let target_total: usize = output_shape.iter().product();
            if target_total != total_elements {
                return Err(format!(
                    "Reshape: shape mismatch. Input has {} elements but target shape has {} elements",
                    total_elements,
                    target_total
                ));
            }
        }

        Ok(vec![output_shape])
    }

    fn execute(&self, inputs: &[&ArrayD<f32>]) -> Result<Vec<ArrayD<f32>>, String> {
        if inputs.len() != 1 {
            return Err(format!(
                "Reshape expects 1 input, got {}",
                inputs.len()
            ));
        }

        let input = inputs[0];
        let output_shape = self.infer_output_shapes(&[input.shape()])?[0].clone();

        // Convert to f32 vector for reshaping
        let data = input.as_slice().unwrap().to_vec();
        let output = ArrayD::from_shape_vec(output_shape, data)
            .map_err(|e| format!("Reshape failed: {}", e))?;

        Ok(vec![output])
    }
}

/// Attributes for Flatten operation
#[derive(Debug, Clone)]
pub struct FlattenAttrs {
    /// Start dimension for flattening (inclusive)
    pub start_dim: usize,
    /// End dimension for flattening (inclusive)
    pub end_dim: usize,
}

impl FlattenAttrs {
    pub fn new(start_dim: usize, end_dim: usize) -> Self {
        Self {
            start_dim,
            end_dim,
        }
    }
}

impl Default for FlattenAttrs {
    fn default() -> Self {
        Self {
            start_dim: 1,
            end_dim: usize::MAX,
        }
    }
}

/// Flatten operation: flattens a range of dimensions into a single dimension
#[derive(Debug, Clone)]
pub struct FlattenOp {
    pub attrs: FlattenAttrs,
}

impl FlattenOp {
    pub fn new(start_dim: usize, end_dim: usize) -> Self {
        Self {
            attrs: FlattenAttrs::new(start_dim, end_dim),
        }
    }
}

impl Default for FlattenOp {
    fn default() -> Self {
        Self {
            attrs: FlattenAttrs::default(),
        }
    }
}

impl ExecutableOp for FlattenOp {
    fn name(&self) -> &str {
        "Flatten"
    }

    fn num_inputs(&self) -> usize {
        1
    }

    fn num_outputs(&self) -> usize {
        1
    }

    fn infer_output_shapes(&self, input_shapes: &[&[usize]]) -> Result<Vec<Vec<usize>>, String> {
        if input_shapes.len() != 1 {
            return Err(format!(
                "Flatten expects 1 input, got {}",
                input_shapes.len()
            ));
        }

        let input_shape = input_shapes[0];
        let rank = input_shape.len();

        if rank == 0 {
            return Ok(vec![vec![1]]);
        }

        let start_dim = if self.attrs.start_dim < 0 {
            (rank as isize + self.attrs.start_dim as isize) as usize
        } else {
            self.attrs.start_dim.min(rank - 1)
        };

        let end_dim = if self.attrs.end_dim >= rank {
            rank - 1
        } else if self.attrs.end_dim < 0 {
            (rank as isize + self.attrs.end_dim as isize) as usize
        } else {
            self.attrs.end_dim
        };

        if start_dim > end_dim {
            return Err(format!(
                "Flatten: start_dim {} must be <= end_dim {}",
                start_dim, end_dim
            ));
        }

        let mut output_shape = Vec::new();
        output_shape.extend_from_slice(&input_shape[..start_dim]);

        // Calculate flattened dimension
        let flattened_size: usize = input_shape[start_dim..=end_dim].iter().product();
        output_shape.push(flattened_size);

        output_shape.extend_from_slice(&input_shape[end_dim + 1..]);

        Ok(vec![output_shape])
    }

    fn execute(&self, inputs: &[&ArrayD<f32>]) -> Result<Vec<ArrayD<f32>>, String> {
        if inputs.len() != 1 {
            return Err(format!(
                "Flatten expects 1 input, got {}",
                inputs.len()
            ));
        }

        let input = inputs[0];
        let output_shape = self.infer_output_shapes(&[input.shape()])?[0].clone();

        // Convert to flat vector and reshape
        let data = input.as_slice().unwrap().to_vec();
        let output = ArrayD::from_shape_vec(output_shape, data)
            .map_err(|e| format!("Flatten failed: {}", e))?;

        Ok(vec![output])
    }
}

/// Transpose operation: swaps two dimensions of a tensor
#[derive(Debug, Clone)]
pub struct TransposeOp {
    /// First dimension to swap
    pub dim0: usize,
    /// Second dimension to swap
    pub dim1: usize,
}

impl TransposeOp {
    pub fn new(dim0: usize, dim1: usize) -> Self {
        Self { dim0, dim1 }
    }
}

impl ExecutableOp for TransposeOp {
    fn name(&self) -> &str {
        "Transpose"
    }

    fn num_inputs(&self) -> usize {
        1
    }

    fn num_outputs(&self) -> usize {
        1
    }

    fn infer_output_shapes(&self, input_shapes: &[&[usize]]) -> Result<Vec<Vec<usize>>, String> {
        if input_shapes.len() != 1 {
            return Err(format!(
                "Transpose expects 1 input, got {}",
                input_shapes.len()
            ));
        }

        let input_shape = input_shapes[0];
        let rank = input_shape.len();

        if rank < 2 {
            return Err(format!(
                "Transpose requires input with at least 2 dimensions, got {}",
                rank
            ));
        }

        let dim0 = self.dim0.min(rank - 1);
        let dim1 = self.dim1.min(rank - 1);

        let mut output_shape = input_shape.to_vec();
        output_shape.swap(dim0, dim1);

        Ok(vec![output_shape])
    }

    fn execute(&self, inputs: &[&ArrayD<f32>]) -> Result<Vec<ArrayD<f32>>, String> {
        if inputs.len() != 1 {
            return Err(format!(
                "Transpose expects 1 input, got {}",
                inputs.len()
            ));
        }

        let input = inputs[0];
        let rank = input.ndim();

        if rank < 2 {
            return Err(format!(
                "Transpose requires input with at least 2 dimensions, got {}",
                rank
            ));
        }

        let dim0 = Dim::from(self.dim0.min(rank - 1));
        let dim1 = Dim::from(self.dim1.min(rank - 1));

        let output = input.clone().swap_axes(dim0, dim1);

        Ok(vec![output])
    }
}

/// Squeeze operation: removes dimensions of size 1
#[derive(Debug, Clone)]
pub struct SqueezeOp {
    /// Dimension to squeeze (None to squeeze all dimensions of size 1)
    pub dim: Option<usize>,
}

impl SqueezeOp {
    pub fn new(dim: Option<usize>) -> Self {
        Self { dim }
    }

    /// Creates a SqueezeOp that removes all dimensions of size 1
    pub fn all() -> Self {
        Self { dim: None }
    }

    /// Creates a SqueezeOp that removes a specific dimension
    pub fn at(dim: usize) -> Self {
        Self { dim: Some(dim) }
    }
}

impl ExecutableOp for SqueezeOp {
    fn name(&self) -> &str {
        "Squeeze"
    }

    fn num_inputs(&self) -> usize {
        1
    }

    fn num_outputs(&self) -> usize {
        1
    }

    fn infer_output_shapes(&self, input_shapes: &[&[usize]]) -> Result<Vec<Vec<usize>>, String> {
        if input_shapes.len() != 1 {
            return Err(format!(
                "Squeeze expects 1 input, got {}",
                input_shapes.len()
            ));
        }

        let input_shape = input_shapes[0];
        let rank = input_shape.len();

        if let Some(dim) = self.dim {
            if dim >= rank {
                return Err(format!(
                    "Squeeze: dimension {} is out of bounds for tensor with rank {}",
                    dim, rank
                ));
            }
            if input_shape[dim] != 1 {
                return Err(format!(
                    "Squeeze: cannot squeeze dimension {} of size {} (must be 1)",
                    dim, input_shape[dim]
                ));
            }
            // Remove the dimension
            let mut output_shape = input_shape.to_vec();
            output_shape.remove(dim);
            Ok(vec![output_shape])
        } else {
            // Remove all dimensions of size 1
            let output_shape: Vec<usize> = input_shape.iter().filter(|&&x| x != 1).cloned().collect();
            if output_shape.is_empty() {
                // Scalar result
                Ok(vec![vec![]])
            } else {
                Ok(vec![output_shape])
            }
        }
    }

    fn execute(&self, inputs: &[&ArrayD<f32>]) -> Result<Vec<ArrayD<f32>>, String> {
        if inputs.len() != 1 {
            return Err(format!(
                "Squeeze expects 1 input, got {}",
                inputs.len()
            ));
        }

        let input = inputs[0];
        let rank = input.ndim();

        if let Some(dim) = self.dim {
            if dim >= rank {
                return Err(format!(
                    "Squeeze: dimension {} is out of bounds for tensor with rank {}",
                    dim, rank
                ));
            }

            let axis = Axis(dim);
            let output = input.remove_axis(axis);
            Ok(vec![output.into_dyn()])
        } else {
            // Remove all axes of size 1
            let mut output = input.clone();
            for axis in (0..rank).rev() {
                if output.len_of(Axis(axis)) == 1 {
                    output.remove_axis(Axis(axis));
                }
            }
            Ok(vec![output])
        }
    }
}

/// Unsqueeze operation: adds a dimension of size 1 at the specified position
#[derive(Debug, Clone)]
pub struct UnsqueezeOp {
    /// Dimension at which to insert the new dimension
    pub dim: usize,
}

impl UnsqueezeOp {
    pub fn new(dim: usize) -> Self {
        Self { dim }
    }
}

impl ExecutableOp for UnsqueezeOp {
    fn name(&self) -> &str {
        "Unsqueeze"
    }

    fn num_inputs(&self) -> usize {
        1
    }

    fn num_outputs(&self) -> usize {
        1
    }

    fn infer_output_shapes(&self, input_shapes: &[&[usize]]) -> Result<Vec<Vec<usize>>, String> {
        if input_shapes.len() != 1 {
            return Err(format!(
                "Unsqueeze expects 1 input, got {}",
                input_shapes.len()
            ));
        }

        let input_shape = input_shapes[0];
        let rank = input_shape.len();

        let dim = if self.dim < 0 {
            (rank as isize + self.dim as isize + 1) as usize
        } else {
            self.dim.min(rank)
        };

        let mut output_shape = input_shape.to_vec();
        output_shape.insert(dim, 1);

        Ok(vec![output_shape])
    }

    fn execute(&self, inputs: &[&ArrayD<f32>]) -> Result<Vec<ArrayD<f32>>, String> {
        if inputs.len() != 1 {
            return Err(format!(
                "Unsqueeze expects 1 input, got {}",
                inputs.len()
            ));
        }

        let input = inputs[0];
        let rank = input.ndim();

        let dim = if self.dim < 0 {
            (rank as isize + self.dim as isize + 1) as usize
        } else {
            self.dim.min(rank)
        };

        let mut output_shape: Vec<usize> = input.shape().to_vec();
        output_shape.insert(dim, 1);

        // Reshape to add the dimension
        let data = input.as_slice().unwrap().to_vec();
        let output = ArrayD::from_shape_vec(output_shape, data)
            .map_err(|e| format!("Unsqueeze failed: {}", e))?;

        Ok(vec![output])
    }
}

/// Permute operation: permutes the dimensions according to a given order
#[derive(Debug, Clone)]
pub struct PermuteOp {
    /// Order of dimensions after permutation
    pub dims: Vec<usize>,
}

impl PermuteOp {
    pub fn new(dims: Vec<usize>) -> Self {
        Self { dims }
    }
}

impl ExecutableOp for PermuteOp {
    fn name(&self) -> &str {
        "Permute"
    }

    fn num_inputs(&self) -> usize {
        1
    }

    fn num_outputs(&self) -> usize {
        1
    }

    fn infer_output_shapes(&self, input_shapes: &[&[usize]]) -> Result<Vec<Vec<usize>>, String> {
        if input_shapes.len() != 1 {
            return Err(format!(
                "Permute expects 1 input, got {}",
                input_shapes.len()
            ));
        }

        let input_shape = input_shapes[0];
        let rank = input_shape.len();

        if self.dims.len() != rank {
            return Err(format!(
                "Permute: expected {} dimensions, got {}",
                rank,
                self.dims.len()
            ));
        }

        // Check that all dimensions are valid and unique
        let mut seen = vec![false; rank];
        for &dim in &self.dims {
            if dim >= rank {
                return Err(format!(
                    "Permute: dimension {} is out of bounds for tensor with rank {}",
                    dim, rank
                ));
            }
            if seen[dim] {
                return Err(format!(
                    "Permute: dimension {} appears multiple times in permutation",
                    dim
                ));
            }
            seen[dim] = true;
        }

        let output_shape: Vec<usize> = self.dims.iter().map(|&i| input_shape[i]).collect();

        Ok(vec![output_shape])
    }

    fn execute(&self, inputs: &[&ArrayD<f32>]) -> Result<Vec<ArrayD<f32>>, String> {
        if inputs.len() != 1 {
            return Err(format!(
                "Permute expects 1 input, got {}",
                inputs.len()
            ));
        }

        let input = inputs[0];
        let rank = input.ndim();

        if self.dims.len() != rank {
            return Err(format!(
                "Permute: expected {} dimensions, got {}",
                rank,
                self.dims.len()
            ));
        }

        // Permute by repeatedly swapping axes
        let mut output = input.clone();
        for (i, &dim) in self.dims.iter().enumerate() {
            if i != dim {
                output = output.swap_axes(Dim::from(i), Dim::from(dim));
            }
        }

        Ok(vec![output])
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::arr2, arr3, arr4;

    #[test]
    fn test_reshape_basic() {
        let op = ReshapeOp::new(vec![6]);
        let input = arr2(&[[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]).into_dyn();
        let result = op.execute(&[&input]).unwrap();
        let expected_shape = vec![6];
        assert_eq!(result[0].shape(), &expected_shape[..]);
        assert_eq!(result[0].as_slice().unwrap(), &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
    }

    #[test]
    fn test_reshape_inferred() {
        let op = ReshapeOp::new(vec![-1, 3]);
        let input = arr2(&[[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]).into_dyn();
        let result = op.execute(&[&input]).unwrap();
        assert_eq!(result[0].shape(), &[2, 3]);
    }

    #[test]
    fn test_reshape_invalid() {
        let op = ReshapeOp::new(vec![2, 4]); // Total 8 elements, but input has 6
        let input = arr2(&[[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]).into_dyn();
        let result = op.execute(&[&input]);
        assert!(result.is_err());
    }

    #[test]
    fn test_flatten_basic() {
        let op = FlattenOp::default();
        let input = arr3(&[
            [[1.0, 2.0], [3.0, 4.0]],
            [[5.0, 6.0], [7.0, 8.0]],
        ])
        .into_dyn();
        let result = op.execute(&[&input]).unwrap();
        assert_eq!(result[0].shape(), &[2, 8]);
    }

    #[test]
    fn test_flatten_range() {
        let op = FlattenOp::new(1, 2);
        let input = arr4(&[
            [
                [[1.0, 2.0], [3.0, 4.0]],
                [[5.0, 6.0], [7.0, 8.0]],
            ],
            [
                [[9.0, 10.0], [11.0, 12.0]],
                [[13.0, 14.0], [15.0, 16.0]],
            ],
        ])
        .into_dyn();
        let result = op.execute(&[&input]).unwrap();
        assert_eq!(result[0].shape(), &[2, 4, 2]);
    }

    #[test]
    fn test_transpose_2d() {
        let op = TransposeOp::new(0, 1);
        let input = arr2(&[[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]).into_dyn();
        let result = op.execute(&[&input]).unwrap();
        let expected = arr2(&[[1.0, 4.0], [2.0, 5.0], [3.0, 6.0]]).into_dyn();
        assert_eq!(result[0], expected);
    }

    #[test]
    fn test_transpose_3d() {
        let op = TransposeOp::new(1, 2);
        let input = arr3(&[
            [[1.0, 2.0], [3.0, 4.0]],
            [[5.0, 6.0], [7.0, 8.0]],
        ])
        .into_dyn();
        let result = op.execute(&[&input]).unwrap();
        assert_eq!(result[0].shape(), &[2, 2, 2]);
    }

    #[test]
    fn test_squeeze_specific() {
        let op = SqueezeOp::at(0);
        let input = ndarray::ArrayD::from_shape_vec(vec![1, 2, 3], vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]).unwrap();
        let result = op.execute(&[&input]).unwrap();
        assert_eq!(result[0].shape(), &[2, 3]);
    }

    #[test]
    fn test_squeeze_all() {
        let op = SqueezeOp::all();
        let input = ndarray::ArrayD::from_shape_vec(vec![1, 2, 1, 3], vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]).unwrap();
        let result = op.execute(&[&input]).unwrap();
        assert_eq!(result[0].shape(), &[2, 3]);
    }

    #[test]
    fn test_squeeze_invalid() {
        let op = SqueezeOp::at(1);
        let input = ndarray::ArrayD::from_shape_vec(vec![1, 2, 3], vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]).unwrap();
        let result = op.execute(&[&input]);
        assert!(result.is_err());
    }

    #[test]
    fn test_unsqueeze() {
        let op = UnsqueezeOp::new(0);
        let input = arr2(&[[1.0, 2.0], [3.0, 4.0]]).into_dyn();
        let result = op.execute(&[&input]).unwrap();
        assert_eq!(result[0].shape(), &[1, 2, 2]);
    }

    #[test]
    fn test_unsqueeze_negative() {
        let op = UnsqueezeOp::new(-1);
        let input = arr2(&[[1.0, 2.0], [3.0, 4.0]]).into_dyn();
        let result = op.execute(&[&input]).unwrap();
        assert_eq!(result[0].shape(), &[2, 2, 1]);
    }

    #[test]
    fn test_permute() {
        let op = PermuteOp::new(vec![2, 0, 1]);
        let input = arr3(&[
            [[1.0, 2.0], [3.0, 4.0]],
            [[5.0, 6.0], [7.0, 8.0]],
        ])
        .into_dyn();
        let result = op.execute(&[&input]).unwrap();
        assert_eq!(result[0].shape(), &[2, 2, 2]);
        // Check that the data is properly permuted
        assert_eq!(result[0][[0, 0, 0]], 1.0);
        assert_eq!(result[0][[1, 0, 0]], 5.0);
    }

    #[test]
    fn test_permute_invalid() {
        let op = PermuteOp::new(vec![0, 1]); // 3 dims, but only 2 in permutation
        let input = arr3(&[
            [[1.0, 2.0], [3.0, 4.0]],
            [[5.0, 6.0], [7.0, 8.0]],
        ])
        .into_dyn();
        let result = op.execute(&[&input]);
        assert!(result.is_err());
    }

    #[test]
    fn test_infer_output_shapes_reshape() {
        let op = ReshapeOp::new(vec![2, 3]);
        let shapes = vec![&[6][..]];
        let result = op.infer_output_shapes(&shapes).unwrap();
        assert_eq!(result, vec![vec![2, 3]]);
    }

    #[test]
    fn test_infer_output_shapes_flatten() {
        let op = FlattenOp::default();
        let shapes = vec![&[2, 3, 4][..]];
        let result = op.infer_output_shapes(&shapes).unwrap();
        assert_eq!(result, vec![vec![2, 12]]);
    }

    #[test]
    fn test_infer_output_shapes_transpose() {
        let op = TransposeOp::new(0, 1);
        let shapes = vec![&[3, 4][..]];
        let result = op.infer_output_shapes(&shapes).unwrap();
        assert_eq!(result, vec![vec![4, 3]]);
    }

    #[test]
    fn test_infer_output_shapes_squeeze() {
        let op = SqueezeOp::at(0);
        let shapes = vec![&[1, 2, 3][..]];
        let result = op.infer_output_shapes(&shapes).unwrap();
        assert_eq!(result, vec![vec![2, 3]]);
    }

    #[test]
    fn test_infer_output_shapes_unsqueeze() {
        let op = UnsqueezeOp::new(1);
        let shapes = vec![&[2, 3][..]];
        let result = op.infer_output_shapes(&shapes).unwrap();
        assert_eq!(result, vec![vec![2, 1, 3]]);
    }

    #[test]
    fn test_incorrect_num_inputs() {
        let op = ReshapeOp::new(vec![6]);
        let input = arr2(&[[1.0, 2.0]]).into_dyn();
        let result = op.execute(&[]);
        assert!(result.is_err());
        assert!(result.unwrap_err().contains("expects 1 input"));
    }
}
