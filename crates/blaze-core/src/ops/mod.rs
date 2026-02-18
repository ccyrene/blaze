//! Operations Module
//!
//! This module contains all operation implementations for the Blaze framework.
//! Operations are organized by category (linear, convolution, activation, etc.).

pub mod activation;
pub mod binary;
pub mod conv;
pub mod linear;
pub mod norm;
pub mod pooling;
pub mod reduce;
pub mod reshape;

// Re-export commonly used items
pub use activation::{GELUOp, HardSwishOp, ReLU6Op, ReLUOp, SiLUOp, SigmoidOp, TanhOp};
pub use binary::{AddOp, DivOp, MulOp, PowOp, SubOp};
pub use conv::{Conv2dAttrs, Conv2dOp};
pub use linear::{LinearAttrs, LinearOp};
pub use norm::{BatchNorm2dAttrs, BatchNorm2dOp, LayerNormAttrs, LayerNormOp};
pub use pooling::{AdaptiveAvgPool2dOp, AvgPool2dOp, GlobalAvgPool2dOp, MaxPool2dOp};
pub use reduce::{ReduceMaxOp, ReduceMeanOp, ReduceMinOp, ReduceSumOp};
pub use reshape::{FlattenOp, ReshapeOp, SqueezeOp, TransposeOp, UnsqueezeOp};

/// Trait for operations that can be executed
pub trait ExecutableOp: Send + Sync {
    /// Returns the name of this operation
    fn name(&self) -> &str;

    /// Returns the number of input tensors required
    fn num_inputs(&self) -> usize;

    /// Returns the number of output tensors produced
    fn num_outputs(&self) -> usize;

    /// Computes the output shapes given input shapes
    fn infer_output_shapes(&self, input_shapes: &[&[usize]]) -> Result<Vec<Vec<usize>>, String>;

    /// Executes the operation
    fn execute(
        &self,
        inputs: &[&ndarray::ArrayD<f32>],
    ) -> Result<Vec<ndarray::ArrayD<f32>>, String>;
}

/// Helper function for shape broadcasting
pub fn broadcast_shapes(shape1: &[usize], shape2: &[usize]) -> Result<Vec<usize>, String> {
    let mut result = Vec::new();
    let len1 = shape1.len();
    let len2 = shape2.len();
    let max_len = len1.max(len2);

    for i in 0..max_len {
        let dim1 = if i < len1 { shape1[len1 - 1 - i] } else { 1 };
        let dim2 = if i < len2 { shape2[len2 - 1 - i] } else { 1 };

        if dim1 == dim2 {
            result.push(dim1);
        } else if dim1 == 1 {
            result.push(dim2);
        } else if dim2 == 1 {
            result.push(dim1);
        } else {
            return Err(format!(
                "Cannot broadcast shapes {:?} and {:?}: dimensions {} and {} are incompatible",
                shape1, shape2, dim1, dim2
            ));
        }
    }

    result.reverse();
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_broadcast_shapes_same() {
        let result = broadcast_shapes(&[3, 4], &[3, 4]).unwrap();
        assert_eq!(result, vec![3, 4]);
    }

    #[test]
    fn test_broadcast_shapes_scalar() {
        let result = broadcast_shapes(&[3, 4], &[1, 1]).unwrap();
        assert_eq!(result, vec![3, 4]);
    }

    #[test]
    fn test_broadcast_shapes_different() {
        let result = broadcast_shapes(&[3, 1, 4], &[1, 5, 4]).unwrap();
        assert_eq!(result, vec![3, 5, 4]);
    }

    #[test]
    fn test_broadcast_shapes_incompatible() {
        let result = broadcast_shapes(&[3, 4], &[3, 5]);
        assert!(result.is_err());
    }

    #[test]
    fn test_broadcast_shapes_different_ranks() {
        let result = broadcast_shapes(&[4], &[3, 4]).unwrap();
        assert_eq!(result, vec![3, 4]);
    }
}
