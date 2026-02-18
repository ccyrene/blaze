//! Operation implementations

pub mod activation;
pub mod binary;
pub mod conv;
pub mod linear;
pub mod norm;
pub mod pooling;
pub mod reduce;
pub mod reshape;

use ndarray::ArrayD;

/// Trait that every concrete op kernel implements
pub trait ExecutableOp: Send + Sync {
    fn name(&self) -> &str;
    fn num_inputs(&self) -> usize;
    fn num_outputs(&self) -> usize;

    /// Shape inference: given input shapes, return output shapes
    fn infer_output_shapes(&self, input_shapes: &[&[usize]]) -> Result<Vec<Vec<usize>>, String>;

    /// Execute the kernel
    fn execute(&self, inputs: &[&ArrayD<f32>]) -> Result<Vec<ArrayD<f32>>, String>;
}

/// Compute the broadcast shape for NumPy-style broadcasting
///
/// # Arguments
/// * `shape1` - First tensor shape
/// * `shape2` - Second tensor shape
///
/// # Returns
/// The broadcast-compatible shape
pub fn broadcast_shapes(shape1: &[usize], shape2: &[usize]) -> Result<Vec<usize>, String> {
    let rank1 = shape1.len();
    let rank2 = shape2.len();
    let max_rank = rank1.max(rank2);

    let mut output_shape = Vec::with_capacity(max_rank);

    for i in 0..max_rank {
        let dim1 = if rank1 > max_rank - 1 - i {
            shape1[rank1 - 1 - i]
        } else {
            1
        };

        let dim2 = if rank2 > max_rank - 1 - i {
            shape2[rank2 - 1 - i]
        } else {
            1
        };

        if dim1 == dim2 || dim1 == 1 || dim2 == 1 {
            output_shape.push(dim1.max(dim2));
        } else {
            return Err(format!(
                "Cannot broadcast shapes {:?} and {:?}: dimension {} incompatible ({} vs {})",
                shape1, shape2, i, dim1, dim2
            ));
        }
    }

    // Reverse to get correct order
    output_shape.reverse();
    Ok(output_shape)
}

pub use activation::*;
pub use binary::*;
pub use conv::*;
pub use linear::*;
pub use norm::*;
pub use pooling::*;
pub use reduce::*;
pub use reshape::*;
