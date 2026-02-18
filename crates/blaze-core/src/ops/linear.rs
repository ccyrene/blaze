```path/to/blaze/crates/blaze-core/src/ops/linear.rs//! Linear Layer Operations
//!
//! This module contains implementations of linear (fully connected) layer
//! operations, including matrix multiplication and bias addition.

use ndarray::{ArrayD, ArrayViewD, IxDyn, Shape};
use std::ops::Mul;

use super::ExecutableOp;

/// Attributes for linear layer operations
#[derive(Debug, Clone)]
pub struct LinearAttrs {
    /// Number of output features
    pub out_features: usize,
    /// Whether bias is included
    pub has_bias: bool,
}

impl LinearAttrs {
    /// Creates new linear attributes
    pub fn new(out_features: usize, has_bias: bool) -> Self {
        Self {
            out_features,
            has_bias,
        }
    }
}

/// Linear (fully connected) layer operation
/// Computes: output = input @ weight^T + bias
///
/// Input shapes:
/// - input: [batch_size, in_features]
/// - weight: [out_features, in_features]
/// - bias (optional): [out_features]
///
/// Output shape: [batch_size, out_features]
#[derive(Debug, Clone)]
pub struct LinearOp {
    pub attrs: LinearAttrs,
}

impl LinearOp {
    /// Creates a new linear operation
    pub fn new(out_features: usize, has_bias: bool) -> Self {
        Self {
            attrs: LinearAttrs::new(out_features, has_bias),
        }
    }

    /// Creates a linear operation from attributes
    pub fn from_attrs(attrs: LinearAttrs) -> Self {
        Self { attrs }
    }

    /// Performs the linear transformation: output = input @ weight^T + bias
    fn compute_linear(
        &self,
        input: &ArrayViewD<f32>,
        weight: &ArrayViewD<f32>,
        bias: Option<&ArrayViewD<f32>>,
    ) -> Result<ArrayD<f32>, String> {
        let in_features = weight.shape()[1];
        let out_features = self.attrs.out_features;
        let batch_size = input.shape()[0];

        // Validate input shapes
        if input.shape().len() != 2 {
            return Err(format!(
                "Linear input must be 2D, got shape {:?}",
                input.shape()
            ));
        }
        if input.shape()[1] != in_features {
            return Err(format!(
                "Linear input features mismatch: expected {}, got {}",
                in_features,
                input.shape()[1]
            ));
        }
        if weight.shape()[0] != out_features {
            return Err(format!(
                "Linear weight output features mismatch: expected {}, got {}",
                out_features,
                weight.shape()[0]
            ));
        }

        // Perform matrix multiplication: input @ weight^T
        // input: [batch_size, in_features]
        // weight^T: [in_features, out_features]
        // result: [batch_size, out_features]
        let mut output = ArrayD::zeros(IxDyn(&[batch_size, out_features]));

        // Use matrixmultiply crate for efficient GEMM
        let input_slice = input.as_slice().unwrap();
        let weight_slice = weight.as_slice().unwrap();
        let output_slice = output.as_slice_mut().unwrap();

        // C = alpha * A * B + beta * C
        // We compute: output = input @ weight^T
        // So A = input (batch_size x in_features)
        //    B = weight^T (in_features x out_features)
        //    C = output (batch_size x out_features)
        matrixmultiply::sgemm(
            batch_size,      // m
            out_features,    // n
            in_features,     // k
            1.0,             // alpha
            input_slice,     // A
            in_features,     // lda (row-major: leading dimension = columns)
            weight_slice,    // B
            in_features,     // ldb (we treat weight as row-major, so leading dim = in_features)
            0.0,             // beta
            output_slice,    // C
            out_features,     // ldc
        );

        // Add bias if present
        if let Some(bias) = bias {
            let bias_slice = bias.as_slice().unwrap();
            if bias_slice.len() != out_features {
                return Err(format!(
                    "Linear bias size mismatch: expected {}, got {}",
                    out_features,
                    bias_slice.len()
                ));
            }

            // Broadcast bias across batch dimension
            for i in 0..batch_size {
                for j in 0..out_features {
                    output_slice[i * out_features + j] += bias_slice[j];
                }
            }
        }

        Ok(output)
    }
}

impl ExecutableOp for LinearOp {
    fn name(&self) -> &str {
        "Linear"
    }

    fn num_inputs(&self) -> usize {
        if self.attrs.has_bias {
            3 // input, weight, bias
        } else {
            2 // input, weight
        }
    }

    fn num_outputs(&self) -> usize {
        1
    }

    fn infer_output_shapes(&self, input_shapes: &[&[usize]]) -> Result<Vec<Vec<usize>>, String> {
        if input_shapes.len() != self.num_inputs() {
            return Err(format!(
                "Linear expects {} inputs, got {}",
                self.num_inputs(),
                input_shapes.len()
            ));
        }

        let batch_size = input_shapes[0][0];
        let out_features = self.attrs.out_features;

        Ok(vec![vec![batch_size, out_features]])
    }

    fn execute(&self, inputs: &[&ArrayD<f32>]) -> Result<Vec<ArrayD<f32>>, String> {
        if inputs.len() != self.num_inputs() {
            return Err(format!(
                "Linear expects {} inputs, got {}",
                self.num_inputs(),
                inputs.len()
            ));
        }

        let input = inputs[0].view();
        let weight = inputs[1].view();
        let bias = if self.attrs.has_bias {
            Some(inputs[2].view())
        } else {
            None
        };

        let output = self.compute_linear(&input, &weight, bias)?;
        Ok(vec![output])
    }
}

/// General Matrix Multiplication (MatMul) operation
/// Performs matrix multiplication on the last two dimensions
#[derive(Debug, Clone, Default)]
pub struct MatMulOp;

impl MatMulOp {
    /// Performs matrix multiplication on two tensors
    fn compute_matmul(
        a: &ArrayViewD<f32>,
        b: &ArrayViewD<f32>,
    ) -> Result<ArrayD<f32>, String> {
        let a_shape = a.shape();
        let b_shape = b.shape();

        // Handle 2D matrix multiplication
        if a_shape.len() == 2 && b_shape.len() == 2 {
            let (m, k1) = (a_shape[0], a_shape[1]);
            let (k2, n) = (b_shape[0], b_shape[1]);

            if k1 != k2 {
                return Err(format!(
                    "MatMul dimension mismatch: {} != {}",
                    k1, k2
                ));
            }

            let mut output = ArrayD::zeros(IxDyn(&[m, n]));
            let a_slice = a.as_slice().unwrap();
            let b_slice = b.as_slice().unwrap();
            let output_slice = output.as_slice_mut().unwrap();

            matrixmultiply::sgemm(
                m, k1, n,
                1.0,
                a_slice, k1,
                b_slice, n,
                0.0,
                output_slice, n,
            );

            Ok(output)
        } else if a_shape.len() == 1 && b_shape.len() == 1 {
            // Dot product of two vectors
            let m = a_shape[0];
            if m != b_shape[0] {
                return Err(format!(
                    "MatMul vector dimension mismatch: {} != {}",
                    m, b_shape[0]
                ));
            }

            let mut result = 0.0;
            for i in 0..m {
                result += a[[i]] * b[[i]];
            }

            Ok(ArrayD::from_elem(vec![1], result))
        } else if a_shape.len() == 1 && b_shape.len() == 2 {
            // Vector-matrix multiplication
            let k = a_shape[0];
            let (k2, n) = (b_shape[0], b_shape[1]);

            if k != k2 {
                return Err(format!(
                    "MatMul vector-matrix dimension mismatch: {} != {}",
                    k, k2
                ));
            }

            let mut output = ArrayD::zeros(IxDyn(&[n]));
            let a_slice = a.as_slice().unwrap();
            let b_slice = b.as_slice().unwrap();
            let output_slice = output.as_slice_mut().unwrap();

            for j in 0..n {
                let mut sum = 0.0;
                for i in 0..k {
                    sum += a_slice[i] * b_slice[i * n + j];
                }
                output_slice[j] = sum;
            }

            Ok(output)
        } else if a_shape.len() == 2 && b_shape.len() == 1 {
            // Matrix-vector multiplication
            let (m, k) = (a_shape[0], a_shape[1]);
            let k2 = b_shape[0];

            if k != k2 {
                return Err(format!(
                    "MatMul matrix-vector dimension mismatch: {} != {}",
                    k, k2
                ));
            }

            let mut output = ArrayD::zeros(IxDyn(&[m]));
            let a_slice = a.as_slice().unwrap();
            let b_slice = b.as_slice().unwrap();
            let output_slice = output.as_slice_mut().unwrap();

            for i in 0..m {
                let mut sum = 0.0;
                for j in 0..k {
                    sum += a_slice[i * k + j] * b_slice[j];
                }
                output_slice[i] = sum;
            }

            Ok(output)
        } else {
            Err(format!(
                "MatMul not yet implemented for shapes {:?} and {:?}",
                a_shape, b_shape
            ))
        }
    }
}

impl ExecutableOp for MatMulOp {
    fn name(&self) -> &str {
        "MatMul"
    }

    fn num_inputs(&self) -> usize {
        2
    }

    fn num_outputs(&self) -> usize {
        1
    }

    fn infer_output_shapes(&self, input_shapes: &[&[usize]]) -> Result<Vec<Vec<usize>>, String> {
        if input_shapes.len() != 2 {
            return Err(format!(
                "MatMul expects 2 inputs, got {}",
                input_shapes.len()
            ));
        }

        let a_shape = input_shapes[0];
        let b_shape = input_shapes[1];

        // Handle various cases
        if a_shape.len() == 2 && b_shape.len() == 2 {
            let (m, k1) = (a_shape[0], a_shape[1]);
            let (k2, n) = (b_shape[0], b_shape[1]);

            if k1 != k2 {
                return Err(format!(
                    "MatMul dimension mismatch: {} != {}",
                    k1, k2
                ));
            }

            Ok(vec![vec![m, n]])
        } else if a_shape.len() == 1 && b_shape.len() == 1 {
            let m = a_shape[0];
            if m != b_shape[0] {
                return Err(format!(
                    "MatMul vector dimension mismatch: {} != {}",
                    m, b_shape[0]
                ));
            }
            Ok(vec![vec![1]]) // Scalar result
        } else if a_shape.len() == 1 && b_shape.len() == 2 {
            let k = a_shape[0];
            if k != b_shape[0] {
                return Err(format!(
                    "MatMul vector-matrix dimension mismatch: {} != {}",
                    k, b_shape[0]
                ));
            }
            Ok(vec![vec![b_shape[1]]])
        } else if a_shape.len() == 2 && b_shape.len() == 1 {
            let k = a_shape[1];
            if k != b_shape[0] {
                return Err(format!(
                    "MatMul matrix-vector dimension mismatch: {} != {}",
                    k, b_shape[0]
                ));
            }
            Ok(vec![vec![a_shape[0]]])
        } else {
            Err(format!(
                "MatMul shape inference not yet implemented for {:?} and {:?}",
                a_shape, b_shape
            ))
        }
    }

    fn execute(&self, inputs: &[&ArrayD<f32>]) -> Result<Vec<ArrayD<f32>>, String> {
        if inputs.len() != 2 {
            return Err(format!(
                "MatMul expects 2 inputs, got {}",
                inputs.len()
            ));
        }

        let output = Self::compute_matmul(&inputs[0].view(), &inputs[1].view())?;
        Ok(vec![output])
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::arr2;

    #[test]
    fn test_linear_no_bias() {
        let attrs = LinearAttrs::new(3, false);
        let op = LinearOp::from_attrs(attrs);

        let input = arr2(&[[1.0, 2.0], [3.0, 4.0]]).into_dyn();
        let weight = arr2(&[[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]).into_dyn();

        let result = op.execute(&[&input, &weight]).unwrap();

        // Expected: [[1*1+2*2, 1*3+2*4, 1*5+2*6], [3*1+4*2, 3*3+4*4, 3*5+4*6]]
        //         = [[5, 11, 17], [11, 25, 39]]
        assert_eq!(result[0].shape(), &[2, 3]);
        assert!((result[0][[0, 0]] - 5.0).abs() < 1e-5);
        assert!((result[0][[0, 1]] - 11.0).abs() < 1e-5);
        assert!((result[0][[0, 2]] - 17.0).abs() < 1e-5);
        assert!((result[0][[1, 0]] - 11.0).abs() < 1e-5);
        assert!((result[0][[1, 1]] - 25.0).abs() < 1e-5);
        assert!((result[0][[1, 2]] - 39.0).abs() < 1e-5);
    }

    #[test]
    fn test_linear_with_bias() {
        let attrs = LinearAttrs::new(2, true);
        let op = LinearOp::from_attrs(attrs);

        let input = arr2(&[[1.0, 2.0, 3.0]]).into_dyn();
        let weight = arr2(&[[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]).into_dyn();
        let bias = ndarray::ArrayD::from_elem(vec![2], 10.0);

        let result = op.execute(&[&input, &weight, &bias]).unwrap();

        // Expected: [[1*1+2*2+3*3+10, 1*4+2*5+3*6+10]]
        //         = [[14+10, 32+10]] = [[24, 42]]
        assert_eq!(result[0].shape(), &[1, 2]);
        assert!((result[0][[0, 0]] - 24.0).abs() < 1e-5);
        assert!((result[0][[0, 1]] - 42.0).abs() < 1e-5);
    }

    #[test]
    fn test_matmul_2d() {
        let op = MatMulOp;

        let a = arr2(&[[1.0, 2.0], [3.0, 4.0]]).into_dyn();
        let b = arr2(&[[5.0, 6.0], [7.0, 8.0]]).into_dyn();

        let result = op.execute(&[&a, &b]).unwrap();

        // Expected: [[1*5+2*7, 1*6+2*8], [3*5+4*7, 3*6+4*8]]
        //         = [[19, 22], [43, 50]]
        assert_eq!(result[0].shape(), &[2, 2]);
        assert!((result[0][[0, 0]] - 19.0).abs() < 1e-5);
        assert!((result[0][[0, 1]] - 22.0).abs() < 1e-5);
        assert!((result[0][[1, 0]] - 43.0).abs() < 1e-5);
        assert!((result[0][[1, 1]] - 50.0).abs() < 1e-5);
    }

    #[test]
    fn test_matmul_vector_dot() {
        let op = MatMulOp;

        let a = ndarray::ArrayD::from_elem(vec![3], 1.0);
        let b = ndarray::ArrayD::from_elem(vec![3], 2.0);

        let result = op.execute(&[&a, &b]).unwrap();

        // Expected: 1*2 + 1*2 + 1*2 = 6
        assert_eq!(result[0].shape(), &[1]);
        assert!((result[0][[0]] - 6.0).abs() < 1e-5);
    }

    #[test]
    fn test_matmul_vector_matrix() {
        let op = MatMulOp;

        let a = ndarray::ArrayD::from_elem(vec![2], 1.0);
        let b = arr2(&[[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]).into_dyn();

        let result = op.execute(&[&a, &b]).unwrap();

        // Expected: [1*1+1*4, 1*2+1*5, 1*3+1*6] = [5, 7, 9]
        assert_eq!(result[0].shape(), &[3]);
        assert!((result[0][[0]] - 5.0).abs() < 1e-5);
        assert!((result[0][[1]] - 7.0).abs() < 1e-5);
        assert!((result[0][[2]] - 9.0).abs() < 1e-5);
    }

    #[test]
    fn test_matmul_matrix_vector() {
        let op = MatMulOp;

        let a = arr2(&[[1.0, 2.0], [3.0, 4.0]]).into_dyn();
        let b = ndarray::ArrayD::from_elem(vec![2], 1.0);

        let result = op.execute(&[&a, &b]).unwrap();

        // Expected: [1*1+2*1, 3*1+4*1] = [3, 7]
        assert_eq!(result[0].shape(), &[2]);
        assert!((result[0][[0]] - 3.0).abs() < 1e-5);
        assert!((result[0][[1]] - 7.0).abs() < 1e-5);
    }

    #[test]
    fn test_infer_output_shapes() {
        let attrs = LinearAttrs::new(10, false);
        let op = LinearOp::from_attrs(attrs);

        let shapes = vec![&[32, 128][..], &[10, 128][..]];
        let result = op.infer_output_shapes(&shapes).unwrap();
        assert_eq!(result, vec![vec![32, 10]]);
    }

    #[test]
    fn test_incorrect_num_inputs() {
        let attrs = LinearAttrs::new(10, false);
        let op = LinearOp::from_attrs(attrs);

        let input = arr2(&[[1.0, 2.0]]).into_dyn();
        let result = op.execute(&[&input]);
        assert!(result.is_err());
        assert!(result.unwrap_err().contains("expects 2 inputs"));
    }

    #[test]
    fn test_dimension_mismatch() {
        let attrs = LinearAttrs::new(3, false);
        let op = LinearOp::from_attrs(attrs);

        let input = arr2(&[[1.0, 2.0, 3.0]]).into_dyn(); // 3 features
        let weight = arr2(&[[1.0, 2.0], [3.0, 4.0]]).into_dyn(); // expects 2 features

        let result = op.execute(&[&input, &weight]);
        assert!(result.is_err());
        assert!(result.unwrap_err().contains("input features mismatch"));
    }
}
