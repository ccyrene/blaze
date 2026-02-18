//! Activation Function Operations
//!
//! This module contains implementations of various activation functions
//! commonly used in neural networks.

use ndarray::{ArrayD, ArrayViewD, Zip};
use std::f32::consts::E;

use super::ExecutableOp;

/// ReLU activation: max(0, x)
#[derive(Debug, Clone, Default)]
pub struct ReLUOp;

impl ExecutableOp for ReLUOp {
    fn name(&self) -> &str {
        "ReLU"
    }

    fn num_inputs(&self) -> usize {
        1
    }

    fn num_outputs(&self) -> usize {
        1
    }

    fn infer_output_shapes(&self, input_shapes: &[&[usize]]) -> Result<Vec<Vec<usize>>, String> {
        if input_shapes.len() != 1 {
            return Err(format!("ReLU expects 1 input, got {}", input_shapes.len()));
        }
        Ok(vec![input_shapes[0].to_vec()])
    }

    fn execute(&self, inputs: &[&ArrayD<f32>]) -> Result<Vec<ArrayD<f32>>, String> {
        if inputs.len() != 1 {
            return Err(format!("ReLU expects 1 input, got {}", inputs.len()));
        }

        let input = inputs[0];
        let output = input.mapv(|x| x.max(0.0));

        Ok(vec![output])
    }
}

/// ReLU6 activation: min(max(0, x), 6)
#[derive(Debug, Clone, Default)]
pub struct ReLU6Op;

impl ExecutableOp for ReLU6Op {
    fn name(&self) -> &str {
        "ReLU6"
    }

    fn num_inputs(&self) -> usize {
        1
    }

    fn num_outputs(&self) -> usize {
        1
    }

    fn infer_output_shapes(&self, input_shapes: &[&[usize]]) -> Result<Vec<Vec<usize>>, String> {
        if input_shapes.len() != 1 {
            return Err(format!("ReLU6 expects 1 input, got {}", input_shapes.len()));
        }
        Ok(vec![input_shapes[0].to_vec()])
    }

    fn execute(&self, inputs: &[&ArrayD<f32>]) -> Result<Vec<ArrayD<f32>>, String> {
        if inputs.len() != 1 {
            return Err(format!("ReLU6 expects 1 input, got {}", inputs.len()));
        }

        let input = inputs[0];
        let output = input.mapv(|x| (x.max(0.0)).min(6.0));

        Ok(vec![output])
    }
}

/// Sigmoid activation: 1 / (1 + exp(-x))
#[derive(Debug, Clone, Default)]
pub struct SigmoidOp;

impl ExecutableOp for SigmoidOp {
    fn name(&self) -> &str {
        "Sigmoid"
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
                "Sigmoid expects 1 input, got {}",
                input_shapes.len()
            ));
        }
        Ok(vec![input_shapes[0].to_vec()])
    }

    fn execute(&self, inputs: &[&ArrayD<f32>]) -> Result<Vec<ArrayD<f32>>, String> {
        if inputs.len() != 1 {
            return Err(format!("Sigmoid expects 1 input, got {}", inputs.len()));
        }

        let input = inputs[0];
        let output = input.mapv(|x| 1.0 / (1.0 + (-x).exp()));

        Ok(vec![output])
    }
}

/// Hyperbolic tangent activation: tanh(x)
#[derive(Debug, Clone, Default)]
pub struct TanhOp;

impl ExecutableOp for TanhOp {
    fn name(&self) -> &str {
        "Tanh"
    }

    fn num_inputs(&self) -> usize {
        1
    }

    fn num_outputs(&self) -> usize {
        1
    }

    fn infer_output_shapes(&self, input_shapes: &[&[usize]]) -> Result<Vec<Vec<usize>>, String> {
        if input_shapes.len() != 1 {
            return Err(format!("Tanh expects 1 input, got {}", input_shapes.len()));
        }
        Ok(vec![input_shapes[0].to_vec()])
    }

    fn execute(&self, inputs: &[&ArrayD<f32>]) -> Result<Vec<ArrayD<f32>>, String> {
        if inputs.len() != 1 {
            return Err(format!("Tanh expects 1 input, got {}", inputs.len()));
        }

        let input = inputs[0];
        let output = input.mapv(|x| x.tanh());

        Ok(vec![output])
    }
}

/// Gaussian Error Linear Unit (GELU) activation
/// GELU(x) = x * Φ(x) where Φ(x) is the CDF of the standard normal distribution
/// Approximated as: 0.5 * x * (1 + tanh(sqrt(2/π) * (x + 0.044715 * x^3)))
#[derive(Debug, Clone, Default)]
pub struct GELUOp;

impl ExecutableOp for GELUOp {
    fn name(&self) -> &str {
        "GELU"
    }

    fn num_inputs(&self) -> usize {
        1
    }

    fn num_outputs(&self) -> usize {
        1
    }

    fn infer_output_shapes(&self, input_shapes: &[&[usize]]) -> Result<Vec<Vec<usize>>, String> {
        if input_shapes.len() != 1 {
            return Err(format!("GELU expects 1 input, got {}", input_shapes.len()));
        }
        Ok(vec![input_shapes[0].to_vec()])
    }

    fn execute(&self, inputs: &[&ArrayD<f32>]) -> Result<Vec<ArrayD<f32>>, String> {
        if inputs.len() != 1 {
            return Err(format!("GELU expects 1 input, got {}", inputs.len()));
        }

        let input = inputs[0];
        let sqrt_2_pi = (2.0 / std::f32::consts::PI).sqrt();

        let output = input.mapv(|x| {
            let x_cubed = x * x * x;
            0.5 * x * (1.0 + (sqrt_2_pi * (x + 0.044715 * x_cubed)).tanh())
        });

        Ok(vec![output])
    }
}

/// Sigmoid Linear Unit (SiLU) / Swish activation: x * sigmoid(x)
#[derive(Debug, Clone, Default)]
pub struct SiLUOp;

impl ExecutableOp for SiLUOp {
    fn name(&self) -> &str {
        "SiLU"
    }

    fn num_inputs(&self) -> usize {
        1
    }

    fn num_outputs(&self) -> usize {
        1
    }

    fn infer_output_shapes(&self, input_shapes: &[&[usize]]) -> Result<Vec<Vec<usize>>, String> {
        if input_shapes.len() != 1 {
            return Err(format!("SiLU expects 1 input, got {}", input_shapes.len()));
        }
        Ok(vec![input_shapes[0].to_vec()])
    }

    fn execute(&self, inputs: &[&ArrayD<f32>]) -> Result<Vec<ArrayD<f32>>, String> {
        if inputs.len() != 1 {
            return Err(format!("SiLU expects 1 input, got {}", inputs.len()));
        }

        let input = inputs[0];
        let output = input.mapv(|x| {
            let sigmoid = 1.0 / (1.0 + (-x).exp());
            x * sigmoid
        });

        Ok(vec![output])
    }
}

/// Hard Swish activation
/// HardSwish(x) = x * min(max(x + 3, 0), 6) / 6
#[derive(Debug, Clone, Default)]
pub struct HardSwishOp;

impl ExecutableOp for HardSwishOp {
    fn name(&self) -> &str {
        "HardSwish"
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
                "HardSwish expects 1 input, got {}",
                input_shapes.len()
            ));
        }
        Ok(vec![input_shapes[0].to_vec()])
    }

    fn execute(&self, inputs: &[&ArrayD<f32>]) -> Result<Vec<ArrayD<f32>>, String> {
        if inputs.len() != 1 {
            return Err(format!("HardSwish expects 1 input, got {}", inputs.len()));
        }

        let input = inputs[0];
        let output = input.mapv(|x| {
            let relu6 = ((x + 3.0).max(0.0)).min(6.0);
            x * relu6 / 6.0
        });

        Ok(vec![output])
    }
}

/// Leaky ReLU activation
/// LeakyReLU(x) = max(alpha * x, x) where alpha is a small positive constant
#[derive(Debug, Clone)]
pub struct LeakyReLUOp {
    pub alpha: f32,
}

impl Default for LeakyReLUOp {
    fn default() -> Self {
        Self { alpha: 0.01 }
    }
}

impl ExecutableOp for LeakyReLUOp {
    fn name(&self) -> &str {
        "LeakyReLU"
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
                "LeakyReLU expects 1 input, got {}",
                input_shapes.len()
            ));
        }
        Ok(vec![input_shapes[0].to_vec()])
    }

    fn execute(&self, inputs: &[&ArrayD<f32>]) -> Result<Vec<ArrayD<f32>>, String> {
        if inputs.len() != 1 {
            return Err(format!("LeakyReLU expects 1 input, got {}", inputs.len()));
        }

        let input = inputs[0];
        let alpha = self.alpha;
        let output = input.mapv(|x| if x >= 0.0 { x } else { alpha * x });

        Ok(vec![output])
    }
}

/// Exponential Linear Unit (ELU) activation
/// ELU(x) = x if x > 0, else alpha * (exp(x) - 1)
#[derive(Debug, Clone)]
pub struct ELUOp {
    pub alpha: f32,
}

impl Default for ELUOp {
    fn default() -> Self {
        Self { alpha: 1.0 }
    }
}

impl ExecutableOp for ELUOp {
    fn name(&self) -> &str {
        "ELU"
    }

    fn num_inputs(&self) -> usize {
        1
    }

    fn num_outputs(&self) -> usize {
        1
    }

    fn infer_output_shapes(&self, input_shapes: &[&[usize]]) -> Result<Vec<Vec<usize>>, String> {
        if input_shapes.len() != 1 {
            return Err(format!("ELU expects 1 input, got {}", input_shapes.len()));
        }
        Ok(vec![input_shapes[0].to_vec()])
    }

    fn execute(&self, inputs: &[&ArrayD<f32>]) -> Result<Vec<ArrayD<f32>>, String> {
        if inputs.len() != 1 {
            return Err(format!("ELU expects 1 input, got {}", inputs.len()));
        }

        let input = inputs[0];
        let alpha = self.alpha;
        let output = input.mapv(|x| if x > 0.0 { x } else { alpha * (x.exp() - 1.0) });

        Ok(vec![output])
    }
}

/// Softplus activation: log(1 + exp(x))
#[derive(Debug, Clone, Default)]
pub struct SoftplusOp;

impl ExecutableOp for SoftplusOp {
    fn name(&self) -> &str {
        "Softplus"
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
                "Softplus expects 1 input, got {}",
                input_shapes.len()
            ));
        }
        Ok(vec![input_shapes[0].to_vec()])
    }

    fn execute(&self, inputs: &[&ArrayD<f32>]) -> Result<Vec<ArrayD<f32>>, String> {
        if inputs.len() != 1 {
            return Err(format!("Softplus expects 1 input, got {}", inputs.len()));
        }

        let input = inputs[0];
        // Numerically stable implementation
        let output = input.mapv(|x| {
            if x > 20.0 {
                x
            } else if x < -20.0 {
                0.0
            } else {
                (1.0 + x.exp()).ln()
            }
        });

        Ok(vec![output])
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::arr2;

    #[test]
    fn test_relu() {
        let op = ReLUOp;
        let input = arr2(&[[-1.0, 0.0, 1.0], [2.0, -3.0, 4.0]]).into_dyn();
        let result = op.execute(&[&input]).unwrap();
        let expected = arr2(&[[0.0, 0.0, 1.0], [2.0, 0.0, 4.0]]).into_dyn();
        assert_eq!(result[0], expected);
    }

    #[test]
    fn test_relu6() {
        let op = ReLU6Op;
        let input = arr2(&[[-1.0, 0.0, 7.0], [3.0, -3.0, 4.0]]).into_dyn();
        let result = op.execute(&[&input]).unwrap();
        let expected = arr2(&[[0.0, 0.0, 6.0], [3.0, 0.0, 4.0]]).into_dyn();
        assert_eq!(result[0], expected);
    }

    #[test]
    fn test_sigmoid() {
        let op = SigmoidOp;
        let input = arr2(&[[0.0, 1.0], [-1.0, 10.0]]).into_dyn();
        let result = op.execute(&[&input]).unwrap();

        // Check that values are in (0, 1) range
        for val in result[0].iter() {
            assert!(*val > 0.0 && *val < 1.0);
        }

        // Check specific values (approximate)
        assert!((result[0][[0, 0]] - 0.5).abs() < 1e-6);
        assert!((result[0][[0, 1]] - 0.73105858).abs() < 1e-5);
    }

    #[test]
    fn test_tanh() {
        let op = TanhOp;
        let input = arr2(&[[0.0, 1.0], [-1.0, 10.0]]).into_dyn();
        let result = op.execute(&[&input]).unwrap();

        // Check that values are in (-1, 1) range
        for val in result[0].iter() {
            assert!(*val > -1.0 && *val < 1.0);
        }

        // Check specific values
        assert!((result[0][[0, 0]]).abs() < 1e-6);
        assert!((result[0][[0, 1]] - 0.76159416).abs() < 1e-5);
    }

    #[test]
    fn test_gelu() {
        let op = GELUOp;
        let input = arr2(&[[0.0, 1.0], [-1.0, 2.0]]).into_dyn();
        let result = op.execute(&[&input]).unwrap();

        // Check that GELU(0) = 0
        assert!((result[0][[0, 0]]).abs() < 1e-6);

        // Check that GELU(x) > 0 for x > 0
        assert!(result[0][[0, 1]] > 0.0);
        assert!(result[0][[1, 1]] > 0.0);
    }

    #[test]
    fn test_silu() {
        let op = SiLUOp;
        let input = arr2(&[[0.0, 1.0], [-1.0, 2.0]]).into_dyn();
        let result = op.execute(&[&input]).unwrap();

        // Check that SiLU(0) = 0
        assert!((result[0][[0, 0]]).abs() < 1e-6);

        // Check that SiLU preserves sign
        assert!(result[0][[0, 1]] > 0.0);
        assert!(result[0][[1, 0]] < 0.0);
    }

    #[test]
    fn test_hard_swish() {
        let op = HardSwishOp;
        let input = arr2(&[[-3.0, 0.0, 3.0], [6.0, -6.0, 9.0]]).into_dyn();
        let result = op.execute(&[&input]).unwrap();

        // HardSwish(-3) should be 0
        assert!((result[0][[0, 0]]).abs() < 1e-6);

        // HardSwish(6) should be 6
        assert!((result[0][[1, 0]] - 6.0).abs() < 1e-6);
    }

    #[test]
    fn test_leaky_relu() {
        let op = LeakyReLUOp { alpha: 0.2 };
        let input = arr2(&[[-1.0, 0.0, 1.0], [2.0, -3.0, 4.0]]).into_dyn();
        let result = op.execute(&[&input]).unwrap();

        // Check positive values are unchanged
        assert_eq!(result[0][[0, 2]], 1.0);
        assert_eq!(result[0][[1, 0]], 2.0);

        // Check negative values are scaled by alpha
        assert!((result[0][[0, 0]] - (-0.2)).abs() < 1e-6);
        assert!((result[0][[1, 1]] - (-0.6)).abs() < 1e-6);
    }

    #[test]
    fn test_elu() {
        let op = ELUOp { alpha: 1.0 };
        let input = arr2(&[[-1.0, 0.0, 1.0], [2.0, -3.0, 4.0]]).into_dyn();
        let result = op.execute(&[&input]).unwrap();

        // Check positive values are unchanged
        assert_eq!(result[0][[0, 2]], 1.0);
        assert_eq!(result[0][[1, 0]], 2.0);

        // Check negative values follow ELU formula
        let expected_neg1 = 1.0 * ((-1.0).exp() - 1.0);
        assert!((result[0][[0, 0]] - expected_neg1).abs() < 1e-6);
    }

    #[test]
    fn test_softplus() {
        let op = SoftplusOp;
        let input = arr2(&[[0.0, 1.0], [-1.0, 2.0]]).into_dyn();
        let result = op.execute(&[&input]).unwrap();

        // Check that Softplus(0) = ln(2)
        assert!((result[0][[0, 0]] - 2.0_f32.ln()).abs() < 1e-5);

        // Check that Softplus(x) > 0 for all x
        for val in result[0].iter() {
            assert!(*val > 0.0);
        }
    }

    #[test]
    fn test_infer_output_shapes() {
        let op = ReLUOp;
        let shapes = vec![&[2, 3, 4][..]];
        let result = op.infer_output_shapes(&shapes).unwrap();
        assert_eq!(result, vec![vec![2, 3, 4]]);
    }

    #[test]
    fn test_incorrect_num_inputs() {
        let op = ReLUOp;
        let result = op.execute(&[]);
        assert!(result.is_err());

        let result = op.execute(&[]);
        assert!(result.unwrap_err().contains("expects 1 input"));
    }
}
