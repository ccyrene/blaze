//! Binary Arithmetic Operations

//!
//! This module contains implementations of element-wise binary operations
//! that operate on two tensors, supporting NumPy-style broadcasting.

use ndarray::{ArrayD, Zip};
use std::cmp::Ordering;

use super::{broadcast_shapes, ExecutableOp};

/// Element-wise addition: x + y
#[derive(Debug, Clone, Default)]
pub struct AddOp;

impl ExecutableOp for AddOp {
    fn name(&self) -> &str {
        "Add"
    }

    fn num_inputs(&self) -> usize {
        2
    }

    fn num_outputs(&self) -> usize {
        1
    }

    fn infer_output_shapes(&self, input_shapes: &[&[usize]]) -> Result<Vec<Vec<usize>>, String> {
        if input_shapes.len() != 2 {
            return Err(format!("Add expects 2 inputs, got {}", input_shapes.len()));
        }
        let output_shape = broadcast_shapes(input_shapes[0], input_shapes[1])?;
        Ok(vec![output_shape])
    }

    fn execute(&self, inputs: &[&ArrayD<f32>]) -> Result<Vec<ArrayD<f32>>, String> {
        if inputs.len() != 2 {
            return Err(format!("Add expects 2 inputs, got {}", inputs.len()));
        }

        let input1 = inputs[0];
        let input2 = inputs[1];

        // Broadcast if necessary
        let output = if input1.shape() == input2.shape() {
            input1 + input2
        } else {
            let output_shape = broadcast_shapes(input1.shape(), input2.shape())?;
            let mut output = ArrayD::zeros(output_shape);

            Zip::from(&mut output)
                .and_broadcast(input1)
                .and_broadcast(input2)
                .for_each(|o, &a, &b| *o = a + b);

            output
        };

        Ok(vec![output])
    }
}

/// Element-wise subtraction: x - y
#[derive(Debug, Clone, Default)]
pub struct SubOp;

impl ExecutableOp for SubOp {
    fn name(&self) -> &str {
        "Sub"
    }

    fn num_inputs(&self) -> usize {
        2
    }

    fn num_outputs(&self) -> usize {
        1
    }

    fn infer_output_shapes(&self, input_shapes: &[&[usize]]) -> Result<Vec<Vec<usize>>, String> {
        if input_shapes.len() != 2 {
            return Err(format!("Sub expects 2 inputs, got {}", input_shapes.len()));
        }
        let output_shape = broadcast_shapes(input_shapes[0], input_shapes[1])?;
        Ok(vec![output_shape])
    }

    fn execute(&self, inputs: &[&ArrayD<f32>]) -> Result<Vec<ArrayD<f32>>, String> {
        if inputs.len() != 2 {
            return Err(format!("Sub expects 2 inputs, got {}", inputs.len()));
        }

        let input1 = inputs[0];
        let input2 = inputs[1];

        let output = if input1.shape() == input2.shape() {
            input1 - input2
        } else {
            let output_shape = broadcast_shapes(input1.shape(), input2.shape())?;
            let mut output = ArrayD::zeros(output_shape);

            Zip::from(&mut output)
                .and_broadcast(input1)
                .and_broadcast(input2)
                .for_each(|o, &a, &b| *o = a - b);

            output
        };

        Ok(vec![output])
    }
}

/// Element-wise multiplication: x * y
#[derive(Debug, Clone, Default)]
pub struct MulOp;

impl ExecutableOp for MulOp {
    fn name(&self) -> &str {
        "Mul"
    }

    fn num_inputs(&self) -> usize {
        2
    }

    fn num_outputs(&self) -> usize {
        1
    }

    fn infer_output_shapes(&self, input_shapes: &[&[usize]]) -> Result<Vec<Vec<usize>>, String> {
        if input_shapes.len() != 2 {
            return Err(format!("Mul expects 2 inputs, got {}", input_shapes.len()));
        }
        let output_shape = broadcast_shapes(input_shapes[0], input_shapes[1])?;
        Ok(vec![output_shape])
    }

    fn execute(&self, inputs: &[&ArrayD<f32>]) -> Result<Vec<ArrayD<f32>>, String> {
        if inputs.len() != 2 {
            return Err(format!("Mul expects 2 inputs, got {}", inputs.len()));
        }

        let input1 = inputs[0];
        let input2 = inputs[1];

        let output = if input1.shape() == input2.shape() {
            input1 * input2
        } else {
            let output_shape = broadcast_shapes(input1.shape(), input2.shape())?;
            let mut output = ArrayD::zeros(output_shape);

            Zip::from(&mut output)
                .and_broadcast(input1)
                .and_broadcast(input2)
                .for_each(|o, &a, &b| *o = a * b);

            output
        };

        Ok(vec![output])
    }
}

/// Element-wise division: x / y
#[derive(Debug, Clone, Default)]
pub struct DivOp;

impl ExecutableOp for DivOp {
    fn name(&self) -> &str {
        "Div"
    }

    fn num_inputs(&self) -> usize {
        2
    }

    fn num_outputs(&self) -> usize {
        1
    }

    fn infer_output_shapes(&self, input_shapes: &[&[usize]]) -> Result<Vec<Vec<usize>>, String> {
        if input_shapes.len() != 2 {
            return Err(format!("Div expects 2 inputs, got {}", input_shapes.len()));
        }
        let output_shape = broadcast_shapes(input_shapes[0], input_shapes[1])?;
        Ok(vec![output_shape])
    }

    fn execute(&self, inputs: &[&ArrayD<f32>]) -> Result<Vec<ArrayD<f32>>, String> {
        if inputs.len() != 2 {
            return Err(format!("Div expects 2 inputs, got {}", inputs.len()));
        }

        let input1 = inputs[0];
        let input2 = inputs[1];

        // Check for division by zero
        if input2.iter().any(|&x| x == 0.0) {
            return Err("Division by zero encountered".to_string());
        }

        let output = if input1.shape() == input2.shape() {
            input1 / input2
        } else {
            let output_shape = broadcast_shapes(input1.shape(), input2.shape())?;
            let mut output = ArrayD::zeros(output_shape);

            Zip::from(&mut output)
                .and_broadcast(input1)
                .and_broadcast(input2)
                .for_each(|o, &a, &b| *o = a / b);

            output
        };

        Ok(vec![output])
    }
}

/// Element-wise power: x ^ y
#[derive(Debug, Clone, Default)]
pub struct PowOp;

impl ExecutableOp for PowOp {
    fn name(&self) -> &str {
        "Pow"
    }

    fn num_inputs(&self) -> usize {
        2
    }

    fn num_outputs(&self) -> usize {
        1
    }

    fn infer_output_shapes(&self, input_shapes: &[&[usize]]) -> Result<Vec<Vec<usize>>, String> {
        if input_shapes.len() != 2 {
            return Err(format!("Pow expects 2 inputs, got {}", input_shapes.len()));
        }
        let output_shape = broadcast_shapes(input_shapes[0], input_shapes[1])?;
        Ok(vec![output_shape])
    }

    fn execute(&self, inputs: &[&ArrayD<f32>]) -> Result<Vec<ArrayD<f32>>, String> {
        if inputs.len() != 2 {
            return Err(format!("Pow expects 2 inputs, got {}", inputs.len()));
        }

        let input1 = inputs[0];
        let input2 = inputs[1];

        let output_shape = broadcast_shapes(input1.shape(), input2.shape())?;
        let mut output = ArrayD::zeros(output_shape.clone());

        Zip::from(&mut output)
            .and_broadcast(input1)
            .and_broadcast(input2)
            .for_each(|o, &a, &b| {
                *o = if a >= 0.0 {
                    a.powf(b)
                } else {
                    // Handle negative bases
                    if b.fract() == 0.0 {
                        // Integer power
                        a.powf(b)
                    } else {
                        // Fractional power of negative number results in NaN
                        f32::NAN
                    }
                }
            });

        Ok(vec![output])
    }
}

/// Element-wise minimum: min(x, y)
#[derive(Debug, Clone, Default)]
pub struct MinOp;

impl ExecutableOp for MinOp {
    fn name(&self) -> &str {
        "Min"
    }

    fn num_inputs(&self) -> usize {
        2
    }

    fn num_outputs(&self) -> usize {
        1
    }

    fn infer_output_shapes(&self, input_shapes: &[&[usize]]) -> Result<Vec<Vec<usize>>, String> {
        if input_shapes.len() != 2 {
            return Err(format!("Min expects 2 inputs, got {}", input_shapes.len()));
        }
        let output_shape = broadcast_shapes(input_shapes[0], input_shapes[1])?;
        Ok(vec![output_shape])
    }

    fn execute(&self, inputs: &[&ArrayD<f32>]) -> Result<Vec<ArrayD<f32>>, String> {
        if inputs.len() != 2 {
            return Err(format!("Min expects 2 inputs, got {}", inputs.len()));
        }

        let input1 = inputs[0];
        let input2 = inputs[1];

        let output_shape = broadcast_shapes(input1.shape(), input2.shape())?;
        let mut output = ArrayD::zeros(output_shape);

        Zip::from(&mut output)
            .and_broadcast(input1)
            .and_broadcast(input2)
            .for_each(|o, &a, &b| *o = a.min(b));

        Ok(vec![output])
    }
}

/// Element-wise maximum: max(x, y)
#[derive(Debug, Clone, Default)]
pub struct MaxOp;

impl ExecutableOp for MaxOp {
    fn name(&self) -> &str {
        "Max"
    }

    fn num_inputs(&self) -> usize {
        2
    }

    fn num_outputs(&self) -> usize {
        1
    }

    fn infer_output_shapes(&self, input_shapes: &[&[usize]]) -> Result<Vec<Vec<usize>>, String> {
        if input_shapes.len() != 2 {
            return Err(format!("Max expects 2 inputs, got {}", input_shapes.len()));
        }
        let output_shape = broadcast_shapes(input_shapes[0], input_shapes[1])?;
        Ok(vec![output_shape])
    }

    fn execute(&self, inputs: &[&ArrayD<f32>]) -> Result<Vec<ArrayD<f32>>, String> {
        if inputs.len() != 2 {
            return Err(format!("Max expects 2 inputs, got {}", inputs.len()));
        }

        let input1 = inputs[0];
        let input2 = inputs[1];

        let output_shape = broadcast_shapes(input1.shape(), input2.shape())?;
        let mut output = ArrayD::zeros(output_shape);

        Zip::from(&mut output)
            .and_broadcast(input1)
            .and_broadcast(input2)
            .for_each(|o, &a, &b| *o = a.max(b));

        Ok(vec![output])
    }
}

/// Element-wise less than: x < y
#[derive(Debug, Clone, Default)]
pub struct LessOp;

impl ExecutableOp for LessOp {
    fn name(&self) -> &str {
        "Less"
    }

    fn num_inputs(&self) -> usize {
        2
    }

    fn num_outputs(&self) -> usize {
        1
    }

    fn infer_output_shapes(&self, input_shapes: &[&[usize]]) -> Result<Vec<Vec<usize>>, String> {
        if input_shapes.len() != 2 {
            return Err(format!("Less expects 2 inputs, got {}", input_shapes.len()));
        }
        let output_shape = broadcast_shapes(input_shapes[0], input_shapes[1])?;
        Ok(vec![output_shape])
    }

    fn execute(&self, inputs: &[&ArrayD<f32>]) -> Result<Vec<ArrayD<f32>>, String> {
        if inputs.len() != 2 {
            return Err(format!("Less expects 2 inputs, got {}", inputs.len()));
        }

        let input1 = inputs[0];
        let input2 = inputs[1];

        let output_shape = broadcast_shapes(input1.shape(), input2.shape())?;
        let mut output = ArrayD::zeros(output_shape);

        Zip::from(&mut output)
            .and_broadcast(input1)
            .and_broadcast(input2)
            .for_each(|o, &a, &b| *o = if a < b { 1.0 } else { 0.0 });

        Ok(vec![output])
    }
}

/// Element-wise greater than: x > y
#[derive(Debug, Clone, Default)]
pub struct GreaterOp;

impl ExecutableOp for GreaterOp {
    fn name(&self) -> &str {
        "Greater"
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
                "Greater expects 2 inputs, got {}",
                input_shapes.len()
            ));
        }
        let output_shape = broadcast_shapes(input_shapes[0], input_shapes[1])?;
        Ok(vec![output_shape])
    }

    fn execute(&self, inputs: &[&ArrayD<f32>]) -> Result<Vec<ArrayD<f32>>, String> {
        if inputs.len() != 2 {
            return Err(format!("Greater expects 2 inputs, got {}", inputs.len()));
        }

        let input1 = inputs[0];
        let input2 = inputs[1];

        let output_shape = broadcast_shapes(input1.shape(), input2.shape())?;
        let mut output = ArrayD::zeros(output_shape);

        Zip::from(&mut output)
            .and_broadcast(input1)
            .and_broadcast(input2)
            .for_each(|o, &a, &b| *o = if a > b { 1.0 } else { 0.0 });

        Ok(vec![output])
    }
}

/// Element-wise less than or equal: x <= y
#[derive(Debug, Clone, Default)]
pub struct LessEqualOp;

impl ExecutableOp for LessEqualOp {
    fn name(&self) -> &str {
        "LessEqual"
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
                "LessEqual expects 2 inputs, got {}",
                input_shapes.len()
            ));
        }
        let output_shape = broadcast_shapes(input_shapes[0], input_shapes[1])?;
        Ok(vec![output_shape])
    }

    fn execute(&self, inputs: &[&ArrayD<f32>]) -> Result<Vec<ArrayD<f32>>, String> {
        if inputs.len() != 2 {
            return Err(format!("LessEqual expects 2 inputs, got {}", inputs.len()));
        }

        let input1 = inputs[0];
        let input2 = inputs[1];

        let output_shape = broadcast_shapes(input1.shape(), input2.shape())?;
        let mut output = ArrayD::zeros(output_shape);

        Zip::from(&mut output)
            .and_broadcast(input1)
            .and_broadcast(input2)
            .for_each(|o, &a, &b| *o = if a <= b { 1.0 } else { 0.0 });

        Ok(vec![output])
    }
}

/// Element-wise greater than or equal: x >= y
#[derive(Debug, Clone, Default)]
pub struct GreaterEqualOp;

impl ExecutableOp for GreaterEqualOp {
    fn name(&self) -> &str {
        "GreaterEqual"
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
                "GreaterEqual expects 2 inputs, got {}",
                input_shapes.len()
            ));
        }
        let output_shape = broadcast_shapes(input_shapes[0], input_shapes[1])?;
        Ok(vec![output_shape])
    }

    fn execute(&self, inputs: &[&ArrayD<f32>]) -> Result<Vec<ArrayD<f32>>, String> {
        if inputs.len() != 2 {
            return Err(format!(
                "GreaterEqual expects 2 inputs, got {}",
                inputs.len()
            ));
        }

        let input1 = inputs[0];
        let input2 = inputs[1];

        let output_shape = broadcast_shapes(input1.shape(), input2.shape())?;
        let mut output = ArrayD::zeros(output_shape);

        Zip::from(&mut output)
            .and_broadcast(input1)
            .and_broadcast(input2)
            .for_each(|o, &a, &b| *o = if a >= b { 1.0 } else { 0.0 });

        Ok(vec![output])
    }
}

/// Element-wise equality: x == y
#[derive(Debug, Clone, Default)]
pub struct EqualOp;

impl ExecutableOp for EqualOp {
    fn name(&self) -> &str {
        "Equal"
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
                "Equal expects 2 inputs, got {}",
                input_shapes.len()
            ));
        }
        let output_shape = broadcast_shapes(input_shapes[0], input_shapes[1])?;
        Ok(vec![output_shape])
    }

    fn execute(&self, inputs: &[&ArrayD<f32>]) -> Result<Vec<ArrayD<f32>>, String> {
        if inputs.len() != 2 {
            return Err(format!("Equal expects 2 inputs, got {}", inputs.len()));
        }

        let input1 = inputs[0];
        let input2 = inputs[1];

        let output_shape = broadcast_shapes(input1.shape(), input2.shape())?;
        let mut output = ArrayD::zeros(output_shape);

        Zip::from(&mut output)
            .and_broadcast(input1)
            .and_broadcast(input2)
            .for_each(|o, &a, &b| *o = if (a - b).abs() < 1e-6 { 1.0 } else { 0.0 });

        Ok(vec![output])
    }
}

/// Element-wise inequality: x != y
#[derive(Debug, Clone, Default)]
pub struct NotEqualOp;

impl ExecutableOp for NotEqualOp {
    fn name(&self) -> &str {
        "NotEqual"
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
                "NotEqual expects 2 inputs, got {}",
                input_shapes.len()
            ));
        }
        let output_shape = broadcast_shapes(input_shapes[0], input_shapes[1])?;
        Ok(vec![output_shape])
    }

    fn execute(&self, inputs: &[&ArrayD<f32>]) -> Result<Vec<ArrayD<f32>>, String> {
        if inputs.len() != 2 {
            return Err(format!("NotEqual expects 2 inputs, got {}", inputs.len()));
        }

        let input1 = inputs[0];
        let input2 = inputs[1];

        let output_shape = broadcast_shapes(input1.shape(), input2.shape())?;
        let mut output = ArrayD::zeros(output_shape);

        Zip::from(&mut output)
            .and_broadcast(input1)
            .and_broadcast(input2)
            .for_each(|o, &a, &b| *o = if (a - b).abs() >= 1e-6 { 1.0 } else { 0.0 });

        Ok(vec![output])
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::arr2;

    #[test]
    fn test_add_same_shape() {
        let op = AddOp;
        let input1 = arr2(&[[1.0, 2.0], [3.0, 4.0]]).into_dyn();
        let input2 = arr2(&[[5.0, 6.0], [7.0, 8.0]]).into_dyn();
        let result = op.execute(&[&input1, &input2]).unwrap();
        let expected = arr2(&[[6.0, 8.0], [10.0, 12.0]]).into_dyn();
        assert_eq!(result[0], expected);
    }

    #[test]
    fn test_sub() {
        let op = SubOp;
        let input1 = arr2(&[[5.0, 6.0], [7.0, 8.0]]).into_dyn();
        let input2 = arr2(&[[1.0, 2.0], [3.0, 4.0]]).into_dyn();
        let result = op.execute(&[&input1, &input2]).unwrap();
        let expected = arr2(&[[4.0, 4.0], [4.0, 4.0]]).into_dyn();
        assert_eq!(result[0], expected);
    }

    #[test]
    fn test_mul() {
        let op = MulOp;
        let input1 = arr2(&[[1.0, 2.0], [3.0, 4.0]]).into_dyn();
        let input2 = arr2(&[[2.0, 3.0], [4.0, 5.0]]).into_dyn();
        let result = op.execute(&[&input1, &input2]).unwrap();
        let expected = arr2(&[[2.0, 6.0], [12.0, 20.0]]).into_dyn();
        assert_eq!(result[0], expected);
    }

    #[test]
    fn test_div() {
        let op = DivOp;
        let input1 = arr2(&[[10.0, 6.0], [8.0, 4.0]]).into_dyn();
        let input2 = arr2(&[[2.0, 3.0], [4.0, 2.0]]).into_dyn();
        let result = op.execute(&[&input1, &input2]).unwrap();
        let expected = arr2(&[[5.0, 2.0], [2.0, 2.0]]).into_dyn();
        assert_eq!(result[0], expected);
    }

    #[test]
    fn test_div_by_zero() {
        let op = DivOp;
        let input1 = arr2(&[[1.0, 2.0]]).into_dyn();
        let input2 = arr2(&[[0.0, 1.0]]).into_dyn();
        let result = op.execute(&[&input1, &input2]);
        assert!(result.is_err());
        assert!(result.unwrap_err().contains("Division by zero"));
    }

    #[test]
    fn test_pow() {
        let op = PowOp;
        let input1 = arr2(&[[2.0, 3.0], [4.0, 5.0]]).into_dyn();
        let input2 = arr2(&[[2.0, 2.0], [0.5, 1.0]]).into_dyn();
        let result = op.execute(&[&input1, &input2]).unwrap();
        assert!((result[0][[0, 0]] - 4.0).abs() < 1e-5);
        assert!((result[0][[0, 1]] - 9.0).abs() < 1e-5);
        assert!((result[0][[1, 0]] - 2.0).abs() < 1e-5);
        assert!((result[0][[1, 1]] - 5.0).abs() < 1e-5);
    }

    #[test]
    fn test_min() {
        let op = MinOp;
        let input1 = arr2(&[[5.0, 2.0], [7.0, 4.0]]).into_dyn();
        let input2 = arr2(&[[3.0, 6.0], [7.0, 8.0]]).into_dyn();
        let result = op.execute(&[&input1, &input2]).unwrap();
        let expected = arr2(&[[3.0, 2.0], [7.0, 4.0]]).into_dyn();
        assert_eq!(result[0], expected);
    }

    #[test]
    fn test_max() {
        let op = MaxOp;
        let input1 = arr2(&[[5.0, 2.0], [7.0, 4.0]]).into_dyn();
        let input2 = arr2(&[[3.0, 6.0], [7.0, 8.0]]).into_dyn();
        let result = op.execute(&[&input1, &input2]).unwrap();
        let expected = arr2(&[[5.0, 6.0], [7.0, 8.0]]).into_dyn();
        assert_eq!(result[0], expected);
    }

    #[test]
    fn test_less() {
        let op = LessOp;
        let input1 = arr2(&[[1.0, 5.0], [3.0, 4.0]]).into_dyn();
        let input2 = arr2(&[[2.0, 4.0], [3.0, 5.0]]).into_dyn();
        let result = op.execute(&[&input1, &input2]).unwrap();
        let expected = arr2(&[[1.0, 0.0], [0.0, 1.0]]).into_dyn();
        assert_eq!(result[0], expected);
    }

    #[test]
    fn test_greater() {
        let op = GreaterOp;
        let input1 = arr2(&[[2.0, 4.0], [4.0, 6.0]]).into_dyn();
        let input2 = arr2(&[[1.0, 5.0], [3.0, 5.0]]).into_dyn();
        let result = op.execute(&[&input1, &input2]).unwrap();
        let expected = arr2(&[[1.0, 0.0], [1.0, 1.0]]).into_dyn();
        assert_eq!(result[0], expected);
    }

    #[test]
    fn test_broadcasting_scalar() {
        let op = AddOp;
        let input1 = arr2(&[[1.0, 2.0], [3.0, 4.0]]).into_dyn();
        let input2 = ndarray::ArrayD::from_elem(vec![1, 1], 10.0);
        let result = op.execute(&[&input1, &input2]).unwrap();
        let expected = arr2(&[[11.0, 12.0], [13.0, 14.0]]).into_dyn();
        assert_eq!(result[0], expected);
    }

    #[test]
    fn test_broadcasting_vector() {
        let op = MulOp;
        let input1 = arr2(&[[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]).into_dyn();
        let input2 = ndarray::ArrayD::from_elem(vec![1, 3], 2.0);
        let result = op.execute(&[&input1, &input2]).unwrap();
        let expected = arr2(&[[2.0, 4.0, 6.0], [8.0, 10.0, 12.0]]).into_dyn();
        assert_eq!(result[0], expected);
    }

    #[test]
    fn test_infer_output_shapes_broadcasting() {
        let op = AddOp;
        let shapes = vec![&[2, 3][..], &[1, 3][..]];
        let result = op.infer_output_shapes(&shapes).unwrap();
        assert_eq!(result, vec![vec![2, 3]]);
    }

    #[test]
    fn test_incorrect_num_inputs() {
        let op = AddOp;
        let input1 = arr2(&[[1.0, 2.0]]).into_dyn();
        let result = op.execute(&[&input1]);
        assert!(result.is_err());
        assert!(result.unwrap_err().contains("expects 2 inputs"));
    }

    #[test]
    fn test_incompatible_shapes() {
        let op = AddOp;
        let input1 = arr2(&[[1.0, 2.0], [3.0, 4.0]]).into_dyn();
        let input2 = arr2(&[[1.0, 2.0, 3.0]]).into_dyn();
        let result = op.execute(&[&input1, &input2]);
        assert!(result.is_err());
    }
}
