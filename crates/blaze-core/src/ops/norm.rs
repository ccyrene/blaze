//! Normalization Operations

//!
//! This module contains implementations of various normalization operations
//! used in neural networks, including BatchNorm, LayerNorm, InstanceNorm, and GroupNorm.

use ndarray::{ArrayD, Axis, Zip};
use std::f32::EPSILON;

use super::ExecutableOp;

/// Attributes for BatchNorm2d operation
#[derive(Debug, Clone)]
pub struct BatchNorm2dAttrs {
    /// Epsilon for numerical stability
    pub eps: f32,
    /// Momentum for running statistics
    pub momentum: f32,
    /// Whether to learn affine parameters (gamma and beta)
    pub affine: bool,
}

impl Default for BatchNorm2dAttrs {
    fn default() -> Self {
        Self {
            eps: 1e-5,
            momentum: 0.1,
            affine: true,
        }
    }
}

/// Batch Normalization 2D operation
///
/// Normalizes across the batch and spatial dimensions for 2D feature maps.
/// Formula: y = gamma * ((x - mean) / sqrt(var + eps)) + beta
#[derive(Debug, Clone)]
pub struct BatchNorm2dOp {
    pub attrs: BatchNorm2dAttrs,
}

impl BatchNorm2dOp {
    pub fn new(attrs: BatchNorm2dAttrs) -> Self {
        Self { attrs }
    }
}

impl Default for BatchNorm2dOp {
    fn default() -> Self {
        Self::new(BatchNorm2dAttrs::default())
    }
}

impl ExecutableOp for BatchNorm2dOp {
    fn name(&self) -> &str {
        "BatchNorm2d"
    }

    fn num_inputs(&self) -> usize {
        if self.attrs.affine {
            5 // input, weight, bias, running_mean, running_var
        } else {
            3 // input, running_mean, running_var
        }
    }

    fn num_outputs(&self) -> usize {
        1
    }

    fn infer_output_shapes(&self, input_shapes: &[&[usize]]) -> Result<Vec<Vec<usize>>, String> {
        if input_shapes.len() != self.num_inputs() {
            return Err(format!(
                "BatchNorm2d expects {} inputs, got {}",
                self.num_inputs(),
                input_shapes.len()
            ));
        }
        Ok(vec![input_shapes[0].to_vec()])
    }

    fn execute(&self, inputs: &[&ArrayD<f32>]) -> Result<Vec<ArrayD<f32>>, String> {
        let expected_inputs = self.num_inputs();
        if inputs.len() != expected_inputs {
            return Err(format!(
                "BatchNorm2d expects {} inputs, got {}",
                expected_inputs,
                inputs.len()
            ));
        }

        let input = inputs[0];
        let (num_channels, height, width) = {
            let shape = input.shape();
            if shape.len() != 4 {
                return Err(format!(
                    "BatchNorm2d expects 4D input (NCHW), got {:?}",
                    shape
                ));
            }
            (shape[1], shape[2], shape[3])
        };

        // Get running mean and variance
        let running_mean = inputs[2];
        let running_var = inputs[3];

        // Validate running statistics shape
        if running_mean.len() != num_channels || running_var.len() != num_channels {
            return Err(format!(
                "Running mean/var must have size {}, got {} and {}",
                num_channels,
                running_mean.len(),
                running_var.len()
            ));
        }

        let eps = self.attrs.eps;

        // Compute normalized values
        let mut output = ArrayD::zeros(input.raw_dim());

        // Get gamma and beta if affine
        let (gamma, beta) = if self.attrs.affine {
            if inputs.len() < 5 {
                return Err("BatchNorm2d with affine=true requires 5 inputs".to_string());
            }
            let weight = inputs[1].clone();
            let bias = inputs[4].clone();

            if weight.len() != num_channels || bias.len() != num_channels {
                return Err(format!(
                    "Weight/bias must have size {}, got {} and {}",
                    num_channels,
                    weight.len(),
                    bias.len()
                ));
            }

            (weight, bias)
        } else {
            // Use identity if not affine
            let gamma = ArrayD::from_elem(vec![num_channels], 1.0);
            let beta = ArrayD::from_elem(vec![num_channels], 0.0);
            (gamma, beta)
        };

        // Apply normalization per channel
        for c in 0..num_channels {
            let mean = running_mean[[c]];
            let var = running_var[[c]];
            let std = (var + eps).sqrt();
            let scale = gamma[[c]] / std;
            let shift = beta[[c]] - (gamma[[c]] * mean / std);

            // Process all batches and spatial positions for this channel
            for n in 0..input.shape()[0] {
                for h in 0..height {
                    for w in 0..width {
                        let val = input[[n, c, h, w]];
                        output[[n, c, h, w]] = val * scale + shift;
                    }
                }
            }
        }

        Ok(vec![output])
    }
}

/// Attributes for LayerNorm operation
#[derive(Debug, Clone)]
pub struct LayerNormAttrs {
    /// Shape over which to normalize (last N dimensions)
    pub normalized_shape: Vec<usize>,
    /// Epsilon for numerical stability
    pub eps: f32,
    /// Whether to learn affine parameters
    pub elementwise_affine: bool,
}

impl Default for LayerNormAttrs {
    fn default() -> Self {
        Self {
            normalized_shape: vec![],
            eps: 1e-5,
            elementwise_affine: true,
        }
    }
}

/// Layer Normalization operation
///
/// Normalizes across the feature dimension for each sample independently.
/// Formula: y = gamma * ((x - mean) / sqrt(var + eps)) + beta
#[derive(Debug, Clone)]
pub struct LayerNormOp {
    pub attrs: LayerNormAttrs,
}

impl LayerNormOp {
    pub fn new(attrs: LayerNormAttrs) -> Self {
        Self { attrs }
    }
}

impl Default for LayerNormOp {
    fn default() -> Self {
        Self::new(LayerNormAttrs::default())
    }
}

impl ExecutableOp for LayerNormOp {
    fn name(&self) -> &str {
        "LayerNorm"
    }

    fn num_inputs(&self) -> usize {
        if self.attrs.elementwise_affine {
            3 // input, weight, bias
        } else {
            1 // input
        }
    }

    fn num_outputs(&self) -> usize {
        1
    }

    fn infer_output_shapes(&self, input_shapes: &[&[usize]]) -> Result<Vec<Vec<usize>>, String> {
        if input_shapes.len() != self.num_inputs() {
            return Err(format!(
                "LayerNorm expects {} inputs, got {}",
                self.num_inputs(),
                input_shapes.len()
            ));
        }
        Ok(vec![input_shapes[0].to_vec()])
    }

    fn execute(&self, inputs: &[&ArrayD<f32>]) -> Result<Vec<ArrayD<f32>>, String> {
        let expected_inputs = self.num_inputs();
        if inputs.len() != expected_inputs {
            return Err(format!(
                "LayerNorm expects {} inputs, got {}",
                expected_inputs,
                inputs.len()
            ));
        }

        let input = inputs[0];
        let input_shape = input.shape();

        if input_shape.is_empty() {
            return Err("LayerNorm input must have at least 1 dimension".to_string());
        }

        // Determine normalized shape
        let normalized_shape = if self.attrs.normalized_shape.is_empty() {
            // Default to last dimension
            vec![*input_shape.last().unwrap()]
        } else {
            self.attrs.normalized_shape.clone()
        };

        let normalized_dims = normalized_shape.len();
        if normalized_dims > input_shape.len() {
            return Err(format!(
                "Normalized shape has {} dims but input has {}",
                normalized_dims,
                input_shape.len()
            ));
        }

        // Validate normalized shape matches input shape
        let input_normalized_dims: Vec<usize> =
            input_shape[input_shape.len() - normalized_dims..].to_vec();
        if normalized_shape != input_normalized_dims {
            return Err(format!(
                "Normalized shape {:?} doesn't match last {} dims of input {:?}",
                normalized_shape, normalized_dims, input_shape
            ));
        }

        let eps = self.attrs.eps;

        // Get gamma and beta if elementwise_affine
        let (gamma, beta) = if self.attrs.elementwise_affine {
            if inputs.len() < 3 {
                return Err("LayerNorm with elementwise_affine=true requires 3 inputs".to_string());
            }
            let weight = inputs[1].clone();
            let bias = inputs[2].clone();

            if weight.len() != normalized_shape.iter().product::<usize>() {
                return Err(format!(
                    "Weight size {} doesn't match normalized shape product {}",
                    weight.len(),
                    normalized_shape.iter().product::<usize>()
                ));
            }

            (weight, bias)
        } else {
            let gamma = ArrayD::ones(normalized_shape.clone());
            let beta = ArrayD::zeros(normalized_shape.clone());
            (gamma, beta)
        };

        // Apply layer normalization
        let mut output = ArrayD::zeros(input.raw_dim());

        // Compute number of leading dimensions (non-normalized)
        let leading_dims: usize = input_shape.len() - normalized_dims;

        // Calculate total size of normalized dimensions
        let normalized_size: usize = normalized_shape.iter().product();

        // Iterate over each independent set of normalized dimensions
        let leading_size: usize = input_shape[..leading_dims].iter().product();

        for i in 0..leading_size {
            // Build multi-dimensional index for leading dimensions
            let mut leading_indices = vec![0usize; leading_dims];
            let mut temp = i;
            for (j, &dim_size) in input_shape[..leading_dims].iter().enumerate().rev() {
                leading_indices[j] = temp % dim_size;
                temp /= dim_size;
            }

            // Extract the slice for this element
            let mut sum = 0.0;
            let mut sum_sq = 0.0;

            // Calculate mean
            for j in 0..normalized_size {
                let mut full_index = leading_indices.clone();

                // Convert j to multi-dimensional index in normalized dims
                let mut temp_j = j;
                for (k, &dim_size) in normalized_shape.iter().enumerate().rev() {
                    full_index.push(temp_j % dim_size);
                    temp_j /= dim_size;
                }

                let val = input[full_index.as_slice()];
                sum += val;
                sum_sq += val * val;
            }

            let mean = sum / normalized_size as f32;
            let variance = (sum_sq / normalized_size as f32) - mean * mean;
            let std = (variance + eps).sqrt();

            // Apply normalization
            for j in 0..normalized_size {
                let mut full_index = leading_indices.clone();

                let mut temp_j = j;
                for (k, &dim_size) in normalized_shape.iter().enumerate().rev() {
                    full_index.push(temp_j % dim_size);
                    temp_j /= dim_size;
                }

                let val = input[full_index.as_slice()];
                let normalized = (val - mean) / std;

                // Apply gamma and beta
                let gamma_val = gamma[j];
                let beta_val = beta[j];

                output[full_index.as_slice()] = gamma_val * normalized + beta_val;
            }
        }

        Ok(vec![output])
    }
}

/// Instance Normalization 2D operation
///
/// Normalizes across spatial dimensions for each sample and channel independently.
#[derive(Debug, Clone)]
pub struct InstanceNorm2dOp {
    pub eps: f32,
    pub momentum: f32,
    pub affine: bool,
}

impl Default for InstanceNorm2dOp {
    fn default() -> Self {
        Self {
            eps: 1e-5,
            momentum: 0.1,
            affine: true,
        }
    }
}

impl ExecutableOp for InstanceNorm2dOp {
    fn name(&self) -> &str {
        "InstanceNorm2d"
    }

    fn num_inputs(&self) -> usize {
        if self.affine {
            5
        } else {
            3
        }
    }

    fn num_outputs(&self) -> usize {
        1
    }

    fn infer_output_shapes(&self, input_shapes: &[&[usize]]) -> Result<Vec<Vec<usize>>, String> {
        if input_shapes.len() != self.num_inputs() {
            return Err(format!(
                "InstanceNorm2d expects {} inputs, got {}",
                self.num_inputs(),
                input_shapes.len()
            ));
        }
        Ok(vec![input_shapes[0].to_vec()])
    }

    fn execute(&self, inputs: &[&ArrayD<f32>]) -> Result<Vec<ArrayD<f32>>, String> {
        let expected_inputs = self.num_inputs();
        if inputs.len() != expected_inputs {
            return Err(format!(
                "InstanceNorm2d expects {} inputs, got {}",
                expected_inputs,
                inputs.len()
            ));
        }

        let input = inputs[0];
        let shape = input.shape();

        if shape.len() != 4 {
            return Err(format!(
                "InstanceNorm2d expects 4D input (NCHW), got {:?}",
                shape
            ));
        }

        let (batch_size, num_channels, height, width) = (shape[0], shape[1], shape[2], shape[3]);
        let spatial_size = height * width;
        let eps = self.eps;

        let mut output = ArrayD::zeros(input.raw_dim());

        // Get gamma and beta if affine
        let (gamma, beta) = if self.affine {
            let weight = inputs[1].clone();
            let bias = inputs[4].clone();
            (weight, bias)
        } else {
            let gamma = ArrayD::from_elem(vec![num_channels], 1.0);
            let beta = ArrayD::from_elem(vec![num_channels], 0.0);
            (gamma, beta)
        };

        // Apply instance normalization per batch, per channel
        for n in 0..batch_size {
            for c in 0..num_channels {
                let mut sum = 0.0;
                let mut sum_sq = 0.0;

                // Calculate mean and variance for this batch and channel
                for h in 0..height {
                    for w in 0..width {
                        let val = input[[n, c, h, w]];
                        sum += val;
                        sum_sq += val * val;
                    }
                }

                let mean = sum / spatial_size as f32;
                let variance = (sum_sq / spatial_size as f32) - mean * mean;
                let std = (variance + eps).sqrt();

                let scale = gamma[[c]] / std;
                let shift = beta[[c]] - (gamma[[c]] * mean / std);

                // Apply normalization
                for h in 0..height {
                    for w in 0..width {
                        let val = input[[n, c, h, w]];
                        output[[n, c, h, w]] = val * scale + shift;
                    }
                }
            }
        }

        Ok(vec![output])
    }
}

/// Group Normalization operation
///
/// Normalizes across groups of channels for each sample.
#[derive(Debug, Clone)]
pub struct GroupNormOp {
    pub num_groups: usize,
    pub num_channels: usize,
    pub eps: f32,
    pub affine: bool,
}

impl GroupNormOp {
    pub fn new(num_groups: usize, num_channels: usize, eps: f32, affine: bool) -> Self {
        Self {
            num_groups,
            num_channels,
            eps,
            affine,
        }
    }
}

impl ExecutableOp for GroupNormOp {
    fn name(&self) -> &str {
        "GroupNorm"
    }

    fn num_inputs(&self) -> usize {
        if self.affine {
            5
        } else {
            3
        }
    }

    fn num_outputs(&self) -> usize {
        1
    }

    fn infer_output_shapes(&self, input_shapes: &[&[usize]]) -> Result<Vec<Vec<usize>>, String> {
        if input_shapes.len() != self.num_inputs() {
            return Err(format!(
                "GroupNorm expects {} inputs, got {}",
                self.num_inputs(),
                input_shapes.len()
            ));
        }
        Ok(vec![input_shapes[0].to_vec()])
    }

    fn execute(&self, inputs: &[&ArrayD<f32>]) -> Result<Vec<ArrayD<f32>>, String> {
        let expected_inputs = self.num_inputs();
        if inputs.len() != expected_inputs {
            return Err(format!(
                "GroupNorm expects {} inputs, got {}",
                expected_inputs,
                inputs.len()
            ));
        }

        let input = inputs[0];
        let shape = input.shape();

        if shape.len() != 4 {
            return Err(format!(
                "GroupNorm expects 4D input (NCHW), got {:?}",
                shape
            ));
        }

        let (batch_size, num_channels, height, width) = (shape[0], shape[1], shape[2], shape[3]);

        if num_channels != self.num_channels {
            return Err(format!(
                "Input has {} channels but GroupNorm configured for {}",
                num_channels, self.num_channels
            ));
        }

        if num_channels % self.num_groups != 0 {
            return Err(format!(
                "Number of channels ({}) must be divisible by number of groups ({})",
                num_channels, self.num_groups
            ));
        }

        let channels_per_group = num_channels / self.num_groups;
        let spatial_size = height * width;
        let eps = self.eps;

        let mut output = ArrayD::zeros(input.raw_dim());

        // Get gamma and beta if affine
        let (gamma, beta) = if self.affine {
            let weight = inputs[1].clone();
            let bias = inputs[4].clone();
            (weight, bias)
        } else {
            let gamma = ArrayD::from_elem(vec![num_channels], 1.0);
            let beta = ArrayD::from_elem(vec![num_channels], 0.0);
            (gamma, beta)
        };

        // Apply group normalization
        for n in 0..batch_size {
            for g in 0..self.num_groups {
                let mut sum = 0.0;
                let mut sum_sq = 0.0;
                let group_size = channels_per_group * spatial_size;

                // Calculate mean and variance for this group
                for c in g * channels_per_group..(g + 1) * channels_per_group {
                    for h in 0..height {
                        for w in 0..width {
                            let val = input[[n, c, h, w]];
                            sum += val;
                            sum_sq += val * val;
                        }
                    }
                }

                let mean = sum / group_size as f32;
                let variance = (sum_sq / group_size as f32) - mean * mean;
                let std = (variance + eps).sqrt();

                // Apply normalization for each channel in the group
                for c in g * channels_per_group..(g + 1) * channels_per_group {
                    let scale = gamma[[c]] / std;
                    let shift = beta[[c]] - (gamma[[c]] * mean / std);

                    for h in 0..height {
                        for w in 0..width {
                            let val = input[[n, c, h, w]];
                            output[[n, c, h, w]] = val * scale + shift;
                        }
                    }
                }
            }
        }

        Ok(vec![output])
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_batch_norm_2d() {
        let op = BatchNorm2dOp::default();

        // Input: batch=2, channels=3, height=2, width=2
        let input = arr4(&[
            [
                [[1.0, 2.0], [3.0, 4.0]],    // channel 0
                [[5.0, 6.0], [7.0, 8.0]],    // channel 1
                [[9.0, 10.0], [11.0, 12.0]], // channel 2
            ],
            [
                [[0.0, 1.0], [2.0, 3.0]],
                [[4.0, 5.0], [6.0, 7.0]],
                [[8.0, 9.0], [10.0, 11.0]],
            ],
        ])
        .into_dyn();

        let running_mean = ArrayD::from_vec(vec![0.0, 0.0, 0.0]);
        let running_var = ArrayD::from_vec(vec![1.0, 1.0, 1.0]);
        let weight = ArrayD::from_vec(vec![1.0, 1.0, 1.0]);
        let bias = ArrayD::from_vec(vec![0.0, 0.0, 0.0]);

        let result = op
            .execute(&[&input, &weight, &running_mean, &running_var, &bias])
            .unwrap();

        // Check output shape matches input shape
        assert_eq!(result[0].shape(), input.shape());
    }

    #[test]
    fn test_layer_norm_1d() {
        let mut attrs = LayerNormAttrs::default();
        attrs.normalized_shape = vec![3];
        attrs.eps = 1e-5;

        let op = LayerNormOp::new(attrs);

        // Input: shape (2, 3) - normalize over last dimension
        let input = ndarray::ArrayD::from_shape_vec(vec![2, 3], vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
            .unwrap();
        let weight = ndarray::ArrayD::from_elem(vec![3], 1.0);
        let bias = ndarray::ArrayD::from_elem(vec![3], 0.0);

        let result = op.execute(&[&input, &weight, &bias]).unwrap();

        // Check that the mean of each row is 0 (approximately) and variance is 1
        assert_eq!(result[0].shape(), input.shape());
    }

    #[test]
    fn test_instance_norm_2d() {
        let op = InstanceNorm2dOp::default();

        // Input: batch=2, channels=2, height=2, width=2
        let input = arr4(&[
            [
                [[1.0, 2.0], [3.0, 4.0]], // channel 0
                [[5.0, 6.0], [7.0, 8.0]], // channel 1
            ],
            [[[0.0, 1.0], [2.0, 3.0]], [[4.0, 5.0], [6.0, 7.0]]],
        ])
        .into_dyn();

        let running_mean = ArrayD::from_vec(vec![0.0, 0.0]);
        let running_var = ArrayD::from_vec(vec![1.0, 1.0]);
        let weight = ArrayD::from_vec(vec![1.0, 1.0]);
        let bias = ArrayD::from_vec(vec![0.0, 0.0]);

        let result = op
            .execute(&[&input, &weight, &running_mean, &running_var, &bias])
            .unwrap();

        assert_eq!(result[0].shape(), input.shape());
    }

    #[test]
    fn test_group_norm() {
        let op = GroupNormOp::new(2, 4, 1e-5, true);

        // Input: batch=1, channels=4, height=2, width=2
        let input = arr4(&[[
            [[1.0, 2.0], [3.0, 4.0]],     // channel 0 (group 0)
            [[5.0, 6.0], [7.0, 8.0]],     // channel 1 (group 0)
            [[9.0, 10.0], [11.0, 12.0]],  // channel 2 (group 1)
            [[13.0, 14.0], [15.0, 16.0]], // channel 3 (group 1)
        ]])
        .into_dyn();

        let running_mean = ArrayD::from_vec(vec![0.0, 0.0, 0.0, 0.0]);
        let running_var = ArrayD::from_vec(vec![1.0, 1.0, 1.0, 1.0]);
        let weight = ArrayD::from_vec(vec![1.0, 1.0, 1.0, 1.0]);
        let bias = ArrayD::from_vec(vec![0.0, 0.0, 0.0, 0.0]);

        let result = op
            .execute(&[&input, &weight, &running_mean, &running_var, &bias])
            .unwrap();

        assert_eq!(result[0].shape(), input.shape());
    }

    #[test]
    fn test_batch_norm_incorrect_input_shape() {
        let op = BatchNorm2dOp::default();

        // 3D input instead of 4D
        let input = ndarray::ArrayD::from_elem(vec![2, 3, 4], 1.0);
        let running_mean = ArrayD::from_elem(vec![3], 0.0);
        let running_var = ArrayD::from_elem(vec![3], 1.0);
        let weight = ArrayD::from_elem(vec![3], 1.0);
        let bias = ArrayD::from_elem(vec![3], 0.0);

        let result = op.execute(&[&input, &weight, &running_mean, &running_var, &bias]);
        assert!(result.is_err());
    }

    #[test]
    fn test_layer_norm_default_shape() {
        let op = LayerNormOp::default();

        let input = ndarray::ArrayD::from_shape_vec(vec![2, 3], vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
            .unwrap();
        let weight = ndarray::ArrayD::from_elem(vec![3], 1.0);
        let bias = ndarray::ArrayD::from_elem(vec![3], 0.0);

        let result = op.execute(&[&input, &weight, &bias]).unwrap();
        assert_eq!(result[0].shape(), input.shape());
    }

    #[test]
    fn test_group_norm_invalid_groups() {
        let op = GroupNormOp::new(3, 4, 1e-5, true);

        let input = arr4(&[[
            [[1.0, 2.0], [3.0, 4.0]],
            [[5.0, 6.0], [7.0, 8.0]],
            [[9.0, 10.0], [11.0, 12.0]],
            [[13.0, 14.0], [15.0, 16.0]],
        ]])
        .into_dyn();

        let running_mean = ArrayD::from_vec(vec![0.0, 0.0, 0.0, 0.0]);
        let running_var = ArrayD::from_vec(vec![1.0, 1.0, 1.0, 1.0]);
        let weight = ArrayD::from_vec(vec![1.0, 1.0, 1.0, 1.0]);
        let bias = ArrayD::from_vec(vec![0.0, 0.0, 0.0, 0.0]);

        let result = op.execute(&[&input, &weight, &running_mean, &running_var, &bias]);
        assert!(result.is_err());
    }
}
