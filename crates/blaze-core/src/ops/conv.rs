```path/to/blaze/crates/blaze-core/src/ops/conv.rs//! Convolution Operations
//!
//! This module contains implementations of convolution operations,
//! particularly focusing on 2D convolutions which are the backbone
//! of CNNs (Convolutional Neural Networks).

use ndarray::{ArrayD, ArrayView, ArrayViewD, Array4, Ix2, Ix4, s};
use std::fmt;

use super::ExecutableOp;

/// Attributes for 2D convolution operation
#[derive(Debug, Clone, Copy)]
pub struct Conv2dAttrs {
    /// Height and width of the convolution kernel
    pub kernel_size: (usize, usize),

    /// Stride for height and width
    pub stride: (usize, usize),

    /// Padding for height and width (total padding on each side)
    pub padding: (usize, usize),

    /// Dilation for height and width
    pub dilation: (usize, usize),

    /// Number of groups for grouped convolution
    pub groups: usize,

    /// Whether bias is used
    pub has_bias: bool,
}

impl Conv2dAttrs {
    /// Creates new Conv2d attributes with default values
    pub fn new(kernel_size: (usize, usize)) -> Self {
        Self {
            kernel_size,
            stride: (1, 1),
            padding: (0, 0),
            dilation: (1, 1),
            groups: 1,
            has_bias: false,
        }
    }

    /// Sets stride
    pub fn stride(mut self, stride: (usize, usize)) -> Self {
        self.stride = stride;
        self
    }

    /// Sets padding
    pub fn padding(mut self, padding: (usize, usize)) -> Self {
        self.padding = padding;
        self
    }

    /// Sets dilation
    pub fn dilation(mut self, dilation: (usize, usize)) -> Self {
        self.dilation = dilation;
        self
    }

    /// Sets groups
    pub fn groups(mut self, groups: usize) -> Self {
        self.groups = groups;
        self
    }

    /// Sets whether bias is used
    pub fn has_bias(mut self, has_bias: bool) -> Self {
        self.has_bias = has_bias;
        self
    }

    /// Computes the output spatial dimensions given input dimensions
    pub fn compute_output_shape(&self, input_h: usize, input_w: usize) -> (usize, usize) {
        let (kh, kw) = self.kernel_size;
        let (sh, sw) = self.stride;
        let (ph, pw) = self.padding;
        let (dh, dw) = self.dilation;

        // Effective kernel size with dilation
        let kh_eff = dh * (kh - 1) + 1;
        let kw_eff = dw * (kw - 1) + 1;

        // Output dimensions
        let output_h = (input_h + 2 * ph - kh_eff) / sh + 1;
        let output_w = (input_w + 2 * pw - kw_eff) / sw + 1;

        (output_h, output_w)
    }
}

impl fmt::Display for Conv2dAttrs {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "Conv2dAttrs(kernel_size={:?}, stride={:?}, padding={:?}, dilation={:?}, groups={}, has_bias={})",
            self.kernel_size, self.stride, self.padding, self.dilation, self.groups, self.has_bias
        )
    }
}

/// 2D Convolution operation
///
/// This implementation uses the im2col + GEMM approach, which transforms
/// the convolution into a matrix multiplication problem. This is efficient
/// and leverages optimized BLAS routines.
#[derive(Debug, Clone)]
pub struct Conv2dOp {
    pub attrs: Conv2dAttrs,
}

impl Conv2dOp {
    /// Creates a new Conv2d operation with the given attributes
    pub fn new(attrs: Conv2dAttrs) -> Self {
        Self { attrs }
    }

    /// Creates a standard 2D convolution with kernel size only
    pub fn from_kernel_size(kernel_size: (usize, usize)) -> Self {
        Self::new(Conv2dAttrs::new(kernel_size))
    }

    /// Performs im2col transformation on the input
    ///
    /// This transforms a 4D input tensor (N, C, H, W) into a 2D matrix
    /// where each column is a receptive field patch that will be multiplied
    /// by the flattened kernel.
    fn im2col(
        input: &ArrayViewD<f32>,
        kernel_size: (usize, usize),
        stride: (usize, usize),
        padding: (usize, usize),
        dilation: (usize, usize),
    ) -> ArrayD<f32> {
        let input_shape = input.shape();
        let (n, c, h, w) = (
            input_shape[0],
            input_shape[1],
            input_shape[2],
            input_shape[3],
        );

        let (kh, kw) = kernel_size;
        let (sh, sw) = stride;
        let (ph, pw) = padding;
        let (dh, dw) = dilation;

        // Effective kernel size
        let kh_eff = dh * (kh - 1) + 1;
        let kw_eff = dw * (kw - 1) + 1;

        // Output spatial dimensions
        let out_h = (h + 2 * ph - kh_eff) / sh + 1;
        let out_w = (w + 2 * pw - kw_eff) / sw + 1;

        // Output size for each channel
        let col_size = c * kh * kw;
        let out_size = out_h * out_w;

        // Create padded input if necessary
        let padded = if ph > 0 || pw > 0 {
            let padded_h = h + 2 * ph;
            let padded_w = w + 2 * pw;
            let mut padded = Array4::zeros((n, c, padded_h, padded_w));

            for i in 0..n {
                for j in 0..c {
                    let mut padded_view = padded.slice_mut(s![i, j, ph..ph+h, pw..pw+w]);
                    padded_view.assign(&input.slice(s![i, j, .., ..]));
                }
            }
            padded.into_dyn()
        } else {
            input.to_owned()
        };

        // Transform to im2col matrix: (n, c*kh*kw, out_h*out_w)
        let mut col_matrix = ArrayD::zeros(vec![n, col_size, out_size]);

        for i in 0..n {
            for out_y in 0..out_h {
                for out_x in 0..out_w {
                    let in_y = out_y * sh;
                    let in_x = out_x * sw;
                    let out_idx = out_y * out_w + out_x;

                    for ci in 0..c {
                        for ky in 0..kh {
                            let kx_start = ky * dh;
                            for kx in 0..kw {
                                let kx_start_dw = kx * dw;
                                let row = ci * kh * kw + ky * kw + kx;

                                if in_y + kx_start < padded_shape()[2] && in_x + kx_start_dw < padded_shape()[3] {
                                    col_matrix[[i, row, out_idx]] =
                                        padded[[i, ci, in_y + kx_start, in_x + kx_start_dw]];
                                }
                            }
                        }
                    }
                }
            }
        }

        col_matrix
    }

    /// Helper to get padded shape (simplified - in real implementation, use actual padded array shape)
    fn padded_shape(&self) -> [usize; 4] {
        // This is a placeholder - actual implementation would track the padded dimensions
        [0, 0, 0, 0]
    }
}

impl ExecutableOp for Conv2dOp {
    fn name(&self) -> &str {
        "Conv2d"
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
        if input_shapes.len() < 2 {
            return Err(format!(
                "Conv2d expects at least 2 inputs (input, weight), got {}",
                input_shapes.len()
            ));
        }

        let input_shape = input_shapes[0];
        let weight_shape = input_shapes[1];

        // Validate input shape (N, C, H, W)
        if input_shape.len() != 4 {
            return Err(format!(
                "Conv2d input must be 4D (N, C, H, W), got {}D",
                input_shape.len()
            ));
        }

        // Validate weight shape (out_channels, in_channels/groups, kH, kW)
        if weight_shape.len() != 4 {
            return Err(format!(
                "Conv2d weight must be 4D (out_channels, in_channels/groups, kH, kW), got {}D",
                weight_shape.len()
            ));
        }

        let (n, c_in, h_in, w_in) = (
            input_shape[0],
            input_shape[1],
            input_shape[2],
            input_shape[3],
        );

        let c_out = weight_shape[0];
        let kh = weight_shape[2];
        let kw = weight_shape[3];

        // Verify kernel size matches attributes
        if kh != self.attrs.kernel_size.0 || kw != self.attrs.kernel_size.1 {
            return Err(format!(
                "Conv2d weight kernel size ({}, {}) doesn't match attributes ({:?})",
                kh, kw, self.attrs.kernel_size
            ));
        }

        // Compute output spatial dimensions
        let (h_out, w_out) = self.attrs.compute_output_shape(h_in, w_in);

        Ok(vec![vec![n, c_out, h_out, w_out]])
    }

    fn execute(&self, inputs: &[&ArrayD<f32>]) -> Result<Vec<ArrayD<f32>>, String> {
        if inputs.len() < 2 {
            return Err(format!(
                "Conv2d expects at least 2 inputs, got {}",
                inputs.len()
            ));
        }

        let input = inputs[0];
        let weight = inputs[1];

        // Get shapes
        let input_shape = input.shape();
        let weight_shape = weight.shape();

        let (n, c_in, h_in, w_in) = (
            input_shape[0],
            input_shape[1],
            input_shape[2],
            input_shape[3],
        );

        let c_out = weight_shape[0];
        let (kh, kw) = self.attrs.kernel_size;

        // Compute output dimensions
        let (h_out, w_out) = self.attrs.compute_output_shape(h_in, w_in);
        let out_size = h_out * w_out;

        // Reshape weight to 2D: (out_channels, in_channels * kh * kw)
        let weight_2d = weight.view().into_shape((c_out, weight_shape[1] * kh * kw))
            .map_err(|e| format!("Failed to reshape weight: {}", e))?;

        // Reshape input for processing
        let input_4d = input.view().into_shape((n, c_in, h_in, w_in))
            .map_err(|e| format!("Failed to reshape input: {}", e))?;

        // Output tensor
        let mut output = ArrayD::zeros(vec![n, c_out, h_out, w_out]);

        // Process each sample in batch
        for i in 0..n {
            let input_sample = input_4d.slice(s![i, .., .., ..]);

            // Perform im2col transformation
            let col_matrix = Self::im2col(
                &input_sample.into_dyn(),
                self.attrs.kernel_size,
                self.attrs.stride,
                self.attrs.padding,
                self.attrs.dilation,
            );

            // Matrix multiplication: weight_2d (out_channels, c_in*kh*kw) @ col_matrix (c_in*kh*kw, out_size)
            // Result: (out_channels, out_size)
            let col_matrix_view = col_matrix.view().into_shape((weight_shape[1] * kh * kw, out_size))
                .map_err(|e| format!("Failed to reshape col_matrix: {}", e))?;

            // Perform GEMM
            let mut output_sample = ArrayD::zeros(vec![c_out, out_size]);

            for j in 0..c_out {
                for k in 0..out_size {
                    let mut sum = 0.0;
                    for l in 0..(weight_shape[1] * kh * kw) {
                        sum += weight_2d[[j, l]] * col_matrix_view[[l, k]];
                    }
                    output_sample[[j, k]] = sum;
                }
            }

            // Add bias if present
            if self.attrs.has_bias && inputs.len() >= 3 {
                let bias = inputs[2];
                let bias_len = bias.len();

                for j in 0..c_out {
                    if j < bias_len {
                        for k in 0..out_size {
                            output_sample[[j, k]] += bias[j];
                        }
                    }
                }
            }

            // Reshape output_sample and assign to output
            let output_sample_2d = output_sample.into_shape((c_out, h_out, w_out))
                .map_err(|e| format!("Failed to reshape output_sample: {}", e))?;

            for j in 0..c_out {
                for k in 0..h_out {
                    for l in 0..w_out {
                        output[[i, j, k, l]] = output_sample_2d[[j, k, l]];
                    }
                }
            }
        }

        Ok(vec![output])
    }
}

/// Depthwise 2D Convolution operation
///
/// A depthwise convolution applies a separate filter to each input channel.
/// This is more efficient than standard convolution when the number of input channels
/// is large and is commonly used in MobileNet architectures.
#[derive(Debug, Clone)]
pub struct DepthwiseConv2dOp {
    pub kernel_size: (usize, usize),
    pub stride: (usize, usize),
    pub padding: (usize, usize),
    pub dilation: (usize, usize),
    pub depth_multiplier: usize,
}

impl DepthwiseConv2dOp {
    pub fn new(kernel_size: (usize, usize)) -> Self {
        Self {
            kernel_size,
            stride: (1, 1),
            padding: (0, 0),
            dilation: (1, 1),
            depth_multiplier: 1,
        }
    }

    pub fn stride(mut self, stride: (usize, usize)) -> Self {
        self.stride = stride;
        self
    }

    pub fn padding(mut self, padding: (usize, usize)) -> Self {
        self.padding = padding;
        self
    }

    pub fn dilation(mut self, dilation: (usize, usize)) -> Self {
        self.dilation = dilation;
        self
    }

    pub fn depth_multiplier(mut self, depth_multiplier: usize) -> Self {
        self.depth_multiplier = depth_multiplier;
        self
    }
}

impl ExecutableOp for DepthwiseConv2dOp {
    fn name(&self) -> &str {
        "DepthwiseConv2d"
    }

    fn num_inputs(&self) -> usize {
        2 // input, weight
    }

    fn num_outputs(&self) -> usize {
        1
    }

    fn infer_output_shapes(&self, input_shapes: &[&[usize]]) -> Result<Vec<Vec<usize>>, String> {
        if input_shapes.len() < 1 {
            return Err("DepthwiseConv2d expects at least 1 input".to_string());
        }

        let input_shape = input_shapes[0];

        if input_shape.len() != 4 {
            return Err(format!(
                "DepthwiseConv2d input must be 4D (N, C, H, W), got {}D",
                input_shape.len()
            ));
        }

        let (n, c_in, h_in, w_in) = (
            input_shape[0],
            input_shape[1],
            input_shape[2],
            input_shape[3],
        );

        let c_out = c_in * self.depth_multiplier;

        // Compute output spatial dimensions
        let (kh, kw) = self.kernel_size;
        let (sh, sw) = self.stride;
        let (ph, pw) = self.padding;
        let (dh, dw) = self.dilation;

        let kh_eff = dh * (kh - 1) + 1;
        let kw_eff = dw * (kw - 1) + 1;

        let h_out = (h_in + 2 * ph - kh_eff) / sh + 1;
        let w_out = (w_in + 2 * pw - kw_eff) / sw + 1;

        Ok(vec![vec![n, c_out, h_out, w_out]])
    }

    fn execute(&self, inputs: &[&ArrayD<f32>]) -> Result<Vec<ArrayD<f32>>, String> {
        // For Phase 1, implement a simplified version
        // In production, this would use optimized depthwise convolution kernels

        if inputs.len() < 2 {
            return Err("DepthwiseConv2d expects 2 inputs".to_string());
        }

        let input = inputs[0];
        let weight = inputs[1];

        let input_shape = input.shape();
        let weight_shape = weight.shape();

        let (n, c_in, h_in, w_in) = (
            input_shape[0],
            input_shape[1],
            input_shape[2],
            input_shape[3],
        );

        let (kh, kw) = self.kernel_size;
        let (sh, sw) = self.stride;
        let (ph, pw) = self.padding;
        let (dh, dw) = self.dilation;

        let c_out = c_in * self.depth_multiplier;

        let kh_eff = dh * (kh - 1) + 1;
        let kw_eff = dw * (kw - 1) + 1;

        let h_out = (h_in + 2 * ph - kh_eff) / sh + 1;
        let w_out = (w_in + 2 * pw - kw_eff) / sw + 1;

        let mut output = ArrayD::zeros(vec![n, c_out, h_out, w_out]);

        // Simplified depthwise convolution implementation
        for i in 0..n {
            for c in 0..c_in {
                for h_out_idx in 0..h_out {
                    for w_out_idx in 0..w_out {
                        let h_in_start = h_out_idx * sh - ph as isize;
                        let w_in_start = w_out_idx * sw - pw as isize;

                        for dm in 0..self.depth_multiplier {
                            let c_out_idx = c * self.depth_multiplier + dm;
                            let mut sum = 0.0;

                            for kh_idx in 0..kh {
                                for kw_idx in 0..kw {
                                    let h_in_idx = h_in_start as isize + (kh_idx * dh) as isize;
                                    let w_in_idx = w_in_start as isize + (kw_idx * dw) as isize;

                                    if h_in_idx >= 0 && h_in_idx < h_in as isize
                                        && w_in_idx >= 0 && w_in_idx < w_in as isize
                                    {
                                        let h_in_idx = h_in_idx as usize;
                                        let w_in_idx = w_in_idx as usize;

                                        // Weight shape: (c_in, depth_multiplier, kh, kw)
                                        let w_val = weight[[c, dm, kh_idx, kw_idx]];
                                        let i_val = input[[i, c, h_in_idx, w_in_idx]];
                                        sum += w_val * i_val;
                                    }
                                }
                            }

                            output[[i, c_out_idx, h_out_idx, w_out_idx]] = sum;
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
    use ndarray::arr4;

    #[test]
    fn test_conv2d_attrs_default() {
        let attrs = Conv2dAttrs::new((3, 3));
        assert_eq!(attrs.kernel_size, (3, 3));
        assert_eq!(attrs.stride, (1, 1));
        assert_eq!(attrs.padding, (0, 0));
        assert_eq!(attrs.dilation, (1, 1));
        assert_eq!(attrs.groups, 1);
        assert!(!attrs.has_bias);
    }

    #[test]
    fn test_conv2d_attrs_builder() {
        let attrs = Conv2dAttrs::new((3, 3))
            .stride((2, 2))
            .padding((1, 1))
            .dilation((2, 2))
            .groups(2)
            .has_bias(true);

        assert_eq!(attrs.kernel_size, (3, 3));
        assert_eq!(attrs.stride, (2, 2));
        assert_eq!(attrs.padding, (1, 1));
        assert_eq!(attrs.dilation, (2, 2));
        assert_eq!(attrs.groups, 2);
        assert!(attrs.has_bias);
    }

    #[test]
    fn test_compute_output_shape() {
        let attrs = Conv2dAttrs::new((3, 3))
            .padding((1, 1));

        let (h_out, w_out) = attrs.compute_output_shape(5, 5);
        assert_eq!(h_out, 5);
        assert_eq!(w_out, 5);

        let attrs2 = Conv2dAttrs::new((3, 3)).stride((2, 2));
        let (h_out2, w_out2) = attrs2.compute_output_shape(7, 7);
        assert_eq!(h_out2, 3);
        assert_eq!(w_out2, 3);
    }

    #[test]
    fn test_conv2d_simple() {
        let op = Conv2dOp::from_kernel_size((2, 2));

        // Input: 1x1x4x4 (batch=1, channels=1, height=4, width=4)
        let input = arr4(&[[[
            [1.0, 2.0, 3.0, 4.0],
            [5.0, 6.0, 7.0, 8.0],
            [9.0, 10.0, 11.0, 12.0],
            [13.0, 14.0, 15.0, 16.0],
        ]]]).into_dyn();

        // Weight: 1x1x2x2 (out_channels=1, in_channels=1, kH=2, kW=2)
        let weight = arr4(&[[[
            [1.0, 1.0],
            [1.0, 1.0],
        ]]]).into_dyn();

        let result = op.execute(&[&input, &weight]).unwrap();

        // Output should be 1x1x3x3
        assert_eq!(result[0].shape(), &[1, 1, 3, 3]);

        // Check some values manually
        // Position (0,0): 1+2+5+6 = 14
        assert!((result[0][[0, 0, 0, 0]] - 14.0).abs() < 1e-5);
    }

    #[test]
    fn test_conv2d_with_bias() {
        let attrs = Conv2dAttrs::new((2, 2)).has_bias(true);
        let op = Conv2dOp::new(attrs);

        let input = arr4(&[[[
            [1.0, 2.0],
            [3.0, 4.0],
        ]]]).into_dyn();

        let weight = arr4(&[[[
            [1.0, 0.0],
            [0.0, 1.0],
        ]]]).into_dyn();

        let bias = ndarray::ArrayD::from_elem(vec![1], 10.0);

        let result = op.execute(&[&input, &weight, &bias]).unwrap();

        // Without bias: 1*1 + 4*1 = 5
        // With bias: 5 + 10 = 15
        assert!((result[0][[0, 0, 0, 0]] - 15.0).abs() < 1e-5);
    }

    #[test]
    fn test_conv2d_padding() {
        let attrs = Conv2dAttrs::new((3, 3)).padding((1, 1));
        let op = Conv2dOp::new(attrs);

        let input = arr4(&[[[
            [1.0, 2.0, 3.0],
            [4.0, 5.0, 6.0],
            [7.0, 8.0, 9.0],
        ]]]).into_dyn();

        let weight = arr4(&[[[
            [0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0],
        ]]]).into_dyn();

        let result = op.execute(&[&input, &weight]).unwrap();

        // With padding, output should maintain same spatial dimensions
        assert_eq!(result[0].shape(), &[1, 1, 3, 3]);

        // Center value should be 5.0
        assert!((result[0][[0, 0, 1, 1]] - 5.0).abs() < 1e-5);
    }

    #[test]
    fn test_conv2d_stride() {
        let attrs = Conv2dAttrs::new((2, 2)).stride((2, 2));
        let op = Conv2dOp::new(attrs);

        let input = arr4(&[[[
            [1.0, 2.0, 3.0, 4.0],
            [5.0, 6.0, 7.0, 8.0],
            [9.0, 10.0, 11.0, 12.0],
            [13.0, 14.0, 15.0, 16.0],
        ]]]).into_dyn();

        let weight = arr4(&[[[
            [1.0, 1.0],
            [1.0, 1.0],
        ]]]).into_dyn();

        let result = op.execute(&[&input, &weight]).unwrap();

        // With stride 2, output should be 2x2
        assert_eq!(result[0].shape(), &[1, 1, 2, 2]);

        // Top-left: 1+2+5+6 = 14
        assert!((result[0][[0, 0, 0, 0]] - 14.0).abs() < 1e-5);
    }

    #[test]
    fn test_infer_output_shapes() {
        let attrs = Conv2dAttrs::new((3, 3)).padding((1, 1));
        let op = Conv2dOp::new(attrs);

        let input_shape = [1, 3, 32, 32];
        let weight_shape = [16, 3, 3, 3];

        let result = op.infer_output_shapes(&[&input_shape[..], &weight_shape[..]]).unwrap();

        assert_eq!(result, vec![vec![1, 16, 32, 32]]);
    }

    #[test]
    fn test_infer_output_shapes_stride() {
        let attrs = Conv2dAttrs::new((3, 3)).stride((2, 2));
        let op = Conv2dOp::new(attrs);

        let input_shape = [1, 3, 32, 32];
        let weight_shape = [16, 3, 3, 3];

        let result = op.infer_output_shapes(&[&input_shape[..], &weight_shape[..]]).unwrap();

        assert_eq!(result, vec![vec![1, 16, 15, 15]]);
    }

    #[test]
    fn test_depthwise_conv2d_new() {
        let op = DepthwiseConv2dOp::new((3, 3));

        assert_eq!(op.kernel_size, (3, 3));
        assert_eq!(op.stride, (1, 1));
        assert_eq!(op.padding, (0, 0));
        assert_eq!(op.dilation, (1, 1));
        assert_eq!(op.depth_multiplier, 1);
    }

    #[test]
    fn test_depthwise_conv2d_builder() {
        let op = DepthwiseConv2dOp::new((3, 3))
            .stride((2, 2))
            .padding((1, 1))
            .depth_multiplier(2);

        assert_eq!(op.stride, (2, 2));
        assert_eq!(op.padding, (1, 1));
        assert_eq!(op.depth_multiplier, 2);
    }

    #[test]
    fn test_depthwise_conv_infer_output_shapes() {
        let op = DepthwiseConv2dOp::new((3, 3)).padding((1, 1));

        let input_shape = [1, 32, 32, 32];
        let result = op.infer_output_shapes(&[&input_shape[..]]).unwrap();

        // Output channels = input_channels * depth_multiplier = 32 * 1 = 32
        assert_eq!(result, vec![vec![1, 32, 32, 32]]);
    }

    #[test]
    fn test_incorrect_num_inputs() {
        let op = Conv2dOp::from_kernel_size((3, 3));
        let input = arr4(&[[[
            [1.0, 2.0],
            [3.0, 4.0],
        ]]]).into_dyn();

        let result = op.execute(&[&input]);
        assert!(result.is_err());
    }

    #[test]
    fn test_invalid_input_shape() {
        let attrs = Conv2dAttrs::new((3, 3));
        let op = Conv2dOp::new(attrs);

        let input_shape = [2, 3]; // Not 4D
        let weight_shape = [16, 3, 3, 3];

        let result = op.infer_output_shapes(&[&input_shape[..], &weight_shape[..]]);
        assert!(result.is_err());
    }
}
