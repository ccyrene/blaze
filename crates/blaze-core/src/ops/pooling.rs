```path/to/blaze/crates/blaze-core/src/ops/pooling.rs//! Pooling Operations
//!
//! This module contains implementations of various pooling operations
//! commonly used in convolutional neural networks.

use ndarray::{ArrayD, ArrayViewD, Axis, s};
use std::cmp;

use super::ExecutableOp;

/// Attributes for 2D max pooling
#[derive(Debug, Clone)]
pub struct MaxPool2dAttrs {
    /// Size of the pooling window (height, width)
    pub kernel_size: (usize, usize),
    /// Stride of the pooling (height, width)
    pub stride: (usize, usize),
    /// Padding added to all four sides (height, width)
    pub padding: (usize, usize),
    /// Dilation of the pooling window (height, width)
    pub dilation: (usize, usize),
    /// Whether to use ceil instead of floor for output shape calculation
    pub ceil_mode: bool,
}

impl Default for MaxPool2dAttrs {
    fn default() -> Self {
        Self {
            kernel_size: (2, 2),
            stride: (2, 2),
            padding: (0, 0),
            dilation: (1, 1),
            ceil_mode: false,
        }
    }
}

/// 2D Max Pooling operation
#[derive(Debug, Clone)]
pub struct MaxPool2dOp {
    pub attrs: MaxPool2dAttrs,
}

impl MaxPool2dOp {
    pub fn new(kernel_size: (usize, usize)) -> Self {
        Self {
            attrs: MaxPool2dAttrs {
                kernel_size,
                stride: kernel_size,
                ..Default::default()
            },
        }
    }

    pub fn with_stride(mut self, stride: (usize, usize)) -> Self {
        self.attrs.stride = stride;
        self
    }

    pub fn with_padding(mut self, padding: (usize, usize)) -> Self {
        self.attrs.padding = padding;
        self
    }

    pub fn with_ceil_mode(mut self, ceil_mode: bool) -> Self {
        self.attrs.ceil_mode = ceil_mode;
        self
    }
}

impl ExecutableOp for MaxPool2dOp {
    fn name(&self) -> &str {
        "MaxPool2d"
    }

    fn num_inputs(&self) -> usize {
        1
    }

    fn num_outputs(&self) -> usize {
        1
    }

    fn infer_output_shapes(&self, input_shapes: &[&[usize]]) -> Result<Vec<Vec<usize>>, String> {
        if input_shapes.len() != 1 {
            return Err(format!("MaxPool2d expects 1 input, got {}", input_shapes.len()));
        }

        let shape = input_shapes[0];
        if shape.len() < 3 {
            return Err(format!(
                "MaxPool2d requires input with at least 3 dimensions (C, H, W), got {} dimensions",
                shape.len()
            ));
        }

        let (_batch, channels, height, width) = if shape.len() == 4 {
            (shape[0], shape[1], shape[2], shape[3])
        } else {
            // Assume (C, H, W) format for 3D input
            (1, shape[0], shape[1], shape[2])
        };

        let (kh, kw) = self.attrs.kernel_size;
        let (sh, sw) = self.attrs.stride;
        let (ph, pw) = self.attrs.padding;

        let output_height = if self.attrs.ceil_mode {
            ((height as f32 + 2.0 * ph as f32 - kh as f32) / sh as f32).ceil() as usize + 1
        } else {
            (height + 2 * ph - kh) / sh + 1
        };

        let output_width = if self.attrs.ceil_mode {
            ((width as f32 + 2.0 * pw as f32 - kw as f32) / sw as f32).ceil() as usize + 1
        } else {
            (width + 2 * pw - kw) / sw + 1
        };

        if shape.len() == 4 {
            Ok(vec![vec![shape[0], channels, output_height, output_width]])
        } else {
            Ok(vec![vec![channels, output_height, output_width]])
        }
    }

    fn execute(&self, inputs: &[&ArrayD<f32>]) -> Result<Vec<ArrayD<f32>>, String> {
        if inputs.len() != 1 {
            return Err(format!("MaxPool2d expects 1 input, got {}", inputs.len()));
        }

        let input = inputs[0];
        let shape = input.shape();

        if shape.len() < 3 {
            return Err(format!(
                "MaxPool2d requires input with at least 3 dimensions, got {}",
                shape.len()
            ));
        }

        let (batch, channels, height, width) = if shape.len() == 4 {
            (shape[0], shape[1], shape[2], shape[3])
        } else {
            (1, shape[0], shape[1], shape[2])
        };

        let (kh, kw) = self.attrs.kernel_size;
        let (sh, sw) = self.attrs.stride;
        let (ph, pw) = self.attrs.padding;

        let output_height = if self.attrs.ceil_mode {
            ((height as f32 + 2.0 * ph as f32 - kh as f32) / sh as f32).ceil() as usize + 1
        } else {
            (height + 2 * ph - kh) / sh + 1
        };

        let output_width = if self.attrs.ceil_mode {
            ((width as f32 + 2.0 * pw as f32 - kw as f32) / sw as f32).ceil() as usize + 1
        } else {
            (width + 2 * pw - kw) / sw + 1
        };

        // Create output array
        let output_shape = if shape.len() == 4 {
            vec![batch, channels, output_height, output_width]
        } else {
            vec![channels, output_height, output_width]
        };
        let mut output = ArrayD::zeros(output_shape.clone());

        // Perform max pooling
        let input_slice = input.view();
        let output_slice = output.view_mut();

        for b in 0..batch {
            for c in 0..channels {
                for oh in 0..output_height {
                    for ow in 0..output_width {
                        let ih_start = oh.saturating_sub(ph / sh);
                        let ih_end = cmp::min(ih_start + kh, height);
                        let iw_start = ow.saturating_sub(pw / sw);
                        let iw_end = cmp::min(iw_start + kw, width);

                        let mut max_val = f32::NEG_INFINITY;

                        for ih in ih_start..ih_end {
                            for iw in iw_start..iw_end {
                                let idx = if shape.len() == 4 {
                                    &[b, c, ih, iw][..]
                                } else {
                                    &[c, ih, iw][..]
                                };
                                max_val = max_val.max(input_slice[idx]);
                            }
                        }

                        let out_idx = if shape.len() == 4 {
                            &[b, c, oh, ow][..]
                        } else {
                            &[c, oh, ow][..]
                        };
                        output_slice[out_idx] = max_val;
                    }
                }
            }
        }

        Ok(vec![output])
    }
}

/// Attributes for 2D average pooling
#[derive(Debug, Clone)]
pub struct AvgPool2dAttrs {
    /// Size of the pooling window (height, width)
    pub kernel_size: (usize, usize),
    /// Stride of the pooling (height, width)
    pub stride: (usize, usize),
    /// Padding added to all four sides (height, width)
    pub padding: (usize, usize),
    /// Whether to use ceil instead of floor for output shape calculation
    pub ceil_mode: bool,
    /// Whether to include padding in the average calculation
    pub count_include_pad: bool,
}

impl Default for AvgPool2dAttrs {
    fn default() -> Self {
        Self {
            kernel_size: (2, 2),
            stride: (2, 2),
            padding: (0, 0),
            ceil_mode: false,
            count_include_pad: true,
        }
    }
}

/// 2D Average Pooling operation
#[derive(Debug, Clone)]
pub struct AvgPool2dOp {
    pub attrs: AvgPool2dAttrs,
}

impl AvgPool2dOp {
    pub fn new(kernel_size: (usize, usize)) -> Self {
        Self {
            attrs: AvgPool2dAttrs {
                kernel_size,
                stride: kernel_size,
                ..Default::default()
            },
        }
    }

    pub fn with_stride(mut self, stride: (usize, usize)) -> Self {
        self.attrs.stride = stride;
        self
    }

    pub fn with_padding(mut self, padding: (usize, usize)) -> Self {
        self.attrs.padding = padding;
        self
    }
}

impl ExecutableOp for AvgPool2dOp {
    fn name(&self) -> &str {
        "AvgPool2d"
    }

    fn num_inputs(&self) -> usize {
        1
    }

    fn num_outputs(&self) -> usize {
        1
    }

    fn infer_output_shapes(&self, input_shapes: &[&[usize]]) -> Result<Vec<Vec<usize>>, String> {
        if input_shapes.len() != 1 {
            return Err(format!("AvgPool2d expects 1 input, got {}", input_shapes.len()));
        }

        let shape = input_shapes[0];
        if shape.len() < 3 {
            return Err(format!(
                "AvgPool2d requires input with at least 3 dimensions (C, H, W), got {} dimensions",
                shape.len()
            ));
        }

        let (_batch, channels, height, width) = if shape.len() == 4 {
            (shape[0], shape[1], shape[2], shape[3])
        } else {
            (1, shape[0], shape[1], shape[2])
        };

        let (kh, kw) = self.attrs.kernel_size;
        let (sh, sw) = self.attrs.stride;
        let (ph, pw) = self.attrs.padding;

        let output_height = if self.attrs.ceil_mode {
            ((height as f32 + 2.0 * ph as f32 - kh as f32) / sh as f32).ceil() as usize + 1
        } else {
            (height + 2 * ph - kh) / sh + 1
        };

        let output_width = if self.attrs.ceil_mode {
            ((width as f32 + 2.0 * pw as f32 - kw as f32) / sw as f32).ceil() as usize + 1
        } else {
            (width + 2 * pw - kw) / sw + 1
        };

        if shape.len() == 4 {
            Ok(vec![vec![shape[0], channels, output_height, output_width]])
        } else {
            Ok(vec![vec![channels, output_height, output_width]])
        }
    }

    fn execute(&self, inputs: &[&ArrayD<f32>]) -> Result<Vec<ArrayD<f32>>, String> {
        if inputs.len() != 1 {
            return Err(format!("AvgPool2d expects 1 input, got {}", inputs.len()));
        }

        let input = inputs[0];
        let shape = input.shape();

        if shape.len() < 3 {
            return Err(format!(
                "AvgPool2d requires input with at least 3 dimensions, got {}",
                shape.len()
            ));
        }

        let (batch, channels, height, width) = if shape.len() == 4 {
            (shape[0], shape[1], shape[2], shape[3])
        } else {
            (1, shape[0], shape[1], shape[2])
        };

        let (kh, kw) = self.attrs.kernel_size;
        let (sh, sw) = self.attrs.stride;
        let (ph, pw) = self.attrs.padding;

        let output_height = if self.attrs.ceil_mode {
            ((height as f32 + 2.0 * ph as f32 - kh as f32) / sh as f32).ceil() as usize + 1
        } else {
            (height + 2 * ph - kh) / sh + 1
        };

        let output_width = if self.attrs.ceil_mode {
            ((width as f32 + 2.0 * pw as f32 - kw as f32) / sw as f32).ceil() as usize + 1
        } else {
            (width + 2 * pw - kw) / sw + 1
        };

        let output_shape = if shape.len() == 4 {
            vec![batch, channels, output_height, output_width]
        } else {
            vec![channels, output_height, output_width]
        };
        let mut output = ArrayD::zeros(output_shape.clone());

        let input_slice = input.view();
        let output_slice = output.view_mut();

        for b in 0..batch {
            for c in 0..channels {
                for oh in 0..output_height {
                    for ow in 0..output_width {
                        let ih_start = oh.saturating_sub(ph / sh);
                        let ih_end = cmp::min(ih_start + kh, height);
                        let iw_start = ow.saturating_sub(pw / sw);
                        let iw_end = cmp::min(iw_start + kw, width);

                        let mut sum = 0.0;
                        let mut count = 0;

                        for ih in ih_start..ih_end {
                            for iw in iw_start..iw_end {
                                let idx = if shape.len() == 4 {
                                    &[b, c, ih, iw][..]
                                } else {
                                    &[c, ih, iw][..]
                                };
                                sum += input_slice[idx];
                                if self.attrs.count_include_pad || (ih < height && iw < width) {
                                    count += 1;
                                }
                            }
                        }

                        let out_idx = if shape.len() == 4 {
                            &[b, c, oh, ow][..]
                        } else {
                            &[c, oh, ow][..]
                        };
                        output_slice[out_idx] = sum / count as f32;
                    }
                }
            }
        }

        Ok(vec![output])
    }
}

/// Adaptive Average Pooling to a specific output size
#[derive(Debug, Clone)]
pub struct AdaptiveAvgPool2dOp {
    pub output_size: (usize, usize),
}

impl AdaptiveAvgPool2dOp {
    pub fn new(output_size: (usize, usize)) -> Self {
        Self { output_size }
    }
}

impl ExecutableOp for AdaptiveAvgPool2dOp {
    fn name(&self) -> &str {
        "AdaptiveAvgPool2d"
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
                "AdaptiveAvgPool2d expects 1 input, got {}",
                input_shapes.len()
            ));
        }

        let shape = input_shapes[0];
        if shape.len() < 3 {
            return Err(format!(
                "AdaptiveAvgPool2d requires input with at least 3 dimensions, got {}",
                shape.len()
            ));
        }

        let (output_height, output_width) = self.output_size;

        if shape.len() == 4 {
            Ok(vec![vec![shape[0], shape[1], output_height, output_width]])
        } else {
            Ok(vec![vec![shape[0], output_height, output_width]])
        }
    }

    fn execute(&self, inputs: &[&ArrayD<f32>]) -> Result<Vec<ArrayD<f32>>, String> {
        if inputs.len() != 1 {
            return Err(format!(
                "AdaptiveAvgPool2d expects 1 input, got {}",
                inputs.len()
            ));
        }

        let input = inputs[0];
        let shape = input.shape();

        if shape.len() < 3 {
            return Err(format!(
                "AdaptiveAvgPool2d requires input with at least 3 dimensions, got {}",
                shape.len()
            ));
        }

        let (batch, channels, height, width) = if shape.len() == 4 {
            (shape[0], shape[1], shape[2], shape[3])
        } else {
            (1, shape[0], shape[1], shape[2])
        };

        let (output_height, output_width) = self.output_size;

        let output_shape = if shape.len() == 4 {
            vec![batch, channels, output_height, output_width]
        } else {
            vec![channels, output_height, output_width]
        };
        let mut output = ArrayD::zeros(output_shape.clone());

        let input_slice = input.view();
        let output_slice = output.view_mut();

        for b in 0..batch {
            for c in 0..channels {
                for oh in 0..output_height {
                    for ow in 0..output_width {
                        // Calculate the input region for this output position
                        let ih_start = oh * height / output_height;
                        let ih_end = ((oh + 1) * height + output_height - 1) / output_height;
                        let iw_start = ow * width / output_width;
                        let iw_end = ((ow + 1) * width + output_width - 1) / output_width;

                        let mut sum = 0.0;
                        let mut count = 0;

                        for ih in ih_start..ih_end {
                            for iw in iw_start..iw_end {
                                let idx = if shape.len() == 4 {
                                    &[b, c, ih, iw][..]
                                } else {
                                    &[c, ih, iw][..]
                                };
                                sum += input_slice[idx];
                                count += 1;
                            }
                        }

                        let out_idx = if shape.len() == 4 {
                            &[b, c, oh, ow][..]
                        } else {
                            &[c, oh, ow][..]
                        };
                        output_slice[out_idx] = sum / count as f32;
                    }
                }
            }
        }

        Ok(vec![output])
    }
}

/// Global Average Pooling operation (reduces to 1x1)
#[derive(Debug, Clone, Default)]
pub struct GlobalAvgPool2dOp;

impl ExecutableOp for GlobalAvgPool2dOp {
    fn name(&self) -> &str {
        "GlobalAvgPool2d"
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
                "GlobalAvgPool2d expects 1 input, got {}",
                input_shapes.len()
            ));
        }

        let shape = input_shapes[0];
        if shape.len() < 3 {
            return Err(format!(
                "GlobalAvgPool2d requires input with at least 3 dimensions, got {}",
                shape.len()
            ));
        }

        if shape.len() == 4 {
            Ok(vec![vec![shape[0], shape[1], 1, 1]])
        } else {
            Ok(vec![vec![shape[0], 1, 1]])
        }
    }

    fn execute(&self, inputs: &[&ArrayD<f32>]) -> Result<Vec<ArrayD<f32>>, String> {
        if inputs.len() != 1 {
            return Err(format!(
                "GlobalAvgPool2d expects 1 input, got {}",
                inputs.len()
            ));
        }

        let input = inputs[0];
        let shape = input.shape();

        if shape.len() < 3 {
            return Err(format!(
                "GlobalAvgPool2d requires input with at least 3 dimensions, got {}",
                shape.len()
            ));
        }

        let (batch, channels, height, width) = if shape.len() == 4 {
            (shape[0], shape[1], shape[2], shape[3])
        } else {
            (1, shape[0], shape[1], shape[2])
        };

        let output_shape = if shape.len() == 4 {
            vec![batch, channels, 1, 1]
        } else {
            vec![channels, 1, 1]
        };
        let mut output = ArrayD::zeros(output_shape.clone());

        let input_slice = input.view();
        let output_slice = output.view_mut();
        let spatial_size = height * width;

        for b in 0..batch {
            for c in 0..channels {
                let mut sum = 0.0;
                for ih in 0..height {
                    for iw in 0..width {
                        let idx = if shape.len() == 4 {
                            &[b, c, ih, iw][..]
                        } else {
                            &[c, ih, iw][..]
                        };
                        sum += input_slice[idx];
                    }
                }

                let out_idx = if shape.len() == 4 {
                    &[b, c, 0, 0][..]
                } else {
                    &[c, 0, 0][..]
                };
                output_slice[out_idx] = sum / spatial_size as f32;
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
    fn test_max_pool2d_4d() {
        let op = MaxPool2dOp::new((2, 2));
        let input = arr4(&[
            [
                [[1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0]],
                [[9.0, 10.0, 11.0, 12.0], [13.0, 14.0, 15.0, 16.0]],
            ],
            [
                [[17.0, 18.0, 19.0, 20.0], [21.0, 22.0, 23.0, 24.0]],
                [[25.0, 26.0, 27.0, 28.0], [29.0, 30.0, 31.0, 32.0]],
            ],
        ])
        .into_dyn();

        let result = op.execute(&[&input]).unwrap();
        assert_eq!(result[0].shape(), &[2, 2, 1, 2]);
        assert_eq!(result[0][[0, 0, 0, 0]], 6.0);
        assert_eq!(result[0][[0, 1, 0, 1]], 16.0);
    }

    #[test]
    fn test_max_pool2d_infer_shape() {
        let op = MaxPool2dOp::new((2, 2));
        let shapes = vec![&[1, 3, 4, 4][..]];
        let result = op.infer_output_shapes(&shapes).unwrap();
        assert_eq!(result, vec![vec![1, 3, 2, 2]]);
    }

    #[test]
    fn test_max_pool2d_with_padding() {
        let op = MaxPool2dOp::new((2, 2)).with_padding((1, 1));
        let input = arr4(&[
            [[[1.0, 2.0], [3.0, 4.0]], [[5.0, 6.0], [7.0, 8.0]]],
            [[[9.0, 10.0], [11.0, 12.0]], [[13.0, 14.0], [15.0, 16.0]]],
        ])
        .into_dyn();

        let result = op.execute(&[&input]).unwrap();
        assert_eq!(result[0].shape(), &[1, 2, 2, 2]);
    }

    #[test]
    fn test_avg_pool2d() {
        let op = AvgPool2dOp::new((2, 2));
        let input = arr4(&[
            [
                [[1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0]],
                [[9.0, 10.0, 11.0, 12.0], [13.0, 14.0, 15.0, 16.0]],
            ],
            [
                [[17.0, 18.0, 19.0, 20.0], [21.0, 22.0, 23.0, 24.0]],
                [[25.0, 26.0, 27.0, 28.0], [29.0, 30.0, 31.0, 32.0]],
            ],
        ])
        .into_dyn();

        let result = op.execute(&[&input]).unwrap();
        assert_eq!(result[0].shape(), &[2, 2, 1, 2]);
        // Average of [1,2,5,6] = 3.5
        assert!((result[0][[0, 0, 0, 0]] - 3.5).abs() < 1e-6);
    }

    #[test]
    fn test_adaptive_avg_pool2d() {
        let op = AdaptiveAvgPool2dOp::new((1, 1));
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
        assert_eq!(result[0].shape(), &[2, 2, 1, 1]);
        // Average of first channel: (1+2+3+4)/4 = 2.5
        assert!((result[0][[0, 0, 0, 0]] - 2.5).abs() < 1e-6);
    }

    #[test]
    fn test_adaptive_avg_pool2d_custom_size() {
        let op = AdaptiveAvgPool2dOp::new((2, 3));
        let input = arr4(&[
            [
                [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]],
                [[7.0, 8.0, 9.0], [10.0, 11.0, 12.0]],
            ],
            [
                [[13.0, 14.0, 15.0], [16.0, 17.0, 18.0]],
                [[19.0, 20.0, 21.0], [22.0, 23.0, 24.0]],
            ],
        ])
        .into_dyn();

        let result = op.execute(&[&input]).unwrap();
        assert_eq!(result[0].shape(), &[2, 2, 2, 3]);
    }

    #[test]
    fn test_global_avg_pool2d() {
        let op = GlobalAvgPool2dOp;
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
        assert_eq!(result[0].shape(), &[2, 2, 1, 1]);
        // Average of first channel: (1+2+3+4+5+6+7+8)/8 = 4.5
        assert!((result[0][[0, 0, 0, 0]] - 4.5).abs() < 1e-6);
    }

    #[test]
    fn test_incorrect_num_inputs() {
        let op = MaxPool2dOp::new((2, 2));
        let result = op.execute(&[]);
        assert!(result.is_err());
        assert!(result.unwrap_err().contains("expects 1 input"));
    }

    #[test]
    fn test_invalid_input_shape() {
        let op = MaxPool2dOp::new((2, 2));
        let input = ndarray::ArrayD::zeros(vec![10]);
        let result = op.execute(&[&input]);
        assert!(result.is_err());
    }

    #[test]
    fn test_pooling_with_stride() {
        let op = MaxPool2dOp::new((2, 2)).with_stride((1, 1));
        let input = arr4(&[
            [
                [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0]],
                [[10.0, 11.0, 12.0], [13.0, 14.0, 15.0], [16.0, 17.0, 18.0]],
            ],
        ])
        .into_dyn();

        let result = op.execute(&[&input]).unwrap();
        // With stride 1, output size should be 2x2
        assert_eq!(result[0].shape(), &[1, 2, 2, 2]);
    }
}
