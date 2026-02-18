//! Convolution Operations (im2col + GEMM approach)

use super::ExecutableOp;
use ndarray::{s, ArrayD, ArrayViewD, Axis, IxDyn};

#[derive(Debug, Clone, Copy)]
pub struct Conv2dAttrs {
    pub kernel_size: (usize, usize),
    pub stride: (usize, usize),
    pub padding: (usize, usize),
    pub dilation: (usize, usize),
    pub groups: usize,
    pub has_bias: bool,
}

impl Conv2dAttrs {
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

    pub fn compute_output_shape(&self, h: usize, w: usize) -> (usize, usize) {
        let (kh, kw) = self.kernel_size;
        let (sh, sw) = self.stride;
        let (ph, pw) = self.padding;
        let (dh, dw) = self.dilation;
        let kh_eff = dh * (kh - 1) + 1;
        let kw_eff = dw * (kw - 1) + 1;
        (
            (h + 2 * ph - kh_eff) / sh + 1,
            (w + 2 * pw - kw_eff) / sw + 1,
        )
    }
}

#[derive(Debug, Clone)]
pub struct Conv2dOp {
    pub attrs: Conv2dAttrs,
}

impl Conv2dOp {
    pub fn new(attrs: Conv2dAttrs) -> Self {
        Self { attrs }
    }

    /// im2col: convert (C, H, W) input into (C*kH*kW, out_H*out_W) matrix
    fn im2col(
        input: &ArrayD<f32>, // shape (C, H, W)
        attrs: &Conv2dAttrs,
    ) -> ArrayD<f32> {
        let shape = input.shape();
        let (c, h, w) = (shape[0], shape[1], shape[2]);
        let (kh, kw) = attrs.kernel_size;
        let (sh, sw) = attrs.stride;
        let (ph, pw) = attrs.padding;
        let (dh, dw) = attrs.dilation;

        let kh_eff = dh * (kh - 1) + 1;
        let kw_eff = dw * (kw - 1) + 1;
        let out_h = (h + 2 * ph - kh_eff) / sh + 1;
        let out_w = (w + 2 * pw - kw_eff) / sw + 1;

        let rows = c * kh * kw;
        let cols = out_h * out_w;
        let mut col = ArrayD::zeros(IxDyn(&[rows, cols]));

        for ci in 0..c {
            for ky in 0..kh {
                for kx in 0..kw {
                    let row_idx = ci * kh * kw + ky * kw + kx;
                    for oy in 0..out_h {
                        for ox in 0..out_w {
                            let col_idx = oy * out_w + ox;
                            let iy = (oy * sh + ky * dh) as isize - ph as isize;
                            let ix = (ox * sw + kx * dw) as isize - pw as isize;
                            let val = if iy >= 0 && iy < h as isize && ix >= 0 && ix < w as isize {
                                input[[ci, iy as usize, ix as usize]]
                            } else {
                                0.0
                            };
                            col[[row_idx, col_idx]] = val;
                        }
                    }
                }
            }
        }
        col
    }
}

impl ExecutableOp for Conv2dOp {
    fn name(&self) -> &str {
        "Conv2d"
    }
    fn num_inputs(&self) -> usize {
        if self.attrs.has_bias {
            3
        } else {
            2
        }
    }
    fn num_outputs(&self) -> usize {
        1
    }

    fn infer_output_shapes(&self, input_shapes: &[&[usize]]) -> Result<Vec<Vec<usize>>, String> {
        if input_shapes.len() < 2 {
            return Err(format!(
                "Conv2d needs at least 2 inputs, got {}",
                input_shapes.len()
            ));
        }
        let inp = input_shapes[0]; // (N, C, H, W)
        let wgt = input_shapes[1]; // (C_out, C_in/groups, kH, kW)
        if inp.len() != 4 {
            return Err("Conv2d input must be 4D".to_string());
        }
        if wgt.len() != 4 {
            return Err("Conv2d weight must be 4D".to_string());
        }
        let (n, _, h, w) = (inp[0], inp[1], inp[2], inp[3]);
        let c_out = wgt[0];
        let (h_out, w_out) = self.attrs.compute_output_shape(h, w);
        Ok(vec![vec![n, c_out, h_out, w_out]])
    }

    fn execute(&self, inputs: &[&ArrayD<f32>]) -> Result<Vec<ArrayD<f32>>, String> {
        let input = inputs[0]; // (N, C_in, H, W)
        let weight = inputs[1]; // (C_out, C_in, kH, kW)

        let ishape = input.shape();
        let wshape = weight.shape();
        let (n, c_in, h_in, w_in) = (ishape[0], ishape[1], ishape[2], ishape[3]);
        let c_out = wshape[0];
        let (kh, kw) = self.attrs.kernel_size;
        let (h_out, w_out) = self.attrs.compute_output_shape(h_in, w_in);
        let out_size = h_out * w_out;

        // weight reshaped: (c_out, c_in * kh * kw)
        let col_rows = c_in * kh * kw;
        let weight_2d = weight
            .view()
            .into_shape((c_out, col_rows))
            .map_err(|e| format!("weight reshape: {}", e))?;

        let mut output = ArrayD::zeros(IxDyn(&[n, c_out, h_out, w_out]));

        for i in 0..n {
            // Extract sample (C, H, W)
            let sample = input.slice(s![i, .., .., ..]).to_owned().into_dyn();
            let col = Self::im2col(&sample, &self.attrs); // (c_in*kh*kw, out_h*out_w)

            // GEMM: weight_2d (c_out, col_rows) @ col (col_rows, out_size)
            let mut out_2d = ArrayD::zeros(IxDyn(&[c_out, out_size]));
            unsafe {
                matrixmultiply::sgemm(
                    c_out,
                    out_size,
                    col_rows,
                    1.0,
                    weight_2d.as_slice().unwrap().as_ptr(),
                    col_rows as isize,
                    c_out as isize,
                    col.as_slice().unwrap().as_ptr(),
                    col_rows as isize,
                    out_size as isize,
                    0.0,
                    out_2d.as_slice_mut().unwrap().as_mut_ptr(),
                    out_size as isize,
                    out_size as isize,
                );
            }

            // Add bias
            if self.attrs.has_bias && inputs.len() >= 3 {
                let bias = inputs[2];
                for co in 0..c_out {
                    let b = bias[co];
                    for k in 0..out_size {
                        out_2d[[co, k]] += b;
                    }
                }
            }

            // Write into output
            let out_3d = out_2d
                .into_shape((c_out, h_out, w_out))
                .map_err(|e| format!("output reshape: {}", e))?;
            for co in 0..c_out {
                for oh in 0..h_out {
                    for ow in 0..w_out {
                        output[[i, co, oh, ow]] = out_3d[[co, oh, ow]];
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
    fn test_conv2d_simple() {
        let op = Conv2dOp::new(Conv2dAttrs::new((2, 2)));
        let input = arr4(&[[[
            [1.0f32, 2., 3., 4.],
            [5., 6., 7., 8.],
            [9., 10., 11., 12.],
            [13., 14., 15., 16.],
        ]]])
        .into_dyn();
        let weight = arr4(&[[[[1.0f32, 1.], [1., 1.]]]]).into_dyn();
        let result = op.execute(&[&input, &weight]).unwrap();
        assert_eq!(result[0].shape(), &[1, 1, 3, 3]);
        // Top-left: 1+2+5+6 = 14
        assert!((result[0][[0, 0, 0, 0]] - 14.0).abs() < 1e-5);
    }
}
