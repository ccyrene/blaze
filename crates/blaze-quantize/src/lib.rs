```path/to/blaze/crates/blaze-quantize/src/lib.rs//! Blaze Quantization
//!
//! This crate provides quantization support for the Blaze AI compiler,
//! enabling efficient inference with reduced precision (INT8, FP16, etc.).
//! It supports both weight-only and full quantization (weights + activations).

use std::collections::HashMap;
use ndarray::{ArrayD, ArrayViewD};
use serde::{Deserialize, Serialize};

use blaze_core::{DType, Tensor, TensorMeta};

/// Quantization scheme
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum QuantScheme {
    /// 8-bit signed integer quantization
    Int8,
    /// 8-bit unsigned integer quantization
    UInt8,
    /// 16-bit signed integer quantization
    Int16,
    /// 16-bit floating point
    FP16,
    /// Brain floating point 16-bit
    BF16,
}

impl QuantScheme {
    /// Returns the bit width of this quantization scheme
    pub fn bit_width(&self) -> usize {
        match self {
            QuantScheme::Int8 | QuantScheme::UInt8 => 8,
            QuantScheme::Int16 => 16,
            QuantScheme::FP16 | QuantScheme::BF16 => 16,
        }
    }

    /// Returns the data type for this quantization scheme
    pub fn dtype(&self) -> DType {
        match self {
            QuantScheme::Int8 => DType::I8,
            QuantScheme::UInt8 => DType::U8,
            QuantScheme::Int16 => DType::I16,
            QuantScheme::FP16 => DType::F16,
            QuantScheme::BF16 => DType::BF16,
        }
    }

    /// Returns the range of representable values for this quantization scheme
    pub fn range(&self) -> (f32, f32) {
        match self {
            QuantScheme::Int8 => (-128.0, 127.0),
            QuantScheme::UInt8 => (0.0, 255.0),
            QuantScheme::Int16 => (-32768.0, 32767.0),
            QuantScheme::FP16 => (-65504.0, 65504.0), // Approximate
            QuantScheme::BF16 => (-3.3895e38, 3.3895e38),
        }
    }
}

/// Calibration data for activation quantization
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CalibrationData {
    /// Minimum values observed per tensor
    pub min: HashMap<String, f32>,
    /// Maximum values observed per tensor
    pub max: HashMap<String, f32>,
    /// Number of samples collected
    pub num_samples: usize,
}

impl CalibrationData {
    /// Creates new calibration data
    pub fn new() -> Self {
        Self {
            min: HashMap::new(),
            max: HashMap::new(),
            num_samples: 0,
        }
    }

    /// Adds a sample for a specific tensor
    pub fn add_sample(&mut self, name: impl Into<String>, value: f32) {
        let name = name.into();
        let min_entry = self.min.entry(name.clone()).or_insert(f32::INFINITY);
        let max_entry = self.max.entry(name).or_insert(f32::NEG_INFINITY);

        if value < *min_entry {
            *min_entry = value;
        }
        if value > *max_entry {
            *max_entry = value;
        }
        self.num_samples += 1;
    }

    /// Merges another calibration data into this one
    pub fn merge(&mut self, other: CalibrationData) {
        for (name, min_val) in other.min {
            let entry = self.min.entry(name).or_insert(f32::INFINITY);
            if min_val < *entry {
                *entry = min_val;
            }
        }

        for (name, max_val) in other.max {
            let entry = self.max.entry(name).or_insert(f32::NEG_INFINITY);
            if max_val > *entry {
                *entry = max_val;
            }
        }

        self.num_samples += other.num_samples;
    }

    /// Gets the range for a specific tensor
    pub fn get_range(&self, name: &str) -> Option<(f32, f32)> {
        let min = self.min.get(name)?;
        let max = self.max.get(name)?;
        Some((*min, *max))
    }
}

impl Default for CalibrationData {
    fn default() -> Self {
        Self::new()
    }
}

/// Quantization parameters for a tensor
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct QuantParams {
    /// Scale factor for asymmetric quantization
    pub scale: f32,
    /// Zero point for asymmetric quantization
    pub zero_point: i32,
    /// Minimum quantized value
    pub qmin: i32,
    /// Maximum quantized value
    pub qmax: i32,
}

impl QuantParams {
    /// Creates quantization parameters for symmetric quantization
    pub fn symmetric(min: f32, max: f32, scheme: QuantScheme) -> Self {
        let (qmin, qmax) = scheme.range();
        let qmin = qmin as i32;
        let qmax = qmax as i32;

        // Calculate scale as max(abs(min), abs(max)) / qmax
        let abs_max = min.abs().max(max.abs());
        let scale = if abs_max == 0.0 {
            1.0
        } else {
            abs_max / qmax as f32
        };

        // Symmetric: zero_point is 0
        let zero_point = 0;

        Self {
            scale,
            zero_point,
            qmin,
            qmax,
        }
    }

    /// Creates quantization parameters for asymmetric quantization
    pub fn asymmetric(min: f32, max: f32, scheme: QuantScheme) -> Self {
        let (fmin, fmax) = scheme.range();
        let qmin = fmin as i32;
        let qmax = fmax as i32;

        // Calculate scale and zero point
        let scale = (max - min) / (qmax - qmin) as f32;
        let zero_point = qmin - (min / scale).round() as i32;

        Self {
            scale,
            zero_point,
            qmin,
            qmax,
        }
    }

    /// Quantizes a float value
    pub fn quantize(&self, value: f32) -> i32 {
        let q = (value / self.scale + self.zero_point as f32).round() as i32;
        q.clamp(self.qmin, self.qmax)
    }

    /// Dequantizes an integer value
    pub fn dequantize(&self, q: i32) -> f32 {
        (q as f32 - self.zero_point as f32) * self.scale
    }
}

/// Weight-only quantization result
#[derive(Debug, Clone)]
pub struct WeightQuantization {
    /// Quantization scheme used
    pub scheme: QuantScheme,
    /// Quantization parameters for each weight tensor
    pub params: HashMap<String, QuantParams>,
    /// Quantized weights
    pub weights: HashMap<String, ArrayD<i8>>,
}

/// Full quantization result (weights + activations)
#[derive(Debug, Clone)]
pub struct FullQuantization {
    /// Weight quantization
    pub weights: WeightQuantization,
    /// Activation quantization parameters
    pub activations: HashMap<String, QuantParams>,
    /// Calibration data used
    pub calibration: CalibrationData,
}

/// Quantization configuration
#[derive(Debug, Clone)]
pub struct QuantConfig {
    /// Quantization scheme
    pub scheme: QuantScheme,
    /// Whether to use symmetric or asymmetric quantization
    pub symmetric: bool,
    /// Whether to calibrate activations (true) or just weights (false)
    pub calibrate_activations: bool,
    /// Number of calibration samples to collect
    pub num_calibration_samples: usize,
    /// Per-channel quantization for weights
    pub per_channel: bool,
}

impl Default for QuantConfig {
    fn default() -> Self {
        Self {
            scheme: QuantScheme::Int8,
            symmetric: true,
            calibrate_activations: false,
            num_calibration_samples: 100,
            per_channel: false,
        }
    }
}

impl QuantConfig {
    /// Creates a new quantization config
    pub fn new(scheme: QuantScheme) -> Self {
        Self {
            scheme,
            ..Default::default()
        }
    }

    /// Sets symmetric quantization
    pub fn symmetric(mut self, symmetric: bool) -> Self {
        self.symmetric = symmetric;
        self
    }

    /// Enables activation calibration
    pub fn with_activation_calibration(mut self) -> Self {
        self.calibrate_activations = true;
        self
    }

    /// Sets number of calibration samples
    pub fn calibration_samples(mut self, num: usize) -> Self {
        self.num_calibration_samples = num;
        self
    }

    /// Enables per-channel quantization
    pub fn per_channel(mut self) -> Self {
        self.per_channel = true;
        self
    }
}

/// Quantizer for post-training quantization
pub struct Quantizer {
    config: QuantConfig,
    calibration_data: CalibrationData,
}

impl Quantizer {
    /// Creates a new quantizer with the given configuration
    pub fn new(config: QuantConfig) -> Self {
        Self {
            config,
            calibration_data: CalibrationData::new(),
        }
    }

    /// Collects calibration data from a tensor
    pub fn collect_calibration(&mut self, name: impl Into<String>, tensor: &Tensor) {
        let name = name.into();
        let values = tensor.to_f32().unwrap();

        // Collect statistics
        let min = values.iter().cloned().fold(f32::INFINITY, f32::min);
        let max = values.iter().cloned().fold(f32::NEG_INFINITY, f32::max);

        self.calibration_data.min.insert(name.clone(), min);
        self.calibration_data.max.insert(name, max);
    }

    /// Computes quantization parameters for a tensor
    pub fn compute_params(&self, name: &str) -> Option<QuantParams> {
        let (min, max) = self.calibration_data.get_range(name)?;

        if self.config.symmetric {
            Some(QuantParams::symmetric(min, max, self.config.scheme))
        } else {
            Some(QuantParams::asymmetric(min, max, self.config.scheme))
        }
    }

    /// Quantizes a weight tensor
    pub fn quantize_weights(&self, name: &str, tensor: &Tensor) -> Result<ArrayD<i8>, String> {
        let params = self.compute_params(name)
            .ok_or_else(|| format!("No calibration data for tensor: {}", name))?;

        let values = tensor.to_f32().map_err(|e| e.to_string())?;
        let shape = values.shape().to_vec();

        // Quantize each value
        let quantized: Vec<i8> = values.iter()
            .map(|&v| params.quantize(v) as i8)
            .collect();

        ArrayD::from_shape_vec(shape, quantized)
            .map_err(|e| format!("Failed to reshape quantized tensor: {}", e))
    }

    /// Dequantizes a tensor
    pub fn dequantize(&self, quantized: &ArrayD<i8>, params: &QuantParams) -> Tensor {
        let dequantized: Vec<f32> = quantized.iter()
            .map(|&q| params.dequantize(q as i32))
            .collect();

        let shape = quantized.shape().to_vec();
        Tensor::from_raw_bytes(shape, DType::F32, unsafe {
            std::slice::from_raw_parts(
                dequantized.as_ptr() as *const u8,
                dequantized.len() * std::mem::size_of::<f32>()
            )
        }).unwrap()
    }

    /// Performs weight-only quantization
    pub fn quantize_weights_only(
        &self,
        weights: &HashMap<String, Tensor>
    ) -> Result<WeightQuantization, String> {
        let mut quantized_weights = HashMap::new();
        let mut params_map = HashMap::new();

        for (name, weight) in weights {
            // Collect calibration data
            self.collect_calibration(name, weight);

            // Compute quantization parameters
            let params = self.compute_params(name)
                .ok_or_else(|| format!("Failed to compute params for: {}", name))?;

            // Quantize
            let quantized = self.quantize_weights(name, weight)?;
            quantized_weights.insert(name.clone(), quantized);
            params_map.insert(name, params);
        }

        Ok(WeightQuantization {
            scheme: self.config.scheme,
            params: params_map,
            weights: quantized_weights,
        })
    }

    /// Performs full quantization (weights + activations)
    pub fn full_quantization(
        &self,
        weights: &HashMap<String, Tensor>,
        activation_samples: &HashMap<String, Vec<Tensor>>
    ) -> Result<FullQuantization, String> {
        // First quantize weights
        let weight_quant = self.quantize_weights_only(weights)?;

        // Collect activation calibration data
        for (name, samples) in activation_samples {
            for sample in samples {
                self.collect_calibration(name.clone(), sample);
            }
        }

        // Compute activation parameters
        let mut activation_params = HashMap::new();
        for name in activation_samples.keys() {
            if let Some(params) = self.compute_params(name) {
                activation_params.insert(name.clone(), params);
            }
        }

        Ok(FullQuantization {
            weights: weight_quant,
            activations: activation_params,
            calibration: self.calibration_data.clone(),
        })
    }

    /// Returns the calibration data
    pub fn calibration_data(&self) -> &CalibrationData {
        &self.calibration_data
    }

    /// Returns the quantization configuration
    pub fn config(&self) -> &QuantConfig {
        &self.config
    }
}

/// Convenience function to quantize a tensor to INT8
pub fn quantize_int8(tensor: &Tensor) -> Result<ArrayD<i8>, String> {
    let values = tensor.to_f32().map_err(|e| e.to_string())?;
    let shape = values.shape().to_vec();

    // Compute min and max
    let min = values.iter().cloned().fold(f32::INFINITY, f32::min);
    let max = values.iter().cloned().fold(f32::NEG_INFINITY, f32::max);

    // Symmetric quantization
    let params = QuantParams::symmetric(min, max, QuantScheme::Int8);

    // Quantize
    let quantized: Vec<i8> = values.iter()
        .map(|&v| params.quantize(v) as i8)
        .collect();

    ArrayD::from_shape_vec(shape, quantized)
        .map_err(|e| format!("Failed to reshape quantized tensor: {}", e))
}

/// Convenience function to dequantize an INT8 tensor
pub fn dequantize_int8(quantized: &ArrayD<i8>, scale: f32, zero_point: i32) -> Tensor {
    let dequantized: Vec<f32> = quantized.iter()
        .map(|&q| (q as i32 - zero_point) as f32 * scale)
        .collect();

    let shape = quantized.shape().to_vec();
    Tensor::from_raw_bytes(shape, DType::F32, unsafe {
        std::slice::from_raw_parts(
            dequantized.as_ptr() as *const u8,
            dequantized.len() * std::mem::size_of::<f32>()
        )
    }).unwrap()
}

/// Simulates the accuracy loss from quantization
pub fn estimate_quantization_error(
    original: &Tensor,
    quantized: &ArrayD<i8>,
    params: &QuantParams
) -> f32 {
    let orig_values = original.to_f32().unwrap();
    let dequantized: Vec<f32> = quantized.iter()
        .map(|&q| params.dequantize(q as i32))
        .collect();

    // Compute MSE
    let mse: f32 = orig_values.iter()
        .zip(dequantized.iter())
        .map(|(&o, &d)| (o - d).powi(2))
        .sum();

    mse / orig_values.len() as f32
}

#[cfg(test)]
mod tests {
    use super::*;
    use blaze_core::Tensor;

    #[test]
    fn test_quant_scheme_bit_width() {
        assert_eq!(QuantScheme::Int8.bit_width(), 8);
        assert_eq!(QuantScheme::Int16.bit_width(), 16);
        assert_eq!(QuantScheme::FP16.bit_width(), 16);
    }

    #[test]
    fn test_quant_scheme_dtype() {
        assert_eq!(QuantScheme::Int8.dtype(), DType::I8);
        assert_eq!(QuantScheme::UInt8.dtype(), DType::U8);
        assert_eq!(QuantScheme::FP16.dtype(), DType::F16);
    }

    #[test]
    fn test_quant_scheme_range() {
        let range = QuantScheme::Int8.range();
        assert_eq!(range, (-128.0, 127.0));

        let range = QuantScheme::UInt8.range();
        assert_eq!(range, (0.0, 255.0));
    }

    #[test]
    fn test_calibration_data() {
        let mut calib = CalibrationData::new();
        calib.add_sample("tensor1", 1.0);
        calib.add_sample("tensor1", 5.0);
        calib.add_sample("tensor1", -2.0);

        let range = calib.get_range("tensor1").unwrap();
        assert_eq!(range, (-2.0, 5.0));
    }

    #[test]
    fn test_calibration_merge() {
        let mut calib1 = CalibrationData::new();
        calib1.add_sample("t1", 1.0);
        calib1.add_sample("t1", 3.0);

        let mut calib2 = CalibrationData::new();
        calib2.add_sample("t1", 0.0);
        calib2.add_sample("t1", 5.0);

        calib1.merge(calib2);

        let range = calib1.get_range("t1").unwrap();
        assert_eq!(range, (0.0, 5.0));
    }

    #[test]
    fn test_quant_params_symmetric() {
        let params = QuantParams::symmetric(-10.0, 10.0, QuantScheme::Int8);

        // Scale should be 10.0 / 127 = ~0.0787
        assert!((params.scale - 0.0787).abs() < 1e-4);
        assert_eq!(params.zero_point, 0);
    }

    #[test]
    fn test_quant_params_asymmetric() {
        let params = QuantParams::asymmetric(0.0, 10.0, QuantScheme::Int8);

        // Scale = 10 / 255 = ~0.0392
        assert!((params.scale - 0.0392).abs() < 1e-4);
        // Zero point = -128 - (0 / scale) = -128
        assert_eq!(params.zero_point, -128);
    }

    #[test]
    fn test_quantize_dequantize() {
        let params = QuantParams::symmetric(-10.0, 10.0, QuantScheme::Int8);
        let original = 5.0;

        let quantized = params.quantize(original);
        let dequantized = params.dequantize(quantized);

        // Should be close to original
        assert!((dequantized - original).abs() < 0.1);
    }

    #[test]
    fn test_quantizer_creation() {
        let config = QuantConfig::new(QuantScheme::Int8);
        let quantizer = Quantizer::new(config);

        assert_eq!(quantizer.config().scheme, QuantScheme::Int8);
    }

    #[test]
    fn test_quantizer_config_builder() {
        let config = QuantConfig::new(QuantScheme::Int8)
            .symmetric(false)
            .with_activation_calibration()
            .calibration_samples(200)
            .per_channel();

        assert!(!config.symmetric);
        assert!(config.calibrate_activations);
        assert_eq!(config.num_calibration_samples, 200);
        assert!(config.per_channel);
    }

    #[test]
    fn test_quantize_int8_convenience() {
        let tensor = Tensor::zeros(vec![2, 2], DType::F32).unwrap();
        let quantized = quantize_int8(&tensor).unwrap();

        assert_eq!(quantized.shape(), &[2, 2]);
        // All zeros should quantize to zero
        assert!(quantized.iter().all(|&x| x == 0));
    }

    #[test]
    fn test_dequantize_int8_convenience() {
        let quantized = ArrayD::from_elem(vec![2, 2], 0i8);
        let dequantized = dequantize_int8(&quantized, 0.1, 0);

        assert_eq!(dequantized.shape(), &[2, 2]);
        // All zeros should dequantize to zero
        assert_eq!(dequantized.to_f32().unwrap(), vec![0.0, 0.0, 0.0, 0.0]);
    }

    #[test]
    fn test_estimate_quantization_error() {
        let tensor = Tensor::from_raw_bytes(
            vec![2, 2],
            DType::F32,
            unsafe {
                std::slice::from_raw_parts(
                    &[1.0f32, 2.0, 3.0, 4.0] as *const u8 as *const u8,
                    16
                )
            }
        ).unwrap();

        let params = QuantParams::symmetric(1.0, 4.0, QuantScheme::Int8);
        let quantized = quantize_int8(&tensor).unwrap();

        let error = estimate_quantization_error(&tensor, &quantized, &params);

        // Error should be relatively small
        assert!(error < 0.5);
    }

    #[test]
    fn test_quantize_clipping() {
        let params = QuantParams::symmetric(-10.0, 10.0, QuantScheme::Int8);

        // Values outside range should be clipped
        let clipped = params.quantize(1000.0);
        assert_eq!(clipped, 127); // INT8 max
    }
}
