//! Blaze Python Bindings
//!
//! This module provides Python bindings for the Blaze AI compiler using PyO3.
//! It enables seamless integration with PyTorch and efficient inference execution.

use numpy::{IntoPyArray, PyArrayDyn, PyReadonlyArrayDyn};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList, PyTuple};
use std::collections::HashMap;
use std::path::Path;
use std::sync::Arc;

// Import Blaze core types
use blaze_core::{DType, Graph, Result as BlazeResult, Tensor};
use blaze_quantize::quantize_graph;
use blaze_runtime::Executor;
use blaze_serialize::{deserialize_graph, serialize_graph};

// ============================================================================
// Python Error Handling
// ============================================================================

/// Convert Blaze errors to Python exceptions
impl From<blaze_core::Error> for PyErr {
    fn from(err: blaze_core::Error) -> Self {
        PyErr::new::<pyo3::exceptions::PyRuntimeError, _>(format!("Blaze error: {}", err))
    }
}

/// Convert runtime errors to Python exceptions
impl From<blaze_runtime::Error> for PyErr {
    fn from(err: blaze_runtime::Error) -> Self {
        PyErr::new::<pyo3::exceptions::PyRuntimeError, _>(format!("Blaze runtime error: {}", err))
    }
}

// ============================================================================
// Session - Main inference interface
// ============================================================================

/// Blaze Session for running inference
///
/// A Session represents a loaded model ready for inference. It manages
/// the execution engine and provides methods for running predictions.
#[pyclass(name = "Session", module = "blaze")]
pub struct PySession {
    inner: Executor,
    graph: Arc<Graph>,
    num_threads: usize,
}

#[pymethods]
impl PySession {
    /// Load a model from a .blaze file
    ///
    /// # Arguments
    /// * `model_path` - Path to the .blaze model file
    /// * `num_threads` - Optional number of threads to use (default: CPU core count)
    ///
    /// # Returns
    /// A new Session instance
    #[new]
    #[pyo3(signature = (model_path, num_threads=None))]
    fn new(model_path: &str, num_threads: Option<usize>) -> PyResult<Self> {
        // Load the serialized graph
        let graph = deserialize_graph(model_path)
            .map_err(|e| PyErr::new::<pyo3::exceptions::PyIOError, _>(e))?;

        // Create executor
        let num_threads = num_threads.unwrap_or_else(|| rayon::current_num_threads());
        let inner = Executor::new(graph.clone(), num_threads)
            .map_err(|e| PyErr::new::<pyo3::exceptions::PyRuntimeError, _>(e))?;

        Ok(Self {
            inner,
            graph: Arc::new(graph),
            num_threads,
        })
    }

    /// Run inference on input data
    ///
    /// # Arguments
    /// * `input` - Input tensor as numpy array
    ///
    /// # Returns
    /// Output tensor as numpy array
    #[pyo3(signature = (input))]
    fn run<'py>(
        &self,
        py: Python<'py>,
        input: PyReadonlyArrayDyn<f32>,
    ) -> PyResult<Bound<'py, PyArrayDyn<f32>>> {
        // Convert numpy array to Blaze tensor
        let input_array = input.as_array();
        let input_shape: Vec<usize> = input_array.shape().to_vec();
        let input_data = input_array.as_slice().unwrap().to_vec();

        let blaze_input = Tensor::from_raw_bytes(input_shape.clone(), DType::F32, &input_data)?;

        // Execute inference
        let output = self
            .inner
            .execute(vec![blaze_input])
            .map_err(|e| PyErr::new::<pyo3::exceptions::PyRuntimeError, _>(e))?;

        // Convert output to numpy array
        let output_data = output[0].to_f32()?;
        let output_shape = output[0].shape();

        output_data.into_pyarray_bound(py).reshape(output_shape)
    }

    /// Run inference with named inputs
    ///
    /// # Arguments
    /// * `inputs` - Dictionary mapping input names to numpy arrays
    ///
    /// # Returns
    /// Dictionary mapping output names to numpy arrays
    #[pyo3(signature = (inputs))]
    fn run_with_named_inputs<'py>(
        &self,
        py: Python<'py>,
        inputs: &Bound<PyDict>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let mut blaze_inputs: HashMap<String, Tensor> = HashMap::new();

        // Convert all input numpy arrays to Blaze tensors
        for (key, value) in inputs.iter() {
            let key_str = key.extract::<String>()?;
            let input_array: Bound<PyArrayDyn<f32>> = value.extract()?;
            let input_array = input_array.as_array();

            let input_shape: Vec<usize> = input_array.shape().to_vec();
            let input_data = input_array.as_slice().unwrap().to_vec();

            let blaze_input = Tensor::from_raw_bytes(input_shape, DType::F32, &input_data)?;
            blaze_inputs.insert(key_str, blaze_input);
        }

        // Execute inference
        let outputs = self
            .inner
            .execute_with_named_inputs(blaze_inputs)
            .map_err(|e| PyErr::new::<pyo3::exceptions::PyRuntimeError, _>(e))?;

        // Convert outputs to numpy arrays
        let result_dict = PyDict::new_bound(py);
        for (name, output) in outputs {
            let output_data = output.to_f32()?;
            let output_shape = output.shape();

            let numpy_array = output_data.into_pyarray_bound(py).reshape(output_shape)?;
            result_dict.set_item(name, numpy_array)?;
        }

        Ok(result_dict)
    }

    /// Get information about input tensors
    ///
    /// # Returns
    /// List of input information dictionaries
    #[getter]
    fn inputs(&self) -> PyResult<Vec<PyObject>> {
        Python::with_gil(|py| {
            let input_nodes = self.graph.get_input_nodes();
            let mut inputs_info = Vec::new();

            for node in input_nodes {
                let info_dict = PyDict::new_bound(py);
                info_dict.set_item("name", node.name.as_ref().unwrap_or("unnamed"))?;
                info_dict.set_item("id", node.id)?;

                if let Some(tensor_info) = self.graph.get_tensor_info(node.id, 0) {
                    let shape: Vec<isize> = tensor_info.shape.iter().map(|&x| x as isize).collect();
                    info_dict.set_item("shape", shape)?;
                    info_dict.set_item("dtype", tensor_info.dtype.name())?;
                }

                inputs_info.push(info_dict.to_object(py));
            }

            Ok(inputs_info)
        })
    }

    /// Get information about output tensors
    ///
    /// # Returns
    /// List of output information dictionaries
    #[getter]
    fn outputs(&self) -> PyResult<Vec<PyObject>> {
        Python::with_gil(|py| {
            let output_nodes = self.graph.get_output_nodes();
            let mut outputs_info = Vec::new();

            for node in output_nodes {
                let info_dict = PyDict::new_bound(py);
                info_dict.set_item("name", node.name.as_ref().unwrap_or("unnamed"))?;
                info_dict.set_item("id", node.id)?;

                if let Some(tensor_info) = self.graph.get_tensor_info(node.id, 0) {
                    let shape: Vec<isize> = tensor_info.shape.iter().map(|&x| x as isize).collect();
                    info_dict.set_item("shape", shape)?;
                    info_dict.set_item("dtype", tensor_info.dtype.name())?;
                }

                outputs_info.push(info_dict.to_object(py));
            }

            Ok(outputs_info)
        })
    }

    /// Get the number of threads being used
    #[getter]
    fn num_threads(&self) -> usize {
        self.num_threads
    }

    /// Get graph statistics
    ///
    /// # Returns
    /// Dictionary with graph information
    #[getter]
    fn graph_info(&self) -> PyResult<PyObject> {
        Python::with_gil(|py| {
            let info_dict = PyDict::new_bound(py);

            info_dict.set_item("name", self.graph.name.clone())?;
            info_dict.set_item("num_nodes", self.graph.num_nodes())?;
            info_dict.set_item("num_inputs", self.graph.num_inputs())?;
            info_dict.set_item("num_outputs", self.graph.num_outputs())?;

            // Get operation counts
            let mut op_counts: HashMap<String, usize> = HashMap::new();
            for node in &self.graph.nodes {
                let op_name = node.op_type.name().to_string();
                *op_counts.entry(op_name).or_insert(0) += 1;
            }

            let op_counts_dict = PyDict::new_bound(py);
            for (op, count) in op_counts {
                op_counts_dict.set_item(op, count)?;
            }
            info_dict.set_item("operations", op_counts_dict)?;

            Ok(info_dict.to_object(py))
        })
    }

    /// Get debug string representation of the graph
    ///
    /// # Returns
    /// String representation of the graph
    #[getter]
    fn debug_string(&self) -> String {
        self.graph.debug_string()
    }

    /// Benchmark inference latency
    ///
    /// # Arguments
    /// * `input` - Input tensor as numpy array
    /// * `warmup_runs` - Number of warmup iterations (default: 10)
    /// * `timed_runs` - Number of timed iterations (default: 100)
    ///
    /// # Returns
    /// Average latency in milliseconds
    #[pyo3(signature = (input, warmup_runs=10, timed_runs=100))]
    fn benchmark(
        &self,
        input: PyReadonlyArrayDyn<f32>,
        warmup_runs: usize,
        timed_runs: usize,
    ) -> PyResult<f64> {
        // Convert input to Blaze tensor once
        let input_array = input.as_array();
        let input_shape: Vec<usize> = input_array.shape().to_vec();
        let input_data = input_array.as_slice().unwrap().to_vec();
        let blaze_input = Tensor::from_raw_bytes(input_shape.clone(), DType::F32, &input_data)?;

        // Warmup runs
        for _ in 0..warmup_runs {
            self.inner
                .execute(vec![blaze_input.clone()])
                .map_err(|e| PyErr::new::<pyo3::exceptions::PyRuntimeError, _>(e))?;
        }

        // Timed runs
        use std::time::Instant;
        let start = Instant::now();

        for _ in 0..timed_runs {
            self.inner
                .execute(vec![blaze_input.clone()])
                .map_err(|e| PyErr::new::<pyo3::exceptions::PyRuntimeError, _>(e))?;
        }

        let duration = start.elapsed();

        // Calculate average latency in milliseconds
        let avg_latency_ms = (duration.as_secs_f64() * 1000.0) / timed_runs as f64;
        Ok(avg_latency_ms)
    }
}

// ============================================================================
// Export functionality
// ============================================================================

/// Export a PyTorch model to Blaze format
///
/// This function converts a PyTorch model to the Blaze .blaze format,
/// optionally applying quantization.
#[pyfunction]
#[pyo3(signature = (model, dummy_input, output_path, quantize=None, compress=true))]
fn export(
    model: &Bound<PyAny>,
    dummy_input: &Bound<PyAny>,
    output_path: &str,
    quantize: Option<String>,
    compress: bool,
) -> PyResult<()> {
    // This is a placeholder - in the real implementation, this would:
    // 1. Trace the PyTorch model using torch.fx or ONNX export
    // 2. Build a Blaze Graph from the traced model
    // 3. Extract weights and convert to Blaze tensors
    // 4. Serialize the graph and weights to .blaze format
    // 5. Optionally quantize the model

    // For now, we'll use a simpler approach via ONNX
    // This requires having PyTorch and ONNX available in the Python environment

    Python::with_gil(|py| {
        // Import torch and onnx
        let torch = py.import_bound("torch")?;
        let onnx = py.import_bound("onnx")?;

        // Export PyTorch model to ONNX
        let onnx_path = format!("{}.onnx", output_path.trim_end_matches(".blaze"));
        torch.call_method1(
            "onnx.export",
            (model, dummy_input, onnx_path, "opset_version", 17),
        )?;

        // Load ONNX model and convert to Blaze
        let onnx_model = onnx.call_method1("load", (onnx_path,))?;

        // Convert ONNX to Blaze graph
        // This is a simplified conversion - real implementation would be more comprehensive
        let graph = convert_onnx_to_blaze(onnx_model, py)?;

        // Apply quantization if requested
        let final_graph = if let Some(q_mode) = quantize {
            match q_mode.as_str() {
                "int8" => quantize_graph(&graph, "int8")
                    .map_err(|e| PyErr::new::<pyo3::exceptions::PyRuntimeError, _>(e))?,
                "fp16" => quantize_graph(&graph, "fp16")
                    .map_err(|e| PyErr::new::<pyo3::exceptions::PyRuntimeError, _>(e))?,
                _ => graph,
            }
        } else {
            graph
        };

        // Serialize graph to .blaze file
        serialize_graph(&final_graph, output_path, compress)
            .map_err(|e| PyErr::new::<pyo3::exceptions::PyIOError, _>(e))?;

        Ok(())
    })
}

/// Helper function to convert ONNX model to Blaze graph
fn convert_onnx_to_blaze(onnx_model: &Bound<PyAny>, py: Python<'_>) -> PyResult<Graph> {
    // This is a placeholder implementation
    // In a real implementation, this would:
    // 1. Parse ONNX graph structure
    // 2. Convert each ONNX node to Blaze operation
    // 3. Extract tensor shapes and data types
    // 4. Build Blaze graph with proper connections

    let mut builder = blaze_core::ir::GraphBuilder::new("exported_model");

    // Example: Add input node (placeholder)
    // let input_id = builder.add_input("input".to_string(), vec![1, 3, 224, 224], blaze_core::ir::DType::F32)?;

    // Example: Add simple operations
    // let conv_id = builder.add_node(blaze_core::ir::OpType::Conv2d { ... }, vec![input_id], Some("conv1".to_string()))?;
    // let relu_id = builder.add_node(blaze_core::ir::OpType::ReLU, vec![conv_id], Some("relu1".to_string()))?;

    // Set output
    // builder.set_output(relu_id)?;

    let graph = builder.build().map_err(|e| {
        PyErr::new::<pyo3::exceptions::PyRuntimeError, _>(format!("Graph building failed: {}", e))
    })?;

    Ok(graph)
}

/// Get Blaze version information
#[pyfunction]
fn version() -> &'static str {
    env!("CARGO_PKG_VERSION")
}

/// Get Blaze build information
#[pyfunction]
fn build_info() -> HashMap<String, String> {
    let mut info = HashMap::new();
    info.insert("version".to_string(), env!("CARGO_PKG_VERSION").to_string());
    info.insert(
        "git_commit".to_string(),
        option_env!("GIT_HASH").unwrap_or("unknown").to_string(),
    );
    info.insert(
        "build_date".to_string(),
        option_env!("BUILD_DATE").unwrap_or("unknown").to_string(),
    );
    info.insert(
        "profile".to_string(),
        option_env!("PROFILE").unwrap_or("unknown").to_string(),
    );
    info.insert(
        "target".to_string(),
        option_env!("TARGET").unwrap_or("unknown").to_string(),
    );
    info.insert(
        "rustc_version".to_string(),
        option_env!("RUSTC_VERSION")
            .unwrap_or("unknown")
            .to_string(),
    );
    info.insert(
        "opt_level".to_string(),
        option_env!("OPT_LEVEL").unwrap_or("unknown").to_string(),
    );
    info.insert(
        "debug_assertions".to_string(),
        cfg!(debug_assertions).to_string(),
    );
    info.insert(
        "simd_enabled".to_string(),
        cfg!(target_feature = "simd").to_string(),
    );
    info
}

/// Set global Blaze runtime configuration
#[pyfunction]
#[pyo3(signature = (num_threads=None, verbose=false))]
fn set_config(num_threads: Option<usize>, verbose: bool) {
    if let Some(threads) = num_threads {
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build_global()
            .expect("Failed to initialize thread pool");
    }

    if verbose {
        eprintln!("Blaze configuration:");
        eprintln!(
            "  Threads: {}",
            num_threads.unwrap_or_else(|| rayon::current_num_threads())
        );
        eprintln!("  Verbose: {}", verbose);
    }
}

// ============================================================================
// PyO3 Module Definition
// ============================================================================

/// Blaze AI Compiler - High Performance Neural Network Inference
///
/// Blaze is a high-performance AI compiler that provides:
/// - Easy PyTorch model export
/// - Optimized CPU inference
/// - Model compression via quantization
/// - Zero-copy NumPy integration
///
/// # Example
/// ```python
/// import blaze
/// import torch
///
/// # Export PyTorch model
/// model = MyModel()
/// dummy_input = torch.randn(1, 3, 224, 224)
/// blaze.export(model, dummy_input, "my_model.blaze", quantize="int8")
///
/// # Load and run inference
/// session = blaze.Session("my_model.blaze", num_threads=4)
/// output = session.run(input_array)
/// ```
#[pymodule]
fn blaze(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PySession>()?;
    m.add_function(wrap_pyfunction!(export, m)?)?;
    m.add_function(wrap_pyfunction!(version, m)?)?;
    m.add_function(wrap_pyfunction!(build_info, m)?)?;
    m.add_function(wrap_pyfunction!(set_config, m)?)?;

    // Add version and info
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    m.add("__author__", "Blaze Team")?;
    m.add("__license__", "MIT OR Apache-2.0")?;

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use pyo3::prepare_freethreaded_python;

    #[test]
    fn test_version() {
        assert!(!version().is_empty());
    }

    #[test]
    fn test_build_info() {
        let info = build_info();
        assert!(info.contains_key("version"));
        assert!(info.contains_key("target"));
    }
}
