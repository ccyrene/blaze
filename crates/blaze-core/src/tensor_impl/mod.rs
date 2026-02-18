//! Tensor Implementation
//!
//! This module contains the concrete implementations of tensor storage and
//! operations. The primary implementation is for CPU tensors using ndarray.

pub mod cpu_tensor;

// Re-export the main CPU tensor type
pub use cpu_tensor::CpuTensor;
