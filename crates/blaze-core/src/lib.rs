```path/to/home/rungrod/blaze/crates/blaze-core/src/lib.rs//! Blaze Core - Intermediate Representation and Graph Foundation
//!
//! This crate provides the core data structures and types for the Blaze AI compiler,
//! including the IR (Intermediate Representation), computation graph, tensor types,
//! and operation definitions.

pub mod dtype;
pub mod tensor;

pub mod ir;
pub mod ops;
pub mod tensor_impl;

// Re-export commonly used types
pub use dtype::DType;
pub use tensor::{Tensor, TensorMeta, TensorShape};

pub use ir::{Graph, GraphBuilder, Node, NodeId, OpType};
pub use ops::*;

/// Result type alias for Blaze operations
pub type Result<T> = std::result::Result<T, Error>;

/// Error types for Blaze core operations
#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("Invalid tensor shape: {0}")]
    InvalidShape(String),

    #[error("Invalid data type: expected {expected:?}, got {actual:?}")]
    InvalidDType { expected: DType, actual: DType },

    #[error("Operation not supported: {op}")]
    UnsupportedOp { op: String },

    #[error("Shape mismatch: {0}")]
    ShapeMismatch(String),

    #[error("Node not found: {0}")]
    NodeNotFound(NodeId),

    #[error("Graph cycle detected")]
    CycleDetected,

    #[error("Serialization error: {0}")]
    Serialization(String),

    #[error("Deserialization error: {0}")]
    Deserialization(String),

    #[error("IO error: {0}")]
    Io(#[from] std::io::Error),

    #[error("Invalid attribute: {0}")]
    InvalidAttribute(String),
}

/// Version constant for the Blaze IR format
pub const IR_VERSION: u32 = 1;

/// Magic bytes for .blaze file format
pub const MAGIC_BYTES: &[u8; 4] = b"BLZE";
