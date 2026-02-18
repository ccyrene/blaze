//! Blaze Core - IR, Graph, Tensors, and Op definitions

pub mod dtype;
pub mod tensor;
pub mod ir;
pub mod ops;
pub mod tensor_impl;

pub use dtype::DType;
pub use tensor::{Tensor, TensorMeta, TensorShape};
pub use ir::{Graph, GraphBuilder, Node, NodeId, OpType};

pub type Result<T> = std::result::Result<T, Error>;

#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("Invalid shape: {0}")]
    InvalidShape(String),

    #[error("Invalid dtype: expected {expected:?}, got {actual:?}")]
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

pub const IR_VERSION: u32 = 1;
pub const MAGIC_BYTES: &[u8; 4] = b"BLZE";
