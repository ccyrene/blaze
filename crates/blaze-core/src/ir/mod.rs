//! Intermediate Representation

pub mod graph;
pub mod node;

pub use graph::{Graph, GraphBuilder};
pub use node::{Node, NodeId, OpType, PadMode, TensorInfo};

// Re-export DType from ir module for convenience
pub use crate::DType;
