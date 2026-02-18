```path/to/blaze/crates/blaze-core/src/ir/mod.rs//! Intermediate Representation Module
//!
//! This module contains the core IR (Intermediate Representation) components
//! for the Blaze AI compiler, including the computation graph, nodes, and
//! operation types.

pub mod graph;
pub mod node;

// Re-export commonly used types
pub use graph::{Graph, GraphBuilder};
pub use node::{Node, NodeId, OpType, TensorInfo};

// Re-export DType for convenience
pub use node::DType as IrDType;

/// Version of the IR format
pub const IR_VERSION: u32 = 1;

/// Magic bytes for IR identification
pub const IR_MAGIC: &[u8; 4] = b"BLZE";
