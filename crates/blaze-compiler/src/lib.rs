//! Blaze Compiler - Graph optimization passes

pub mod passes;
pub mod pipeline;

use blaze_core::{Graph, Result};

pub struct Compiler;

impl Compiler {
    pub fn new() -> Self { Self }

    pub fn compile(&mut self, graph: Graph) -> Result<Graph> {
        // All passes are stubs for now — implement in TODO order
        Ok(graph)
    }
}

pub fn compile_graph(graph: Graph) -> Result<Graph> {
    Compiler::new().compile(graph)
}
