use blaze_core::{Graph, Result};
pub struct Pipeline;
impl Pipeline {
    pub fn new() -> Self { Self }
    pub fn run(&self, graph: Graph) -> Result<Graph> { Ok(graph) }
}
