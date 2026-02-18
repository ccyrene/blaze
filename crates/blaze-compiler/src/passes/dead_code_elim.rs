use blaze_core::{Graph, Result};
pub struct DeadCodeElimPass;
impl DeadCodeElimPass {
    pub fn new() -> Self { Self }
    pub fn run(&mut self, _graph: &mut Graph) -> Result<usize> { Ok(0) }
}
