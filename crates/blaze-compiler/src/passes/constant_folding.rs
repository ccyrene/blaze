use blaze_core::{Graph, Result};
pub struct ConstantFoldingPass;
impl ConstantFoldingPass {
    pub fn new() -> Self { Self }
    pub fn run(&mut self, _graph: &mut Graph) -> Result<usize> { Ok(0) }
}
