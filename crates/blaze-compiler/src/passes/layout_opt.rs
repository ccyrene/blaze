use blaze_core::{Graph, Result};
pub struct LayoutOptPass;
impl LayoutOptPass {
    pub fn new() -> Self { Self }
    pub fn run(&self, _graph: &mut Graph) -> Result<()> { Ok(()) }
}
