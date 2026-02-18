use blaze_core::{Graph, Result};
pub struct TypeInferencePass;
impl TypeInferencePass {
    pub fn new() -> Self { Self }
    pub fn run(&self, _graph: &mut Graph) -> Result<()> { Ok(()) }
}
