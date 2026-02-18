//! Blaze Compiler - Graph Optimization and Transformation
//!
//! This crate provides compilation passes and optimizations for Blaze computation graphs.
//! It transforms raw graphs into optimized forms ready for execution, including:
//! - Type and shape inference
//! - Constant folding
//! - Dead code elimination
//! - Operation fusion
//! - Memory layout optimization

pub mod passes;
pub mod pipeline;

use std::collections::HashMap;

use blaze_core::{Graph, Node, NodeId, OpType, Result};

/// Compilation options for the compiler
#[derive(Debug, Clone, Default)]
pub struct CompilerOptions {
    /// Enable constant folding
    pub enable_constant_folding: bool,

    /// Enable dead code elimination
    pub enable_dead_code_elim: bool,

    /// Enable operation fusion
    pub enable_op_fusion: bool,

    /// Enable layout optimization
    pub enable_layout_optimization: bool,

    /// Target device for optimization
    pub target_device: TargetDevice,

    /// Optimization level
    pub opt_level: OptLevel,
}

impl CompilerOptions {
    /// Creates default compiler options
    pub fn new() -> Self {
        Self::default()
    }

    /// Enables all optimizations
    pub fn aggressive() -> Self {
        Self {
            enable_constant_folding: true,
            enable_dead_code_elim: true,
            enable_op_fusion: true,
            enable_layout_optimization: true,
            target_device: TargetDevice::CPU,
            opt_level: OptLevel::O3,
        }
    }

    /// Disables all optimizations
    pub fn none() -> Self {
        Self {
            enable_constant_folding: false,
            enable_dead_code_elim: false,
            enable_op_fusion: false,
            enable_layout_optimization: false,
            target_device: TargetDevice::CPU,
            opt_level: OptLevel::O0,
        }
    }

    /// Sets constant folding
    pub fn constant_folding(mut self, enabled: bool) -> Self {
        self.enable_constant_folding = enabled;
        self
    }

    /// Sets dead code elimination
    pub fn dead_code_elim(mut self, enabled: bool) -> Self {
        self.enable_dead_code_elim = enabled;
        self
    }

    /// Sets operation fusion
    pub fn op_fusion(mut self, enabled: bool) -> Self {
        self.enable_op_fusion = enabled;
        self
    }

    /// Sets layout optimization
    pub fn layout_optimization(mut self, enabled: bool) -> Self {
        self.enable_layout_optimization = enabled;
        self
    }

    /// Sets target device
    pub fn target_device(mut self, device: TargetDevice) -> Self {
        self.target_device = device;
        self
    }

    /// Sets optimization level
    pub fn opt_level(mut self, level: OptLevel) -> Self {
        self.opt_level = level;
        self
    }
}

/// Target device for compilation
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TargetDevice {
    /// CPU execution
    CPU,
    /// CUDA GPU execution (future)
    CUDA,
    /// Other accelerators
    Other(&'static str),
}

impl TargetDevice {
    /// Returns whether this is a CPU device
    pub fn is_cpu(&self) -> bool {
        matches!(self, TargetDevice::CPU)
    }

    /// Returns whether this is a GPU device
    pub fn is_gpu(&self) -> bool {
        matches!(self, TargetDevice::CUDA)
    }
}

/// Optimization levels
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum OptLevel {
    /// No optimization
    O0,
    /// Basic optimizations
    O1,
    /// Standard optimizations
    O2,
    /// Aggressive optimizations
    O3,
}

impl OptLevel {
    /// Returns true if optimizations are enabled
    pub fn is_enabled(&self) -> bool {
        !matches!(self, OptLevel::O0)
    }
}

/// Compilation statistics
#[derive(Debug, Clone, Default)]
pub struct CompileStats {
    /// Number of original nodes
    pub original_nodes: usize,

    /// Number of optimized nodes
    pub optimized_nodes: usize,

    /// Number of fused operations
    pub fused_ops: usize,

    /// Number of constant folded nodes
    pub constant_folded: usize,

    /// Number of dead code removed
    pub dead_code_removed: usize,

    /// Compilation time in milliseconds
    pub compile_time_ms: u64,

    /// Size reduction percentage
    pub size_reduction_pct: f64,
}

impl CompileStats {
    /// Creates new empty statistics
    pub fn new() -> Self {
        Self::default()
    }

    /// Updates size reduction percentage
    pub fn update_size_reduction(&mut self) {
        if self.original_nodes > 0 {
            self.size_reduction_pct = ((self.original_nodes - self.optimized_nodes) as f64
                / self.original_nodes as f64)
                * 100.0;
        }
    }

    /// Returns a human-readable summary
    pub fn summary(&self) -> String {
        format!(
            "Compilation Statistics:\n\
             - Original nodes: {}\n\
             - Optimized nodes: {}\n\
             - Fused operations: {}\n\
             - Constant folded: {}\n\
             - Dead code removed: {}\n\
             - Size reduction: {:.1}%\n\
             - Compile time: {}ms",
            self.original_nodes,
            self.optimized_nodes,
            self.fused_ops,
            self.constant_folded,
            self.dead_code_removed,
            self.size_reduction_pct,
            self.compile_time_ms
        )
    }
}

/// Main compiler struct
pub struct Compiler {
    options: CompilerOptions,
    stats: CompileStats,
}

impl Compiler {
    /// Creates a new compiler with default options
    pub fn new() -> Self {
        Self {
            options: CompilerOptions::default(),
            stats: CompileStats::new(),
        }
    }

    /// Creates a new compiler with custom options
    pub fn with_options(options: CompilerOptions) -> Self {
        Self {
            options,
            stats: CompileStats::new(),
        }
    }

    /// Compiles a graph
    ///
    /// This applies all enabled optimization passes to the graph and returns
    /// an optimized version ready for execution.
    pub fn compile(&mut self, mut graph: Graph) -> Result<Graph> {
        let start = std::time::Instant::now();

        self.stats.original_nodes = graph.num_nodes();

        // Phase 1: Type and Shape Inference
        if self.options.opt_level.is_enabled() {
            self.run_type_inference(&mut graph)?;
        }

        // Phase 2: Constant Folding
        if self.options.enable_constant_folding {
            self.run_constant_folding(&mut graph)?;
        }

        // Phase 3: Dead Code Elimination
        if self.options.enable_dead_code_elim {
            self.run_dead_code_elimination(&mut graph)?;
        }

        // Phase 4: Operation Fusion
        if self.options.enable_op_fusion {
            self.run_op_fusion(&mut graph)?;
        }

        // Phase 5: Layout Optimization
        if self.options.enable_layout_optimization {
            self.run_layout_optimization(&mut graph)?;
        }

        // Validate the optimized graph
        graph.validate()?;

        // Final statistics
        self.stats.optimized_nodes = graph.num_nodes();
        self.stats.compile_time_ms = start.elapsed().as_millis() as u64;
        self.stats.update_size_reduction();

        Ok(graph)
    }

    /// Runs type and shape inference pass
    fn run_type_inference(&mut self, graph: &mut Graph) -> Result<()> {
        passes::type_inference::TypeInferencePass::new().run(graph)?;
        Ok(())
    }

    /// Runs constant folding pass
    fn run_constant_folding(&mut self, graph: &mut Graph) -> Result<()> {
        let mut pass = passes::constant_folding::ConstantFoldingPass::new();
        let folded = pass.run(graph)?;
        self.stats.constant_folded += folded;
        Ok(())
    }

    /// Runs dead code elimination pass
    fn run_dead_code_elimination(&mut self, graph: &mut Graph) -> Result<()> {
        let mut pass = passes::dead_code_elim::DeadCodeElimPass::new();
        let removed = pass.run(graph)?;
        self.stats.dead_code_removed += removed;
        Ok(())
    }

    /// Runs operation fusion pass
    fn run_op_fusion(&mut self, graph: &mut Graph) -> Result<()> {
        let mut pass = passes::op_fusion::OpFusionPass::new();
        let fused = pass.run(graph)?;
        self.stats.fused_ops += fused;
        Ok(())
    }

    /// Runs layout optimization pass
    fn run_layout_optimization(&mut self, graph: &mut Graph) -> Result<()> {
        passes::layout_opt::LayoutOptPass::new().run(graph)?;
        Ok(())
    }

    /// Returns compilation statistics
    pub fn stats(&self) -> &CompileStats {
        &self.stats
    }

    /// Returns compiler options
    pub fn options(&self) -> &CompilerOptions {
        &self.options
    }

    /// Resets compilation statistics
    pub fn reset_stats(&mut self) {
        self.stats = CompileStats::new();
    }
}

impl Default for Compiler {
    fn default() -> Self {
        Self::new()
    }
}

/// Convenience function for quick compilation
///
/// Compiles a graph with default settings
pub fn compile_graph(graph: Graph) -> Result<Graph> {
    let mut compiler = Compiler::new();
    compiler.compile(graph)
}

/// Convenience function for compilation with options
///
/// Compiles a graph with custom options
pub fn compile_with_options(graph: Graph, options: CompilerOptions) -> Result<Graph> {
    let mut compiler = Compiler::with_options(options);
    compiler.compile(graph)
}

#[cfg(test)]
mod tests {
    use super::*;
    use blaze_core::{GraphBuilder, TensorMeta};

    #[test]
    fn test_compiler_new() {
        let compiler = Compiler::new();
        assert!(compiler.options().opt_level.is_enabled());
    }

    #[test]
    fn test_compiler_options_default() {
        let options = CompilerOptions::new();
        assert!(options.enable_constant_folding);
        assert!(options.enable_dead_code_elim);
        assert!(options.enable_op_fusion);
        assert!(options.target_device.is_cpu());
    }

    #[test]
    fn test_compiler_options_none() {
        let options = CompilerOptions::none();
        assert!(!options.enable_constant_folding);
        assert!(!options.enable_dead_code_elim);
        assert!(!options.enable_op_fusion);
        assert_eq!(options.opt_level, OptLevel::O0);
    }

    #[test]
    fn test_compiler_options_aggressive() {
        let options = CompilerOptions::aggressive();
        assert!(options.enable_constant_folding);
        assert!(options.enable_dead_code_elim);
        assert!(options.enable_op_fusion);
        assert!(options.enable_layout_optimization);
        assert_eq!(options.opt_level, OptLevel::O3);
    }

    #[test]
    fn test_compile_simple_graph() {
        let mut builder = GraphBuilder::new("test");

        // Create a simple graph: input -> add -> output
        let input_id = builder
            .add_node(blaze_core::Node::new(0, OpType::Input, vec![]))
            .unwrap();

        let add_id = builder
            .add_node(blaze_core::Node::new(1, OpType::Add, vec![input_id]))
            .unwrap();

        builder.set_output(add_id).unwrap();

        let graph = builder.build().unwrap();
        let compiled = compile_graph(graph);

        assert!(compiled.is_ok());
        let optimized_graph = compiled.unwrap();
        assert_eq!(optimized_graph.num_nodes(), 3);
    }

    #[test]
    fn test_opt_levels() {
        assert!(!OptLevel::O0.is_enabled());
        assert!(OptLevel::O1.is_enabled());
        assert!(OptLevel::O2.is_enabled());
        assert!(OptLevel::O3.is_enabled());

        assert!(OptLevel::O1 < OptLevel::O2);
        assert!(OptLevel::O2 < OptLevel::O3);
    }

    #[test]
    fn test_target_device() {
        assert!(TargetDevice::CPU.is_cpu());
        assert!(!TargetDevice::CPU.is_gpu());
        assert!(TargetDevice::CUDA.is_gpu());
        assert!(!TargetDevice::CUDA.is_cpu());
    }

    #[test]
    fn test_compile_stats_summary() {
        let mut stats = CompileStats::new();
        stats.original_nodes = 100;
        stats.optimized_nodes = 70;
        stats.fused_ops = 15;
        stats.constant_folded = 10;
        stats.dead_code_removed = 5;
        stats.update_size_reduction();

        let summary = stats.summary();
        assert!(summary.contains("Original nodes: 100"));
        assert!(summary.contains("Optimized nodes: 70"));
        assert!(summary.contains("Fused operations: 15"));
        assert!(summary.contains("Size reduction: 30.0%"));
    }

    #[test]
    fn test_compiler_reset_stats() {
        let mut compiler = Compiler::new();
        compiler.reset_stats();
        let stats = compiler.stats();
        assert_eq!(stats.original_nodes, 0);
        assert_eq!(stats.optimized_nodes, 0);
    }
}
