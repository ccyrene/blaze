```path/to/home/rungrod/blaze/crates/blaze-runtime/src/lib.rs//! Blaze Runtime - Graph Execution Engine
//!
//! This crate provides the runtime execution engine for Blaze computation graphs.
//! It handles graph scheduling, memory management, and actual execution of operations
//! on CPU with multi-threading support.

pub mod executor;
pub mod memory;
pub mod kernels;
pub mod threading;

// Re-export commonly used types
pub use executor::{Executor, ExecutorConfig, ExecutionContext};
pub use memory::{Allocator, Buffer, MemoryPool};
pub use kernels::KernelRegistry;

use blaze_core::{Graph, Node, NodeId, Result, Tensor};
use std::collections::HashMap;
use std::sync::Arc;
use rayon::ThreadPool;

/// Runtime error types
#[derive(Debug, thiserror::Error)]
pub enum RuntimeError {
    #[error("Execution error: {0}")]
    Execution(String),

    #[error("Memory allocation failed: {0}")]
    Allocation(String),

    #[error("Kernel not found: {0}")]
    KernelNotFound(String),

    #[error("Shape mismatch during execution: {0}")]
    ShapeMismatch(String),

    #[error("Graph execution failed at node {0}: {1}")]
    NodeExecutionFailed(NodeId, String),

    #[error("Graph contains cycles, cannot execute")]
    CycleDetected,
}

/// Main runtime configuration
#[derive(Debug, Clone)]
pub struct RuntimeConfig {
    /// Number of threads to use (None = use Rayon default)
    pub num_threads: Option<usize>,

    /// Enable memory pool for tensor allocation
    pub enable_memory_pool: bool,

    /// Initial memory pool size in bytes
    pub memory_pool_size: usize,

    /// Enable kernel caching
    pub enable_kernel_cache: bool,

    /// Enable operation fusion
    pub enable_fusion: bool,

    /// Debug mode (prints detailed execution info)
    pub debug: bool,
}

impl Default for RuntimeConfig {
    fn default() -> Self {
        Self {
            num_threads: None,
            enable_memory_pool: true,
            memory_pool_size: 1024 * 1024 * 1024, // 1GB default
            enable_kernel_cache: true,
            enable_fusion: true,
            debug: false,
        }
    }
}

impl RuntimeConfig {
    /// Creates a new runtime configuration with default values
    pub fn new() -> Self {
        Self::default()
    }

    /// Sets the number of threads
    pub fn with_num_threads(mut self, num_threads: usize) -> Self {
        self.num_threads = Some(num_threads);
        self
    }

    /// Enables or disables the memory pool
    pub fn with_memory_pool(mut self, enabled: bool) -> Self {
        self.enable_memory_pool = enabled;
        self
    }

    /// Sets the memory pool size
    pub fn with_memory_pool_size(mut self, size: usize) -> Self {
        self.memory_pool_size = size;
        self
    }

    /// Enables or disables kernel caching
    pub fn with_kernel_cache(mut self, enabled: bool) -> Self {
        self.enable_kernel_cache = enabled;
        self
    }

    /// Enables or disables operation fusion
    pub fn with_fusion(mut self, enabled: bool) -> Self {
        self.enable_fusion = enabled;
        self
    }

    /// Enables or disables debug mode
    pub fn with_debug(mut self, debug: bool) -> Self {
        self.debug = debug;
        self
    }
}

/// Graph executor - main entry point for running computation graphs
///
/// The executor manages the entire lifecycle of graph execution:
/// - Validates the graph structure
/// - Orders operations for efficient execution
/// - Allocates and manages tensor memory
/// - Executes operations in parallel where possible
/// - Returns final output tensors
pub struct Executor {
    /// Configuration for this executor
    config: RuntimeConfig,

    /// Reference to the computation graph
    graph: Arc<Graph>,

    /// Thread pool for parallel execution
    thread_pool: Arc<ThreadPool>,

    /// Memory pool for tensor allocation
    memory_pool: Option<Arc<MemoryPool>>,

    /// Registry of available kernels
    kernel_registry: Arc<KernelRegistry>,

    /// Cached execution plan (topological order)
    execution_plan: Vec<NodeId>,
}

impl Executor {
    /// Creates a new executor for the given graph
    pub fn new(graph: Arc<Graph>) -> Result<Self> {
        Self::with_config(graph, RuntimeConfig::default())
    }

    /// Creates a new executor with custom configuration
    pub fn with_config(graph: Arc<Graph>, config: RuntimeConfig) -> Result<Self> {
        // Validate graph before creating executor
        graph.validate().map_err(|e| RuntimeError::Execution(format!("Graph validation failed: {}", e)))?;

        // Build execution plan (topological order)
        let execution_plan = graph.topological_order()
            .map_err(|_| RuntimeError::CycleDetected)?;

        // Create thread pool
        let num_threads = config.num_threads.unwrap_or_else(|| {
            // Use number of physical cores if not specified
            num_cpus::get_physical()
        });
        let thread_pool = Arc::new(
            rayon::ThreadPoolBuilder::new()
                .num_threads(num_threads)
                .build()
                .map_err(|e| RuntimeError::Execution(format!("Failed to create thread pool: {}", e)))?
        );

        // Create memory pool if enabled
        let memory_pool = if config.enable_memory_pool {
            Some(Arc::new(MemoryPool::new(config.memory_pool_size)?))
        } else {
            None
        };

        // Initialize kernel registry
        let kernel_registry = Arc::new(KernelRegistry::new()?);

        Ok(Self {
            config,
            graph,
            thread_pool,
            memory_pool,
            kernel_registry,
            execution_plan,
        })
    }

    /// Executes the graph with the given input tensors
    ///
    /// # Arguments
    /// * `inputs` - Map from input node ID to input tensor
    ///
    /// # Returns
    /// Map from output node ID to output tensor
    pub fn run(&self, inputs: HashMap<NodeId, Tensor>) -> Result<HashMap<NodeId, Tensor>> {
        if self.config.debug {
            println!("Starting graph execution");
            println!("Graph: {}", self.graph.name);
            println!("Nodes: {}", self.graph.num_nodes());
            println!("Inputs: {:?}", self.graph.inputs);
            println!("Outputs: {:?}", self.graph.outputs);
        }

        // Validate inputs
        for &input_id in &self.graph.inputs {
            if !inputs.contains_key(&input_id) {
                return Err(RuntimeError::Execution(format!(
                    "Missing input for node {}", input_id
                )));
            }
        }

        // Create execution context
        let mut ctx = ExecutionContext::new(
            inputs,
            self.memory_pool.clone(),
            self.kernel_registry.clone(),
            self.config.clone(),
        );

        // Execute nodes in topological order
        for &node_id in &self.execution_plan {
            if self.config.debug {
                println!("Executing node {}", node_id);
            }

            self.execute_node(&mut ctx, node_id)?;
        }

        // Collect outputs
        let mut outputs = HashMap::new();
        for &output_id in &self.graph.outputs {
            if let Some(tensor) = ctx.get_tensor(output_id) {
                outputs.insert(output_id, tensor.clone());
            } else {
                return Err(RuntimeError::Execution(format!(
                    "Output node {} has no computed tensor", output_id
                )));
            }
        }

        if self.config.debug {
            println!("Graph execution completed successfully");
        }

        Ok(outputs)
    }

    /// Executes a single node
    fn execute_node(&self, ctx: &mut ExecutionContext, node_id: NodeId) -> Result<()> {
        let node = self.graph.get_node(node_id)?;

        // Skip if this is a constant (already loaded)
        if node.is_constant {
            return Ok(());
        }

        // Skip if this is an input (already provided)
        if matches!(node.op_type, blaze_core::ir::OpType::Input) {
            return Ok(());
        }

        // Gather input tensors
        let mut input_tensors = Vec::new();
        for &input_id in &node.inputs {
            let tensor = ctx.get_tensor(input_id)
                .ok_or_else(|| RuntimeError::Execution(format!("Input tensor not found for node {}", input_id)))?;
            input_tensors.push(tensor.clone());
        }

        // Execute the operation
        let output_tensors = self.kernel_registry.execute(
            &node.op_type,
            &input_tensors,
            &self.thread_pool,
        ).map_err(|e| RuntimeError::NodeExecutionFailed(node_id, e))?;

        // Store output tensors
        for (i, output_tensor) in output_tensors.into_iter().enumerate() {
            ctx.set_tensor(node_id, i, output_tensor)?;
        }

        Ok(())
    }

    /// Returns the configuration for this executor
    pub fn config(&self) -> &RuntimeConfig {
        &self.config
    }

    /// Returns a reference to the graph
    pub fn graph(&self) -> &Graph {
        &self.graph
    }

    /// Returns the execution plan (topological order)
    pub fn execution_plan(&self) -> &[NodeId] {
        &self.execution_plan
    }

    /// Returns memory pool statistics
    pub fn memory_stats(&self) -> Option<MemoryStats> {
        self.memory_pool.as_ref().map(|pool| pool.stats())
    }
}

/// Execution context - holds state during graph execution
pub struct ExecutionContext {
    /// Tensor storage: (node_id, output_index) -> tensor
    tensors: HashMap<(NodeId, usize), Tensor>,

    /// Memory pool for allocation
    memory_pool: Option<Arc<MemoryPool>>,

    /// Kernel registry
    kernel_registry: Arc<KernelRegistry>,

    /// Configuration
    config: RuntimeConfig,
}

impl ExecutionContext {
    /// Creates a new execution context
    pub fn new(
        inputs: HashMap<NodeId, Tensor>,
        memory_pool: Option<Arc<MemoryPool>>,
        kernel_registry: Arc<KernelRegistry>,
        config: RuntimeConfig,
    ) -> Self {
        let mut tensors = HashMap::new();

        // Store input tensors
        for (node_id, tensor) in inputs {
            tensors.insert((node_id, 0), tensor);
        }

        // Load constant tensors from graph
        // This would need access to the graph, which is handled in Executor

        Self {
            tensors,
            memory_pool,
            kernel_registry,
            config,
        }
    }

    /// Gets a tensor from the context
    pub fn get_tensor(&self, node_id: NodeId) -> Option<&Tensor> {
        self.tensors.get(&(node_id, 0))
    }

    /// Stores a tensor in the context
    pub fn set_tensor(&mut self, node_id: NodeId, output_index: usize, tensor: Tensor) -> Result<()> {
        self.tensors.insert((node_id, output_index), tensor);
        Ok(())
    }

    /// Allocates a new tensor
    pub fn allocate(&self, shape: Vec<usize>, dtype: blaze_core::DType) -> Result<Tensor> {
        if let Some(pool) = &self.memory_pool {
            // Allocate from memory pool
            pool.allocate(shape, dtype)
                .map_err(|e| RuntimeError::Allocation(e.to_string()))
        } else {
            // Allocate directly
            Tensor::zeros(shape, dtype)
        }
    }
}

/// Memory pool statistics
#[derive(Debug, Clone)]
pub struct MemoryStats {
    /// Total pool size in bytes
    pub total_size: usize,

    /// Currently used bytes
    pub used_bytes: usize,

    /// Number of allocations
    pub num_allocations: usize,

    /// Number of deallocations
    pub num_deallocations: usize,

    /// Maximum concurrent usage
    pub peak_usage: usize,
}

/// Helper function to create a default executor
pub fn create_executor(graph: Arc<Graph>) -> Result<Executor> {
    Executor::new(graph)
}

/// Helper function to create an executor with custom config
pub fn create_executor_with_config(graph: Arc<Graph>, config: RuntimeConfig) -> Result<Executor> {
    Executor::with_config(graph, config)
}

#[cfg(test)]
mod tests {
    use super::*;
    use blaze_core::{GraphBuilder, DType, ir::OpType};

    #[test]
    fn test_runtime_config_default() {
        let config = RuntimeConfig::default();
        assert!(config.enable_memory_pool);
        assert_eq!(config.memory_pool_size, 1024 * 1024 * 1024);
        assert!(config.enable_kernel_cache);
        assert!(config.enable_fusion);
        assert!(!config.debug);
    }

    #[test]
    fn test_runtime_config_builder() {
        let config = RuntimeConfig::new()
            .with_num_threads(4)
            .with_memory_pool(false)
            .with_memory_pool_size(512 * 1024 * 1024)
            .with_debug(true);

        assert_eq!(config.num_threads, Some(4));
        assert!(!config.enable_memory_pool);
        assert_eq!(config.memory_pool_size, 512 * 1024 * 1024);
        assert!(config.debug);
    }

    #[test]
    fn test_create_simple_graph() {
        let mut builder = GraphBuilder::new("test");

        // Create a simple graph: input -> relu -> output
        let input_id = builder.add_node(OpType::Input, vec![], Some("input".to_string())).unwrap();
        let relu_id = builder.add_node(OpType::ReLU, vec![input_id], Some("relu".to_string())).unwrap();

        let graph = Arc::new(builder.build().unwrap());
        let executor = create_executor(graph).unwrap();

        assert_eq!(executor.execution_plan().len(), 2);
        assert_eq!(executor.config().num_threads, None);
    }

    #[test]
    fn test_context_store_retrieve() {
        let mut ctx = ExecutionContext::new(
            HashMap::new(),
            None,
            Arc::new(KernelRegistry::new().unwrap()),
            RuntimeConfig::default(),
        );

        let tensor = Tensor::zeros(vec![2, 3], DType::F32).unwrap();
        ctx.set_tensor(0, 0, tensor.clone()).unwrap();

        let retrieved = ctx.get_tensor(0);
        assert!(retrieved.is_some());
        assert_eq!(retrieved.unwrap().shape(), &[2, 3]);
    }
}
