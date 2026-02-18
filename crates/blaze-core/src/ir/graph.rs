```path/to/blaze/crates/blaze-core/src/ir/graph.rs//! Computation Graph
//!
//! This module defines the core computation graph structure for Blaze. The graph
//! is a directed acyclic graph (DAG) where nodes represent operations and edges
//! represent data dependencies.

use std::collections::{HashMap, HashSet, VecDeque};
use std::sync::Arc;

use serde::{Deserialize, Serialize};

use crate::tensor::{Tensor, TensorMeta};
use crate::{Error, Result};

use super::{Node, NodeId, OpType, TensorInfo};

/// A computation graph representing a neural network
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Graph {
    /// Unique identifier for this graph
    pub name: String,

    /// All nodes in the graph
    pub nodes: Vec<Node>,

    /// Map from node ID to node index in the nodes vector
    pub node_map: HashMap<NodeId, usize>,

    /// Input nodes of the graph (placeholder nodes)
    pub inputs: Vec<NodeId>,

    /// Output nodes of the graph
    pub outputs: Vec<NodeId>,

    /// Constant tensors (weights, biases, etc.) stored by node ID
    pub constants: HashMap<NodeId, Tensor>,

    /// Tensor metadata for all node outputs (filled during type inference)
    pub tensor_info: HashMap<NodeId, Vec<TensorInfo>>,
}

impl Graph {
    /// Creates a new empty graph
    pub fn new(name: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            nodes: Vec::new(),
            node_map: HashMap::new(),
            inputs: Vec::new(),
            outputs: Vec::new(),
            constants: HashMap::new(),
            tensor_info: HashMap::new(),
        }
    }

    /// Returns the next available node ID
    pub fn next_node_id(&self) -> NodeId {
        self.nodes.len()
    }

    /// Adds a node to the graph
    pub fn add_node(&mut self, node: Node) -> Result<NodeId> {
        let id = node.id;

        // Validate that node ID is consistent
        if id != self.next_node_id() {
            return Err(Error::InvalidShape(format!(
                "Node ID {} does not match expected ID {}",
                id,
                self.next_node_id()
            )));
        }

        // Validate input nodes exist
        for &input_id in &node.inputs {
            if input_id >= self.next_node_id() {
                return Err(Error::NodeNotFound(input_id));
            }
        }

        self.node_map.insert(id, self.nodes.len());
        self.nodes.push(node);
        Ok(id)
    }

    /// Gets a reference to a node by ID
    pub fn get_node(&self, node_id: NodeId) -> Result<&Node> {
        self.node_map
            .get(&node_id)
            .map(|&idx| &self.nodes[idx])
            .ok_or_else(|| Error::NodeNotFound(node_id))
    }

    /// Gets a mutable reference to a node by ID
    pub fn get_node_mut(&mut self, node_id: NodeId) -> Result<&mut Node> {
        self.node_map
            .get(&node_id)
            .copied()
            .map(|idx| &mut self.nodes[idx])
            .ok_or_else(|| Error::NodeNotFound(node_id))
    }

    /// Adds a constant tensor to the graph
    pub fn add_constant(&mut self, node_id: NodeId, tensor: Tensor) {
        self.constants.insert(node_id, tensor);
    }

    /// Gets a constant tensor by node ID
    pub fn get_constant(&self, node_id: NodeId) -> Option<&Tensor> {
        self.constants.get(&node_id)
    }

    /// Registers a node as a graph input
    pub fn add_input(&mut self, node_id: NodeId) -> Result<()> {
        if !self.node_map.contains_key(&node_id) {
            return Err(Error::NodeNotFound(node_id));
        }

        if !self.inputs.contains(&node_id) {
            self.inputs.push(node_id);
        }
        Ok(())
    }

    /// Registers a node as a graph output
    pub fn add_output(&mut self, node_id: NodeId) -> Result<()> {
        if !self.node_map.contains_key(&node_id) {
            return Err(Error::NodeNotFound(node_id));
        }

        // Mark the node as an output
        if let Some(node) = self.get_node_mut(node_id) {
            node.set_output(true);
        }

        if !self.outputs.contains(&node_id) {
            self.outputs.push(node_id);
        }
        Ok(())
    }

    /// Returns the number of nodes in the graph
    pub fn num_nodes(&self) -> usize {
        self.nodes.len()
    }

    /// Returns the number of input nodes
    pub fn num_inputs(&self) -> usize {
        self.inputs.len()
    }

    /// Returns the number of output nodes
    pub fn num_outputs(&self) -> usize {
        self.outputs.len()
    }

    /// Gets all input nodes
    pub fn get_input_nodes(&self) -> Vec<&Node> {
        self.inputs
            .iter()
            .filter_map(|&id| self.get_node(id).ok())
            .collect()
    }

    /// Gets all output nodes
    pub fn get_output_nodes(&self) -> Vec<&Node> {
        self.outputs
            .iter()
            .filter_map(|&id| self.get_node(id).ok())
            .collect()
    }

    /// Returns topological order of nodes
    ///
    /// Uses Kahn's algorithm to find a valid topological ordering.
    /// Returns an error if the graph contains cycles.
    pub fn topological_order(&self) -> Result<Vec<NodeId>> {
        // Calculate in-degrees for all nodes
        let mut in_degree: HashMap<NodeId, usize> = HashMap::new();
        for node in &self.nodes {
            in_degree.insert(node.id, 0);
        }

        for node in &self.nodes {
            for &input_id in &node.inputs {
                *in_degree.entry(input_id).or_insert(0) += 1;
            }
        }

        // Find all nodes with zero in-degree
        let mut queue: VecDeque<NodeId> = in_degree
            .iter()
            .filter(|(_, &deg)| deg == 0)
            .map(|(&id, _)| id)
            .collect();

        let mut result = Vec::new();

        while let Some(node_id) = queue.pop_front() {
            result.push(node_id);

            // Get the node and process its successors
            if let Ok(node) = self.get_node(node_id) {
                // Find all nodes that use this node as input
                for other_node in &self.nodes {
                    if other_node.inputs.contains(&node_id) {
                        let deg = in_degree.get_mut(&other_node.id).unwrap();
                        *deg -= 1;
                        if *deg == 0 {
                            queue.push_back(other_node.id);
                        }
                    }
                }
            }
        }

        // Check if we visited all nodes (no cycles)
        if result.len() != self.nodes.len() {
            return Err(Error::CycleDetected);
        }

        Ok(result)
    }

    /// Validates the graph structure
    pub fn validate(&self) -> Result<()> {
        // Check that all nodes exist
        for node in &self.nodes {
            for &input_id in &node.inputs {
                if !self.node_map.contains_key(&input_id) {
                    return Err(Error::NodeNotFound(input_id));
                }
            }
        }

        // Check that inputs are valid
        for &input_id in &self.inputs {
            if !self.node_map.contains_key(&input_id) {
                return Err(Error::NodeNotFound(input_id));
            }
        }

        // Check that outputs are valid
        for &output_id in &self.outputs {
            if !self.node_map.contains_key(&output_id) {
                return Err(Error::NodeNotFound(output_id));
            }
        }

        // Check for cycles
        self.topological_order()?;

        // Validate constants
        for (&node_id, tensor) in &self.constants {
            if let Ok(node) = self.get_node(node_id) {
                if !node.is_constant {
                    return Err(Error::InvalidShape(format!(
                        "Node {} has constant data but is not marked as constant",
                        node_id
                    )));
                }
            }
        }

        Ok(())
    }

    /// Gets tensor info for a node's output
    pub fn get_tensor_info(&self, node_id: NodeId, output_idx: usize) -> Option<&TensorInfo> {
        self.tensor_info.get(&node_id)?.get(output_idx)
    }

    /// Sets tensor info for a node's output
    pub fn set_tensor_info(&mut self, node_id: NodeId, output_idx: usize, info: TensorInfo) {
        self.tensor_info
            .entry(node_id)
            .or_insert_with(Vec::new)
            .insert(output_idx, info);
    }

    /// Returns a human-readable representation of the graph
    pub fn debug_string(&self) -> String {
        let mut s = String::new();
        s.push_str(&format!("Graph: {}\n", self.name));
        s.push_str(&format!("Nodes: {}\n", self.num_nodes()));
        s.push_str(&format!("Inputs: {:?}\n", self.inputs));
        s.push_str(&format!("Outputs: {:?}\n", self.outputs));
        s.push_str("\nNodes:\n");

        for node in &self.nodes {
            s.push_str(&format!("  {}\n", node.description()));
        }

        s
    }

    /// Returns nodes in topological order for execution
    pub fn execution_order(&self) -> Result<Vec<&Node>> {
        let order = self.topological_order()?;
        Ok(order
            .into_iter()
            .filter_map(|id| self.get_node(id).ok())
            .collect())
    }
}

/// Builder for constructing computation graphs
pub struct GraphBuilder {
    graph: Graph,
}

impl GraphBuilder {
    /// Creates a new graph builder
    pub fn new(name: impl Into<String>) -> Self {
        Self {
            graph: Graph::new(name),
        }
    }

    /// Adds an input placeholder node
    pub fn add_input(
        &mut self,
        name: String,
        shape: Vec<isize>,
        dtype: super::DType,
    ) -> Result<NodeId> {
        let id = self.graph.next_node_id();
        let mut node = Node::with_name(id, OpType::Input, Vec::new(), name);

        // Set tensor info for the input
        let info = TensorInfo::with_name(shape, dtype, "input".to_string());
        self.graph.set_tensor_info(id, 0, info);

        self.graph.add_node(node)?;
        self.graph.add_input(id)?;
        Ok(id)
    }

    /// Adds a node with the specified operation
    pub fn add_node(
        &mut self,
        op_type: OpType,
        inputs: Vec<NodeId>,
        name: Option<String>,
    ) -> Result<NodeId> {
        let id = self.graph.next_node_id();
        let node = match name {
            Some(n) => Node::with_name(id, op_type, inputs, n),
            None => Node::new(id, op_type, inputs),
        };

        self.graph.add_node(node)
    }

    /// Adds a constant node with the provided tensor
    pub fn add_constant(&mut self, tensor: Tensor, name: Option<String>) -> Result<NodeId> {
        let id = self.graph.next_node_id();
        let mut node = match name {
            Some(n) => Node::with_name(id, OpType::Input, Vec::new(), n),
            None => Node::new(id, OpType::Input, Vec::new()),
        };
        node.set_constant(true);

        self.graph.add_node(node)?;
        self.graph.add_constant(id, tensor);
        Ok(id)
    }

    /// Marks a node as an output
    pub fn set_output(&mut self, node_id: NodeId) -> Result<()> {
        self.graph.add_output(node_id)
    }

    /// Builds the graph, returning it after validation
    pub fn build(self) -> Result<Graph> {
        self.graph.validate()?;
        Ok(self.graph)
    }

    /// Returns the graph without validation (useful for debugging)
    pub fn build_unchecked(self) -> Graph {
        self.graph
    }

    /// Gets a reference to the graph being built
    pub fn graph(&self) -> &Graph {
        &self.graph
    }

    /// Gets a mutable reference to the graph being built
    pub fn graph_mut(&mut self) -> &mut Graph {
        &mut self.graph
    }
}

impl Default for GraphBuilder {
    fn default() -> Self {
        Self::new("graph")
    }
}

/// Helper methods for graph construction
impl Graph {
    /// Creates a simple linear layer: input -> Linear -> activation -> output
    pub fn create_linear_layer(
        &mut self,
        input_id: NodeId,
        weight_id: NodeId,
        bias_id: Option<NodeId>,
        out_features: usize,
        activation: Option<OpType>,
        name_prefix: &str,
    ) -> Result<NodeId> {
        // Create linear node
        let linear_inputs = if let Some(bias_id) = bias_id {
            vec![input_id, weight_id, bias_id]
        } else {
            vec![input_id, weight_id]
        };

        let linear_id = self.add_node(Node::with_name(
            self.next_node_id(),
            OpType::Linear {
                out_features,
                has_bias: bias_id.is_some(),
            },
            linear_inputs,
            format!("{}_linear", name_prefix),
        ))?;

        // Apply activation if specified
        if let Some(act_op) = activation {
            let act_id = self.add_node(Node::with_name(
                self.next_node_id(),
                act_op,
                vec![linear_id],
                format!("{}_activation", name_prefix),
            ))?;
            Ok(act_id)
        } else {
            Ok(linear_id)
        }
    }

    /// Creates a convolution block: Conv -> BatchNorm -> ReLU
    pub fn create_conv_block(
        &mut self,
        input_id: NodeId,
        weight_id: NodeId,
        bias_id: Option<NodeId>,
        bn_weight_id: Option<NodeId>,
        bn_bias_id: Option<NodeId>,
        bn_mean_id: Option<NodeId>,
        bn_var_id: Option<NodeId>,
        kernel_size: (usize, usize),
        stride: (usize, usize),
        padding: (usize, usize),
        name_prefix: &str,
    ) -> Result<NodeId> {
        // Create conv node
        let conv_inputs = if let Some(bias_id) = bias_id {
            vec![input_id, weight_id, bias_id]
        } else {
            vec![input_id, weight_id]
        };

        let conv_id = self.add_node(Node::with_name(
            self.next_node_id(),
            OpType::Conv2d {
                kernel_size,
                stride,
                padding,
                dilation: (1, 1),
                groups: 1,
                has_bias: bias_id.is_some(),
            },
            conv_inputs,
            format!("{}_conv", name_prefix),
        ))?;

        // Apply BatchNorm if parameters provided
        let bn_id = if let (Some(w), Some(b), Some(m), Some(v)) =
            (bn_weight_id, bn_bias_id, bn_mean_id, bn_var_id) {
            let bn_node = Node::with_name(
                self.next_node_id(),
                OpType::BatchNorm2d {
                    eps: 1e-5,
                    momentum: 0.1,
                    affine: true,
                },
                vec![conv_id, w, b, m, v],
                format!("{}_bn", name_prefix),
            );
            self.add_node(bn_node)?
        } else {
            conv_id
        };

        // Apply ReLU
        let relu_id = self.add_node(Node::with_name(
            self.next_node_id(),
            OpType::ReLU,
            vec![bn_id],
            format!("{}_relu", name_prefix),
        ))?;

        Ok(relu_id)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dtype::DType;

    #[test]
    fn test_graph_creation() {
        let graph = Graph::new("test_graph");
        assert_eq!(graph.name, "test_graph");
        assert_eq!(graph.num_nodes(), 0);
    }

    #[test]
    fn test_graph_builder() {
        let mut builder = GraphBuilder::new("test");

        let input_id = builder.add_input("input".to_string(), vec![1, 10], DType::F32.into()).unwrap();
        let output_id = builder.add_node(OpType::ReLU, vec![input_id], Some("relu".to_string())).unwrap();
        builder.set_output(output_id).unwrap();

        let graph = builder.build().unwrap();
        assert_eq!(graph.num_nodes(), 2);
        assert_eq!(graph.num_inputs(), 1);
        assert_eq!(graph.num_outputs(), 1);
    }

    #[test]
    fn test_add_constant() {
        let mut builder = GraphBuilder::new("test");
        let tensor = Tensor::zeros(vec![10], DType::F32).unwrap();
        let const_id = builder.add_constant(tensor, Some("weight".to_string())).unwrap();

        let graph = builder.build().unwrap();
        assert!(graph.get_constant(const_id).is_some());
    }

    #[test]
    fn test_topological_order() {
        let mut builder = GraphBuilder::new("test");

        let input1 = builder.add_input("input1".to_string(), vec![1, 10], DType::F32.into()).unwrap();
        let input2 = builder.add_input("input2".to_string(), vec![1, 10], DType::F32.into()).unwrap();
        let add1 = builder.add_node(OpType::Add, vec![input1, input2], Some("add1".to_string())).unwrap();
        let relu = builder.add_node(OpType::ReLU, vec![add1], Some("relu".to_string())).unwrap();
        builder.set_output(relu).unwrap();

        let graph = builder.build().unwrap();
        let order = graph.topological_order().unwrap();

        // Input nodes should come before other nodes
        let input1_pos = order.iter().position(|&id| id == input1).unwrap();
        let add1_pos = order.iter().position(|&id| id == add1).unwrap();
        assert!(input1_pos < add1_pos);
    }

    #[test]
    fn test_cycle_detection() {
        let mut builder = GraphBuilder::new("test");

        let node1 = builder.add_node(OpType::ReLU, vec![1], Some("node1".to_string())).unwrap();
        let node2 = builder.add_node(OpType::ReLU, vec![node1], Some("node2".to_string())).unwrap();
        let _node3 = builder.add_node(OpType::ReLU, vec![node2], Some("node3".to_string())).unwrap();

        // Manually create a cycle by modifying inputs
        if let Ok(node) = builder.graph_mut().get_node_mut(node1) {
            node.inputs = vec![node2];
        }

        let result = builder.build();
        assert!(matches!(result, Err(Error::CycleDetected)));
    }

    #[test]
    fn test_invalid_node_reference() {
        let mut builder = GraphBuilder::new("test");

        // Try to add a node with non-existent input
        let result = builder.add_node(OpType::ReLU, vec![999], Some("invalid".to_string()));
        assert!(matches!(result, Err(Error::NodeNotFound(_))));
    }

    #[test]
    fn test_create_linear_layer() {
        let mut graph = Graph::new("test");
        let tensor = Tensor::zeros(vec![10, 20], DType::F32).unwrap();

        let input_id = graph.add_node(Node::new(0, OpType::Input, vec![])).unwrap();
        let weight_id = graph.add_node(Node::new(1, OpType::Input, vec![])).unwrap();
        graph.add_constant(weight_id, tensor);

        let output_id = graph
            .create_linear_layer(input_id, weight_id, None, 20, Some(OpType::ReLU), "fc")
            .unwrap();

        assert!(graph.get_node(output_id).is_ok());
    }

    #[test]
    fn test_graph_debug_string() {
        let mut builder = GraphBuilder::new("test");
        let input_id = builder.add_input("input".to_string(), vec![1, 10], DType::F32.into()).unwrap();
        let output_id = builder.add_node(OpType::ReLU, vec![input_id], Some("relu".to_string())).unwrap();
        builder.set_output(output_id).unwrap();

        let graph = builder.build().unwrap();
        let debug_str = graph.debug_string();
        assert!(debug_str.contains("Graph: test"));
        assert!(debug_str.contains("Nodes: 2"));
    }

    #[test]
    fn test_tensor_info() {
        let mut builder = GraphBuilder::new("test");
        let input_id = builder.add_input("input".to_string(), vec![1, 10], DType::F32.into()).unwrap();

        let graph = builder.build().unwrap();
        let info = graph.get_tensor_info(input_id, 0);
        assert!(info.is_some());
        assert_eq!(info.unwrap().shape, vec![1, 10]);
    }

    #[test]
    fn test_execution_order() {
        let mut builder = GraphBuilder::new("test");

        let input1 = builder.add_input("input1".to_string(), vec![1, 10], DType::F32.into()).unwrap();
        let input2 = builder.add_input("input2".to_string(), vec![1, 10], DType::F32.into()).unwrap();
        let add1 = builder.add_node(OpType::Add, vec![input1, input2], Some("add1".to_string())).unwrap();
        let mul1 = builder.add_node(OpType::Mul, vec![add1, input1], Some("mul1".to_string())).unwrap();
        builder.set_output(mul1).unwrap();

        let graph = builder.build().unwrap();
        let order = graph.execution_order().unwrap();

        assert_eq!(order.len(), 5); // 2 inputs + add + mul + output marker
    }
}
