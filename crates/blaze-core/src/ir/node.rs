```path/to/home/rungrod/blaze/crates/blaze-core/src/ir/node.rs//! Node and Operation Definitions
//!
//! This module defines the core node structure and operation types for the
//! Blaze intermediate representation. Each node represents a single operation
//! in the computation graph, with inputs, outputs, and operation-specific attributes.

use serde::{Deserialize, Serialize};
use std::collections::HashMap;

/// Unique identifier for a node in the graph
pub type NodeId = usize;

/// Represents a single operation node in the computation graph
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Node {
    /// Unique identifier for this node
    pub id: NodeId,
    /// The type of operation this node performs
    pub op_type: OpType,
    /// Input node IDs (edges in the computation graph)
    pub inputs: Vec<NodeId>,
    /// Output tensor metadata (shape and dtype are inferred during compilation)
    pub outputs: Vec<TensorInfo>,
    /// Name of this node (optional, useful for debugging and visualization)
    pub name: Option<String>,
    /// Whether this node's output is a graph output
    pub is_output: bool,
    /// Whether this node is a constant (has no inputs, static data)
    pub is_constant: bool,
}

impl Node {
    /// Creates a new node
    pub fn new(id: NodeId, op_type: OpType, inputs: Vec<NodeId>) -> Self {
        Self {
            id,
            op_type,
            inputs,
            outputs: Vec::new(), // Will be filled during type inference
            name: None,
            is_output: false,
            is_constant: false,
        }
    }

    /// Creates a new node with a name
    pub fn with_name(id: NodeId, op_type: OpType, inputs: Vec<NodeId>, name: String) -> Self {
        let mut node = Self::new(id, op_type, inputs);
        node.name = Some(name);
        node
    }

    /// Sets whether this node is a graph output
    pub fn set_output(&mut self, is_output: bool) {
        self.is_output = is_output;
    }

    /// Sets whether this node is a constant
    pub fn set_constant(&mut self, is_constant: bool) {
        self.is_constant = is_constant;
    }

    /// Returns the number of input tensors this node expects
    pub fn num_inputs(&self) -> usize {
        self.inputs.len()
    }

    /// Returns the number of output tensors this node produces
    pub fn num_outputs(&self) -> usize {
        self.outputs.len()
    }

    /// Returns a human-readable description of this node
    pub fn description(&self) -> String {
        let name_str = self.name.as_deref().unwrap_or("unnamed");
        let input_str = if self.inputs.is_empty() {
            "no inputs".to_string()
        } else {
            format!("{} input(s)", self.inputs.len())
        };
        format!(
            "Node(id={}, name={}, op={}, {})",
            self.id, name_str, self.op_type, input_str
        )
    }
}

/// Information about a tensor produced or consumed by a node
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TensorInfo {
    /// Name of the tensor (optional)
    pub name: Option<String>,
    /// Shape of the tensor (may contain -1 for dynamic dimensions during inference)
    pub shape: Vec<isize>,
    /// Data type
    pub dtype: DType,
}

impl TensorInfo {
    /// Creates a new tensor info
    pub fn new(shape: Vec<isize>, dtype: DType) -> Self {
        Self {
            name: None,
            shape,
            dtype,
        }
    }

    /// Creates a new tensor info with a name
    pub fn with_name(shape: Vec<isize>, dtype: DType, name: String) -> Self {
        Self {
            name: Some(name),
            shape,
            dtype,
        }
    }
}

/// Data type for tensors (simplified for serialization)
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum DType {
    F32,
    F16,
    BF16,
    F64,
    I8,
    U8,
    I16,
    U16,
    I32,
    U32,
    I64,
    U64,
    Bool,
}

impl From<crate::dtype::DType> for DType {
    fn from(dtype: crate::dtype::DType) -> Self {
        match dtype {
            crate::dtype::DType::F32 => DType::F32,
            crate::dtype::DType::F16 => DType::F16,
            crate::dtype::DType::BF16 => DType::BF16,
            crate::dtype::DType::F64 => DType::F64,
            crate::dtype::DType::I8 => DType::I8,
            crate::dtype::DType::U8 => DType::U8,
            crate::dtype::DType::I16 => DType::I16,
            crate::dtype::DType::U16 => DType::U16,
            crate::dtype::DType::I32 => DType::I32,
            crate::dtype::DType::U32 => DType::U32,
            crate::dtype::DType::I64 => DType::I64,
            crate::dtype::DType::U64 => DType::U64,
            crate::dtype::DType::Bool => DType::Bool,
        }
    }
}

impl From<DType> for crate::dtype::DType {
    fn from(dtype: DType) -> Self {
        match dtype {
            DType::F32 => crate::dtype::DType::F32,
            DType::F16 => crate::dtype::DType::F16,
            DType::BF16 => crate::dtype::DType::BF16,
            DType::F64 => crate::dtype::DType::F64,
            DType::I8 => crate::dtype::DType::I8,
            DType::U8 => crate::dtype::DType::U8,
            DType::I16 => crate::dtype::DType::I16,
            DType::U16 => crate::dtype::DType::U16,
            DType::I32 => crate::dtype::DType::I32,
            DType::U32 => crate::dtype::DType::U32,
            DType::I64 => crate::dtype::DType::I64,
            DType::U64 => crate::dtype::DType::U64,
            DType::Bool => crate::dtype::DType::Bool,
        }
    }
}

/// Operation type enumeration - defines all supported operations
#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum OpType {
    // === Input/Output Operations ===
    /// Input placeholder (e.g., model input)
    Input,
    /// Output placeholder (marks graph outputs)
    Output,

    // === Linear Algebra Operations ===
    /// Linear (fully connected) layer: y = xA^T + b
    Linear {
        out_features: usize,
        has_bias: bool,
    },
    /// General matrix multiplication
    MatMul,
    /// Batch matrix multiplication
    BatchMatMul,

    // === Convolution Operations ===
    /// 2D convolution
    Conv2d {
        kernel_size: (usize, usize),
        stride: (usize, usize),
        padding: (usize, usize),
        dilation: (usize, usize),
        groups: usize,
        has_bias: bool,
    },
    /// Depthwise 2D convolution
    DepthwiseConv2d {
        kernel_size: (usize, usize),
        stride: (usize, usize),
        padding: (usize, usize),
        dilation: (usize, usize),
        depth_multiplier: usize,
    },
    /// Transposed 2D convolution (deconvolution)
    ConvTranspose2d {
        kernel_size: (usize, usize),
        stride: (usize, usize),
        padding: (usize, usize),
        output_padding: (usize, usize),
        dilation: (usize, usize),
        groups: usize,
        has_bias: bool,
    },

    // === Activation Functions ===
    /// Rectified Linear Unit: max(0, x)
    ReLU,
    /// ReLU6: min(max(0, x), 6)
    ReLU6,
    /// Sigmoid: 1 / (1 + exp(-x))
    Sigmoid,
    /// Hyperbolic tangent
    Tanh,
    /// Gaussian Error Linear Unit
    GELU,
    /// Sigmoid Linear Unit: x * sigmoid(x)
    SiLU,
    /// Hard Swish
    HardSwish,
    /// Leaky ReLU
    LeakyReLU { alpha: f32 },
    /// Exponential Linear Unit
    ELU { alpha: f32 },
    /// Softplus
    Softplus,

    // === Pooling Operations ===
    /// 2D max pooling
    MaxPool2d {
        kernel_size: (usize, usize),
        stride: (usize, usize),
        padding: (usize, usize),
        dilation: (usize, usize),
        ceil_mode: bool,
    },
    /// 2D average pooling
    AvgPool2d {
        kernel_size: (usize, usize),
        stride: (usize, usize),
        padding: (usize, usize),
        ceil_mode: bool,
        count_include_pad: bool,
    },
    /// Adaptive average pooling to a specific output size
    AdaptiveAvgPool2d {
        output_size: (usize, usize),
    },
    /// Adaptive max pooling to a specific output size
    AdaptiveMaxPool2d {
        output_size: (usize, usize),
    },
    /// Global average pooling (reduces to 1x1)
    GlobalAvgPool2d,

    // === Normalization Operations ===
    /// 2D batch normalization
    BatchNorm2d {
        eps: f32,
        momentum: f32,
        affine: bool,
    },
    /// 1D layer normalization
    LayerNorm {
        normalized_shape: Vec<usize>,
        eps: f32,
        elementwise_affine: bool,
    },
    /// Instance normalization
    InstanceNorm2d {
        eps: f32,
        momentum: f32,
        affine: bool,
    },
    /// Group normalization
    GroupNorm {
        num_groups: usize,
        num_channels: usize,
        eps: f32,
        affine: bool,
    },

    // === Reshape Operations ===
    /// Reshape tensor to new shape
    Reshape {
        shape: Vec<isize>,
    },
    /// Flatten tensor starting from a specific dimension
    Flatten {
        start_dim: usize,
        end_dim: usize,
    },
    /// Transpose tensor dimensions
    Transpose {
        dim0: usize,
        dim1: usize,
    },
    /// Permute tensor dimensions
    Permute {
        dims: Vec<usize>,
    },
    /// Remove dimension of size 1
    Squeeze {
        dim: Option<usize>,
    },
    /// Add dimension of size 1
    Unsqueeze {
        dim: usize,
    },
    /// View tensor with new shape (alias for reshape)
    View {
        shape: Vec<isize>,
    },

    // === Binary Operations (Element-wise) ===
    /// Element-wise addition
    Add,
    /// Element-wise subtraction
    Sub,
    /// Element-wise multiplication
    Mul,
    /// Element-wise division
    Div,
    /// Element-wise power
    Pow,
    /// Element-wise minimum
    Min,
    /// Element-wise maximum
    Max,
    /// Element-wise comparison (less than)
    Less,
    /// Element-wise comparison (greater than)
    Greater,
    /// Element-wise comparison (less than or equal)
    LessEqual,
    /// Element-wise comparison (greater than or equal)
    GreaterEqual,
    /// Element-wise comparison (equal)
    Equal,
    /// Element-wise comparison (not equal)
    NotEqual,

    // === Unary Operations ===
    /// Absolute value
    Abs,
    /// Negation
    Neg,
    /// Square
    Square,
    /// Square root
    Sqrt,
    /// Reciprocal
    Reciprocal,
    /// Natural logarithm
    Log,
    /// Exponential
    Exp,
    /// Logarithm base 10
    Log10,
    /// Logarithm base 2
    Log2,
    /// Round to nearest integer
    Round,
    /// Floor
    Floor,
    /// Ceiling
    Ceil,
    /// Clip values to a range
    Clip {
        min: f32,
        max: f32,
    },

    // === Reduction Operations ===
    /// Sum along specified dimensions
    ReduceSum {
        dims: Vec<usize>,
        keepdim: bool,
    },
    /// Mean along specified dimensions
    ReduceMean {
        dims: Vec<usize>,
        keepdim: bool,
    },
    /// Maximum along specified dimensions
    ReduceMax {
        dims: Vec<usize>,
        keepdim: bool,
    },
    /// Minimum along specified dimensions
    ReduceMin {
        dims: Vec<usize>,
        keepdim: bool,
    },
    /// Product along specified dimensions
    ReduceProd {
        dims: Vec<usize>,
        keepdim: bool,
    },
    /// L1 norm along specified dimensions
    ReduceL1 {
        dims: Vec<usize>,
        keepdim: bool,
    },
    /// L2 norm along specified dimensions
    ReduceL2 {
        dims: Vec<usize>,
        keepdim: bool,
    },
    /// Argmax along specified dimension
    ArgMax {
        dim: usize,
        keepdim: bool,
    },
    /// Argmin along specified dimension
    ArgMin {
        dim: usize,
        keepdim: bool,
    },
    /// Sum of all elements (scalar output)
    SumAll,
    /// Mean of all elements (scalar output)
    MeanAll,

    // === Concatenation and Stacking ===
    /// Concatenate tensors along a dimension
    Concat {
        dim: usize,
    },
    /// Stack tensors along a new dimension
    Stack {
        dim: usize,
    },
    /// Split tensor along a dimension
    Split {
        dim: usize,
        sections: Vec<usize>,
    },
    /// Chunk tensor into equal-sized pieces
    Chunk {
        dim: usize,
        chunks: usize,
    },

    // === Softmax Operations ===
    /// Softmax along a dimension
    Softmax {
        dim: isize,
    },
    /// Log softmax along a dimension
    LogSoftmax {
        dim: isize,
    },

    // === Dropout (inference = passthrough) ===
    /// Dropout (no-op during inference)
    Dropout {
        p: f32,
        inplace: bool,
    },

    // === Padding Operations ===
    /// Pad tensor
    Pad {
        padding: Vec<usize>, // [left, right, top, bottom, ...] for each dimension
        mode: PadMode,
        value: f32,
    },

    // === Upsampling ===
    /// Upsample using nearest neighbor
    UpsampleNearest2d {
        scale_factor: (f32, f32),
    },
    /// Upsample using bilinear interpolation
    UpsampleBilinear2d {
        scale_factor: (f32, f32),
        align_corners: bool,
    },

    // === Other Operations ===
    /// Cast tensor to different data type
    Cast {
        to: DType,
    },
    /// Identity operation (no-op)
    Identity,
    /// Copy tensor (explicit memory copy)
    Copy,
    /// Gemm operation: alpha * A * B + beta * C
    Gemm {
        alpha: f32,
        beta: f32,
        trans_a: bool,
        trans_b: bool,
    },
}

/// Padding mode for Pad operation
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub enum PadMode {
    Constant,
    Reflect,
    Replicate,
    Circular,
}

impl OpType {
    /// Returns the name of this operation type
    pub fn name(&self) -> &'static str {
        match self {
            OpType::Input => "Input",
            OpType::Output => "Output",
            OpType::Linear { .. } => "Linear",
            OpType::MatMul => "MatMul",
            OpType::BatchMatMul => "BatchMatMul",
            OpType::Conv2d { .. } => "Conv2d",
            OpType::DepthwiseConv2d { .. } => "DepthwiseConv2d",
            OpType::ConvTranspose2d { .. } => "ConvTranspose2d",
            OpType::ReLU => "ReLU",
            OpType::ReLU6 => "ReLU6",
            OpType::Sigmoid => "Sigmoid",
            OpType::Tanh => "Tanh",
            OpType::GELU => "GELU",
            OpType::SiLU => "SiLU",
            OpType::HardSwish => "HardSwish",
            OpType::LeakyReLU { .. } => "LeakyReLU",
            OpType::ELU { .. } => "ELU",
            OpType::Softplus => "Softplus",
            OpType::MaxPool2d { .. } => "MaxPool2d",
            OpType::AvgPool2d { .. } => "AvgPool2d",
            OpType::AdaptiveAvgPool2d { .. } => "AdaptiveAvgPool2d",
            OpType::AdaptiveMaxPool2d { .. } => "AdaptiveMaxPool2d",
            OpType::GlobalAvgPool2d => "GlobalAvgPool2d",
            OpType::BatchNorm2d { .. } => "BatchNorm2d",
            OpType::LayerNorm { .. } => "LayerNorm",
            OpType::InstanceNorm2d { .. } => "InstanceNorm2d",
            OpType::GroupNorm { .. } => "GroupNorm",
            OpType::Reshape { .. } => "Reshape",
            OpType::Flatten { .. } => "Flatten",
            OpType::Transpose { .. } => "Transpose",
            OpType::Permute { .. } => "Permute",
            OpType::Squeeze { .. } => "Squeeze",
            OpType::Unsqueeze { .. } => "Unsqueeze",
            OpType::View { .. } => "View",
            OpType::Add => "Add",
            OpType::Sub => "Sub",
            OpType::Mul => "Mul",
            OpType::Div => "Div",
            OpType::Pow => "Pow",
            OpType::Min => "Min",
            OpType::Max => "Max",
            OpType::Less => "Less",
            OpType::Greater => "Greater",
            OpType::LessEqual => "LessEqual",
            OpType::GreaterEqual => "GreaterEqual",
            OpType::Equal => "Equal",
            OpType::NotEqual => "NotEqual",
            OpType::Abs => "Abs",
            OpType::Neg => "Neg",
            OpType::Square => "Square",
            OpType::Sqrt => "Sqrt",
            OpType::Reciprocal => "Reciprocal",
            OpType::Log => "Log",
            OpType::Exp => "Exp",
            OpType::Log10 => "Log10",
            OpType::Log2 => "Log2",
            OpType::Round => "Round",
            OpType::Floor => "Floor",
            OpType::Ceil => "Ceil",
            OpType::Clip { .. } => "Clip",
            OpType::ReduceSum { .. } => "ReduceSum",
            OpType::ReduceMean { .. } => "ReduceMean",
            OpType::ReduceMax { .. } => "ReduceMax",
            OpType::ReduceMin { .. } => "ReduceMin",
            OpType::ReduceProd { .. } => "ReduceProd",
            OpType::ReduceL1 { .. } => "ReduceL1",
            OpType::ReduceL2 { .. } => "ReduceL2",
            OpType::ArgMax { .. } => "ArgMax",
            OpType::ArgMin { .. } => "ArgMin",
            OpType::SumAll => "SumAll",
            OpType::MeanAll => "MeanAll",
            OpType::Concat { .. } => "Concat",
            OpType::Stack { .. } => "Stack",
            OpType::Split { .. } => "Split",
            OpType::Chunk { .. } => "Chunk",
            OpType::Softmax { .. } => "Softmax",
            OpType::LogSoftmax { .. } => "LogSoftmax",
            OpType::Dropout { .. } => "Dropout",
            OpType::Pad { .. } => "Pad",
            OpType::UpsampleNearest2d { .. } => "UpsampleNearest2d",
            OpType::UpsampleBilinear2d { .. } => "UpsampleBilinear2d",
            OpType::Cast { .. } => "Cast",
            OpType::Identity => "Identity",
            OpType::Copy => "Copy",
            OpType::Gemm { .. } => "Gemm",
        }
    }

    /// Returns whether this operation is element-wise
    pub fn is_elementwise(&self) -> bool {
        matches!(
            self,
            OpType::Add | OpType::Sub | OpType::Mul | OpType::Div |
            OpType::Pow | OpType::Min | OpType::Max |
            OpType::Less | OpType::Greater | OpType::LessEqual | OpType::GreaterEqual |
            OpType::Equal | OpType::NotEqual |
            OpType::Abs | OpType::Neg | OpType::Square | OpType::Sqrt |
            OpType::Reciprocal | OpType::Log | OpType::Exp |
            OpType::Log10 | OpType::Log2 | OpType::Round | OpType::Floor | OpType::Ceil
        )
    }

    /// Returns whether this operation changes the shape
    pub fn changes_shape(&self) -> bool {
        matches!(
            self,
            OpType::Conv2d { .. } | OpType::DepthwiseConv2d { .. } |
            OpType::ConvTranspose2d { .. } |
            OpType::MaxPool2d { .. } | OpType::AvgPool2d { .. } |
            OpType::AdaptiveAvgPool2d { .. } | OpType::AdaptiveMaxPool2d { .. } |
            OpType::GlobalAvgPool2d |
            OpType::Reshape { .. } | OpType::Flatten { .. } |
            OpType::Transpose { .. } | OpType::Permute { .. } |
            OpType::Squeeze { .. } | OpType::Unsqueeze { .. } | OpType::View { .. } |
            OpType::ReduceSum { .. } | OpType::ReduceMean { .. } |
            OpType::ReduceMax { .. } | OpType::ReduceMin { .. } |
            OpType::ReduceProd { .. } | OpType::ReduceL1 { .. } | OpType::ReduceL2 { .. } |
            OpType::ArgMax { .. } | OpType::ArgMin { .. } |
            OpType::SumAll | OpType::MeanAll |
            OpType::Concat { .. } | OpType::Stack { .. } |
            OpType::Split { .. } | OpType::Chunk { .. } |
            OpType::Pad { .. } |
            OpType::UpsampleNearest2d { .. } | OpType::UpsampleBilinear2d { .. }
        )
    }

    /// Returns whether this operation can be fused with other operations
    pub fn is_fusable(&self) -> bool {
        matches!(
            self,
            OpType::ReLU | OpType::ReLU6 | OpType::Sigmoid | OpType::Tanh |
            OpType::GELU | OpType::SiLU | OpType::HardSwish |
            OpType::LeakyReLU { .. } | OpType::ELU { .. } |
            OpType::BatchNorm2d { .. }
        )
    }

    /// Returns the expected number of inputs for this operation
    pub fn expected_num_inputs(&self) -> usize {
        match self {
            OpType::Input | OpType::Output => 0,
            OpType::Linear { has_bias, .. } => if *has_bias { 2 } else { 1 },
            OpType::MatMul => 2,
            OpType::BatchMatMul => 2,
            OpType::Conv2d { has_bias, .. } => if *has_bias { 3 } else { 2 },
            OpType::DepthwiseConv2d { .. } => 2,
            OpType::ConvTranspose2d { has_bias, .. } => if *has_bias { 3 } else { 2 },
            OpType::Dropout { .. } => 1,
            OpType::BatchNorm2d { affine, .. } => if *affine { 5 } else { 3 }, // input, weight, bias, running_mean, running_var
            OpType::LayerNorm { elementwise_affine, .. } => if *elementwise_affine { 3 } else { 1 },
            OpType::InstanceNorm2d { affine, .. } => if *affine { 5 } else { 3 },
            OpType::GroupNorm { affine, .. } => if *affine { 5 } else { 3 },
            OpType::Concat { .. } | OpType::Stack { .. } | OpType::Min | OpType::Max => 2,
            OpType::Cast { .. } | OpType::Identity | OpType::Copy => 1,
            OpType::Gemm { .. } => 3, // A, B, C
            _ => 1, // Most unary operations
        }
    }
}

impl std::fmt::Display for OpType {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self.name())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_node_creation() {
        let node = Node::new(0, OpType::ReLU, vec![1]);
        assert_eq!(node.id, 0);
        assert_eq!(node.inputs.len(), 1);
        assert!(!node.is_output);
        assert!(!node.is_constant);
    }

    #[test]
    fn test_node_with_name() {
        let node = Node::with_name(1, OpType::Conv2d {
            kernel_size: (3, 3),
            stride: (1, 1),
            padding: (1, 1),
            dilation: (1, 1),
            groups: 1,
            has_bias: false,
        }, vec![2], "conv1".to_string());
        assert_eq!(node.name, Some("conv1".to_string()));
    }

    #[test]
    fn test_op_type_names() {
        assert_eq!(OpType::ReLU.name(), "ReLU");
        assert_eq!(OpType::Conv2d {
            kernel_size: (3, 3),
            stride: (1, 1),
            padding: (1, 1),
            dilation: (1, 1),
            groups: 1,
            has_bias: true,
        }.name(), "Conv2d");
    }

    #[test]
    fn test_is_elementwise() {
        assert!(OpType::Add.is_elementwise());
        assert!(OpType::Mul.is_elementwise());
        assert!(OpType::ReLU.is_elementwise());
        assert!(!OpType::Conv2d {
            kernel_size: (3, 3),
            stride: (1, 1),
            padding: (1, 1),
            dilation: (1, 1),
            groups: 1,
            has_bias: false,
        }.is_elementwise());
    }

    #[test]
    fn test_changes_shape() {
        assert!(OpType::Reshape { shape: vec![1, -1] }.changes_shape());
        assert!(OpType::Conv2d {
            kernel_size: (3, 3),
            stride: (1, 1),
            padding: (1, 1),
            dilation: (1, 1),
            groups: 1,
            has_bias: false,
        }.changes_shape());
        assert!(!OpType::ReLU.changes_shape());
        assert!(!OpType::Add.changes_shape());
    }

    #[test]
    fn test_is_fusable() {
        assert!(OpType::ReLU.is_fusable());
        assert!(OpType::BatchNorm2d {
            eps: 1e-5,
            momentum: 0.1,
            affine: true,
        }.is_fusable());
        assert!(!OpType::Add.is_fusable());
        assert!(!OpType::MatMul.is_fusable());
    }

    #[test]
    fn test_expected_num_inputs() {
        assert_eq!(OpType::Input.expected_num_inputs(), 0);
        assert_eq!(OpType::ReLU.expected_num_inputs(), 1);
        assert_eq!(OpType::Add.expected_num_inputs(), 2);
        assert_eq!(OpType::MatMul.expected_num_inputs(), 2);
        assert_eq!(OpType::Linear { out_features: 10, has_bias: true }.expected_num_inputs(), 2);
        assert_eq!(OpType::Linear { out_features: 10, has_bias: false }.expected_num_inputs(), 1);
    }

    #[test]
    fn test_tensor_info() {
        let info = TensorInfo::new(vec![1, 3, 224, 224], DType::F32);
        assert_eq!(info.shape, vec![1, 3, 224, 224]);
        assert_eq!(info.dtype, DType::F32);
        assert!(info.name.is_none());

        let named = TensorInfo::with_name(vec![10], DType::I32, "output".to_string());
        assert_eq!(named.name, Some("output".to_string()));
    }

    #[test]
    fn test_node_description() {
        let node = Node::with_name(
            0,
            OpType::ReLU,
            vec![1],
            "relu1".to_string()
        );
        let desc = node.description();
        assert!(desc.contains("relu1"));
        assert!(desc.contains("ReLU"));
        assert!(desc.contains("1 input(s)"));
    }
}
