//! Node and Operation Definitions

use crate::DType;
use serde::{Deserialize, Serialize};

/// Unique identifier for a node in the graph
pub type NodeId = usize;

/// Represents a single operation node in the computation graph
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Node {
    pub id: NodeId,
    pub op_type: OpType,
    pub inputs: Vec<NodeId>,
    pub outputs: Vec<TensorInfo>,
    pub name: Option<String>,
    pub is_output: bool,
    pub is_constant: bool,
}

impl Node {
    pub fn new(id: NodeId, op_type: OpType, inputs: Vec<NodeId>) -> Self {
        Self {
            id,
            op_type,
            inputs,
            outputs: Vec::new(),
            name: None,
            is_output: false,
            is_constant: false,
        }
    }

    pub fn with_name(id: NodeId, op_type: OpType, inputs: Vec<NodeId>, name: String) -> Self {
        let mut n = Self::new(id, op_type, inputs);
        n.name = Some(name);
        n
    }

    pub fn set_output(&mut self, v: bool) { self.is_output = v; }
    pub fn set_constant(&mut self, v: bool) { self.is_constant = v; }
    pub fn num_inputs(&self) -> usize { self.inputs.len() }
    pub fn num_outputs(&self) -> usize { self.outputs.len() }

    pub fn description(&self) -> String {
        let name_str = self.name.as_deref().unwrap_or("unnamed");
        let input_str = if self.inputs.is_empty() { "no inputs".to_string() } else { format!("{} input(s)", self.inputs.len()) };
        format!("Node(id={}, name={}, op={}, {})", self.id, name_str, self.op_type, input_str)
    }
}

/// Metadata about a tensor output/input
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TensorInfo {
    pub name: Option<String>,
    /// -1 means dynamic dimension
    pub shape: Vec<isize>,
    pub dtype: DType,
}

impl TensorInfo {
    pub fn new(shape: Vec<isize>, dtype: DType) -> Self {
        Self { name: None, shape, dtype }
    }

    pub fn with_name(shape: Vec<isize>, dtype: DType, name: String) -> Self {
        Self { name: Some(name), shape, dtype }
    }
}

/// All supported operations
#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum OpType {
    // Input/Output
    Input,
    Output,

    // Linear algebra
    Linear { out_features: usize, has_bias: bool },
    MatMul,
    BatchMatMul,
    Gemm { alpha: f32, beta: f32, trans_a: bool, trans_b: bool },

    // Convolution
    Conv2d { kernel_size: (usize, usize), stride: (usize, usize), padding: (usize, usize), dilation: (usize, usize), groups: usize, has_bias: bool },
    DepthwiseConv2d { kernel_size: (usize, usize), stride: (usize, usize), padding: (usize, usize), dilation: (usize, usize), depth_multiplier: usize },
    ConvTranspose2d { kernel_size: (usize, usize), stride: (usize, usize), padding: (usize, usize), output_padding: (usize, usize), dilation: (usize, usize), groups: usize, has_bias: bool },

    // Activations
    ReLU,
    ReLU6,
    Sigmoid,
    Tanh,
    GELU,
    SiLU,
    HardSwish,
    LeakyReLU { alpha: f32 },
    ELU { alpha: f32 },
    Softplus,

    // Pooling
    MaxPool2d { kernel_size: (usize, usize), stride: (usize, usize), padding: (usize, usize), dilation: (usize, usize), ceil_mode: bool },
    AvgPool2d { kernel_size: (usize, usize), stride: (usize, usize), padding: (usize, usize), ceil_mode: bool, count_include_pad: bool },
    AdaptiveAvgPool2d { output_size: (usize, usize) },
    AdaptiveMaxPool2d { output_size: (usize, usize) },
    GlobalAvgPool2d,

    // Normalization
    BatchNorm2d { eps: f32, momentum: f32, affine: bool },
    LayerNorm { normalized_shape: Vec<usize>, eps: f32, elementwise_affine: bool },
    InstanceNorm2d { eps: f32, momentum: f32, affine: bool },
    GroupNorm { num_groups: usize, num_channels: usize, eps: f32, affine: bool },

    // Reshape
    Reshape { shape: Vec<isize> },
    Flatten { start_dim: usize, end_dim: usize },
    Transpose { dim0: usize, dim1: usize },
    Permute { dims: Vec<usize> },
    Squeeze { dim: Option<usize> },
    Unsqueeze { dim: usize },
    View { shape: Vec<isize> },

    // Element-wise binary
    Add, Sub, Mul, Div, Pow,
    Min, Max,
    Less, Greater, LessEqual, GreaterEqual, Equal, NotEqual,

    // Unary
    Abs, Neg, Square, Sqrt, Reciprocal,
    Log, Exp, Log10, Log2,
    Round, Floor, Ceil,
    Clip { min: f32, max: f32 },

    // Reduction
    ReduceSum { dims: Vec<usize>, keepdim: bool },
    ReduceMean { dims: Vec<usize>, keepdim: bool },
    ReduceMax { dims: Vec<usize>, keepdim: bool },
    ReduceMin { dims: Vec<usize>, keepdim: bool },
    ReduceProd { dims: Vec<usize>, keepdim: bool },
    ArgMax { dim: usize, keepdim: bool },
    ArgMin { dim: usize, keepdim: bool },
    SumAll,
    MeanAll,

    // Concat / split
    Concat { dim: usize },
    Stack { dim: usize },
    Split { dim: usize, sections: Vec<usize> },

    // Softmax
    Softmax { dim: isize },
    LogSoftmax { dim: isize },

    // Other
    Dropout { p: f32 },
    Pad { padding: Vec<usize>, mode: PadMode, value: f32 },
    UpsampleNearest2d { scale_factor: (f32, f32) },
    UpsampleBilinear2d { scale_factor: (f32, f32), align_corners: bool },
    Cast { to: DType },
    Identity,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub enum PadMode { Constant, Reflect, Replicate, Circular }

impl OpType {
    pub fn name(&self) -> &'static str {
        match self {
            OpType::Input => "Input",
            OpType::Output => "Output",
            OpType::Linear { .. } => "Linear",
            OpType::MatMul => "MatMul",
            OpType::BatchMatMul => "BatchMatMul",
            OpType::Gemm { .. } => "Gemm",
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
            OpType::ArgMax { .. } => "ArgMax",
            OpType::ArgMin { .. } => "ArgMin",
            OpType::SumAll => "SumAll",
            OpType::MeanAll => "MeanAll",
            OpType::Concat { .. } => "Concat",
            OpType::Stack { .. } => "Stack",
            OpType::Split { .. } => "Split",
            OpType::Softmax { .. } => "Softmax",
            OpType::LogSoftmax { .. } => "LogSoftmax",
            OpType::Dropout { .. } => "Dropout",
            OpType::Pad { .. } => "Pad",
            OpType::UpsampleNearest2d { .. } => "UpsampleNearest2d",
            OpType::UpsampleBilinear2d { .. } => "UpsampleBilinear2d",
            OpType::Cast { .. } => "Cast",
            OpType::Identity => "Identity",
        }
    }

    pub fn is_elementwise(&self) -> bool {
        matches!(self,
            OpType::Add | OpType::Sub | OpType::Mul | OpType::Div |
            OpType::Abs | OpType::Neg | OpType::Square | OpType::Sqrt |
            OpType::Reciprocal | OpType::Log | OpType::Exp |
            OpType::ReLU | OpType::ReLU6 | OpType::Sigmoid | OpType::Tanh |
            OpType::GELU | OpType::SiLU | OpType::HardSwish
        )
    }

    pub fn is_fusable(&self) -> bool {
        matches!(self,
            OpType::ReLU | OpType::ReLU6 | OpType::BatchNorm2d { .. }
        )
    }
}

impl std::fmt::Display for OpType {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self.name())
    }
}
