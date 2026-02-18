```path/to/blaze/crates/blaze-serialize/src/lib.rs//! Blaze Serialization Module
//!
//! This module handles saving and loading Blaze models to/from disk.
//! It uses a custom binary format (.blaze) with LZ4 compression
//! for efficient storage.

use std::collections::HashMap;
use std::fs::File;
use std::io::{self, BufReader, BufWriter, Read, Write};
use std::path::Path;

use bincode::{deserialize, serialize};
use lz4_flex::{compress_prepend_size, decompress_size_prepended};
use serde::{Deserialize, Serialize};

use blaze_core::{DType, Error as CoreError, Graph, NodeId, Tensor, TensorMeta};

/// Magic bytes for .blaze file format
pub const MAGIC_BYTES: &[u8; 4] = b"BLZE";

/// Current version of the .blaze format
pub const CURRENT_VERSION: u32 = 1;

/// Maximum supported version
pub const MAX_VERSION: u32 = 1;

/// Serialization format version
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum FormatVersion {
    /// Version 1 - Initial format
    V1 = 1,
}

impl FormatVersion {
    /// Returns the version number
    pub fn version(&self) -> u32 {
        match self {
            FormatVersion::V1 => 1,
        }
    }
}

/// Serialized graph metadata
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GraphMetadata {
    /// Graph name
    pub name: String,
    /// Number of nodes
    pub num_nodes: usize,
    /// Number of inputs
    pub num_inputs: usize,
    /// Number of outputs
    pub num_outputs: usize,
    /// Number of constant tensors
    pub num_constants: usize,
}

/// Serialized node data
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SerializedNode {
    /// Node ID
    pub id: NodeId,
    /// Operation type as string
    pub op_type: String,
    /// Input node IDs
    pub inputs: Vec<NodeId>,
    /// Output tensor shapes (as vectors of isize to support -1 for dynamic dimensions)
    pub output_shapes: Vec<Vec<isize>>,
    /// Output tensor data types
    pub output_dtypes: Vec<String>,
    /// Node name (optional)
    pub name: Option<String>,
    /// Whether this is an output node
    pub is_output: bool,
    /// Whether this is a constant node
    pub is_constant: bool,
    /// Node-specific attributes (key-value pairs)
    pub attrs: HashMap<String, serde_json::Value>,
}

/// Serialized tensor data
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SerializedTensor {
    /// Tensor name (optional)
    pub name: Option<String>,
    /// Shape
    pub shape: Vec<usize>,
    /// Data type
    pub dtype: String,
    /// Whether the data is compressed
    pub compressed: bool,
    /// Raw tensor data (may be compressed)
    #[serde(with = "serde_bytes")]
    pub data: Vec<u8>,
}

/// Complete serialized model
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SerializedModel {
    /// Format version
    pub version: FormatVersion,
    /// Graph metadata
    pub metadata: GraphMetadata,
    /// All nodes in the graph
    pub nodes: Vec<SerializedNode>,
    /// Input node IDs
    pub inputs: Vec<NodeId>,
    /// Output node IDs
    pub outputs: Vec<NodeId>,
    /// Constant tensors keyed by node ID
    pub constants: HashMap<String, SerializedTensor>,
}

/// Blaze file header
#[derive(Debug, Clone, Serialize, Deserialize)]
struct FileHeader {
    magic: [u8; 4],
    version: u32,
}

/// Blaze file content
#[derive(Debug, Clone, Serialize, Deserialize)]
struct FileContent {
    version: FormatVersion,
    graph_json_len: u32,
    graph_json: String,
    num_weights: u32,
    weights: Vec<WeightEntry>,
}

/// Weight entry in file
#[derive(Debug, Clone, Serialize, Deserialize)]
struct WeightEntry {
    name_len: u32,
    name: String,
    dtype_str: String,
    ndim: u8,
    shape: Vec<usize>,
    data_len: u32,
    compressed: bool,
    #[serde(with = "serde_bytes")]
    data: Vec<u8>,
}

/// Serialization errors
#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("IO error: {0}")]
    Io(#[from] io::Error),

    #[error("Serialization error: {0}")]
    Serialization(String),

    #[error("Deserialization error: {0}")]
    Deserialization(String),

    #[error("Invalid magic bytes: expected {expected:?}, got {actual:?}")]
    InvalidMagic { expected: [u8; 4], actual: [u8; 4] },

    #[error("Unsupported version: {version} (max supported: {max})")]
    UnsupportedVersion { version: u32, max: u32 },

    #[error("Data type conversion error: {0}")]
    DataTypeConversion(String),

    #[error("Core error: {0}")]
    Core(#[from] CoreError),

    #[error("JSON error: {0}")]
    Json(String),

    #[error("Compression error: {0}")]
    Compression(String),

    #[error("Decompression error: {0}")]
    Decompression(String),
}

/// Blaze file writer
pub struct BlazeWriter {
    file: BufWriter<File>,
    compress_weights: bool,
}

impl BlazeWriter {
    /// Creates a new Blaze writer for the given path
    pub fn new<P: AsRef<Path>>(path: P, compress_weights: bool) -> Result<Self, Error> {
        let file = File::create(path)?;
        Ok(Self {
            file: BufWriter::new(file),
            compress_weights,
        })
    }

    /// Writes a model to the file
    pub fn write_model(&mut self, graph: &Graph) -> Result<(), Error> {
        // Write file header
        let header = FileHeader {
            magic: *MAGIC_BYTES,
            version: CURRENT_VERSION,
        };
        let header_bytes = serialize(&header)
            .map_err(|e| Error::Serialization(format!("Failed to serialize header: {}", e)))?;
        self.file.write_all(&header_bytes)?;

        // Serialize graph to JSON
        let serialized_graph = Self::serialize_graph(graph)?;
        let graph_json = serde_json::to_string(&serialized_graph)
            .map_err(|e| Error::Json(format!("Failed to convert graph to JSON: {}", e)))?;

        let graph_json_bytes = graph_json.as_bytes();
        let graph_json_len = graph_json_bytes.len() as u32;

        // Write graph JSON length
        self.file.write_all(&graph_json_len.to_le_bytes())?;

        // Write graph JSON
        self.file.write_all(graph_json_bytes)?;

        // Write number of weights
        let num_weights = graph.constants.len() as u32;
        self.file.write_all(&num_weights.to_le_bytes())?;

        // Write each weight
        for (node_id, tensor) in &graph.constants {
            self.write_weight(node_id.to_string(), tensor)?;
        }

        // Flush to ensure everything is written
        self.file.flush()?;

        Ok(())
    }

    /// Serializes a graph to a serializable format
    fn serialize_graph(graph: &Graph) -> Result<SerializedModel, Error> {
        let mut nodes = Vec::new();
        let mut constants = HashMap::new();

        // Convert nodes
        for node in &graph.nodes {
            let serialized_node = SerializedNode {
                id: node.id,
                op_type: format!("{:?}", node.op_type),
                inputs: node.inputs.clone(),
                output_shapes: node.outputs.iter().map(|t| {
                    t.shape.iter().map(|&d| d as isize).collect()
                }).collect(),
                output_dtypes: node.outputs.iter().map(|t| t.dtype.to_string()).collect(),
                name: node.name.clone(),
                is_output: node.is_output,
                is_constant: node.is_constant,
                attrs: Self::extract_node_attrs(node),
            };
            nodes.push(serialized_node);
        }

        // Convert constants
        for (node_id, tensor) in &graph.constants {
            let serialized_tensor = SerializedTensor {
                name: tensor.name().map(|s| s.to_string()),
                shape: tensor.shape().to_vec(),
                dtype: tensor.dtype().to_string(),
                compressed: false, // Will be handled during write
                data: Vec::new(), // Will be handled during write
            };
            constants.insert(node_id.to_string(), serialized_tensor);
        }

        let metadata = GraphMetadata {
            name: graph.name.clone(),
            num_nodes: graph.num_nodes(),
            num_inputs: graph.num_inputs(),
            num_outputs: graph.num_outputs(),
            num_constants: graph.constants.len(),
        };

        Ok(SerializedModel {
            version: FormatVersion::V1,
            metadata,
            nodes,
            inputs: graph.inputs.clone(),
            outputs: graph.outputs.clone(),
            constants,
        })
    }

    /// Extracts attributes from a node
    fn extract_node_attrs(_node: &blaze_core::Node) -> HashMap<String, serde_json::Value> {
        // In a full implementation, this would extract operation-specific attributes
        HashMap::new()
    }

    /// Writes a single weight tensor
    fn write_weight(&mut self, name: String, tensor: &Tensor) -> Result<(), Error> {
        // Write name length and name
        let name_bytes = name.as_bytes();
        let name_len = name_bytes.len() as u32;
        self.file.write_all(&name_len.to_le_bytes())?;
        self.file.write_all(name_bytes)?;

        // Write dtype
        let dtype_str = tensor.dtype().to_string();
        let dtype_bytes = dtype_str.as_bytes();
        self.file.write_all(&(dtype_bytes.len() as u8).to_le_bytes())?;
        self.file.write_all(dtype_bytes)?;

        // Write shape
        let ndim = tensor.shape().len() as u8;
        self.file.write_all(&ndim.to_le_bytes())?;
        for &dim in tensor.shape() {
            self.file.write_all(&(dim as u32).to_le_bytes())?;
        }

        // Get data
        let data = tensor.to_raw_bytes();

        // Optionally compress
        let (compressed, final_data) = if self.compress_weights && data.len() > 1024 {
            let compressed_data = compress_prepend_size(&data)
                .map_err(|e| Error::Compression(format!("Failed to compress weight: {}", e)))?;
            (true, compressed_data)
        } else {
            (false, data)
        };

        // Write data length and data
        let data_len = final_data.len() as u32;
        self.file.write_all(&data_len.to_le_bytes())?;
        self.file.write_all(&(compressed as u8).to_le_bytes())?;
        self.file.write_all(&final_data)?;

        Ok(())
    }
}

/// Blaze file reader
pub struct BlazeReader {
    file: BufReader<File>,
}

impl BlazeReader {
    /// Opens a .blaze file for reading
    pub fn open<P: AsRef<Path>>(path: P) -> Result<Self, Error> {
        let file = File::open(path)?;
        Ok(Self {
            file: BufReader::new(file),
        })
    }

    /// Reads a model from the file
    pub fn read_model(&mut self) -> Result<Graph, Error> {
        // Read and validate header
        let header = self.read_header()?;

        // Read graph JSON
        let graph = self.read_graph()?;

        // Read weights
        let constants = self.read_weights()?;

        // Combine into final graph
        let mut final_graph = graph;
        for (node_id, tensor) in constants {
            let node_id: NodeId = node_id.parse()
                .map_err(|e| Error::Deserialization(format!("Invalid node ID: {}", e)))?;
            final_graph.add_constant(node_id, tensor);
        }

        // Validate the graph
        final_graph.validate()?;

        Ok(final_graph)
    }

    /// Reads the file header
    fn read_header(&mut self) -> Result<FileHeader, Error> {
        let mut header_bytes = [0u8; std::mem::size_of::<FileHeader>()];
        self.file.read_exact(&mut header_bytes)?;

        let header: FileHeader = deserialize(&header_bytes)
            .map_err(|e| Error::Deserialization(format!("Failed to deserialize header: {}", e)))?;

        // Validate magic bytes
        if header.magic != *MAGIC_BYTES {
            return Err(Error::InvalidMagic {
                expected: *MAGIC_BYTES,
                actual: header.magic,
            });
        }

        // Validate version
        if header.version > MAX_VERSION {
            return Err(Error::UnsupportedVersion {
                version: header.version,
                max: MAX_VERSION,
            });
        }

        Ok(header)
    }

    /// Reads the graph structure
    fn read_graph(&mut self) -> Result<Graph, Error> {
        // Read graph JSON length
        let mut len_bytes = [0u8; 4];
        self.file.read_exact(&mut len_bytes)?;
        let graph_json_len = u32::from_le_bytes(len_bytes) as usize;

        // Read graph JSON
        let mut graph_json_bytes = vec![0u8; graph_json_len];
        self.file.read_exact(&mut graph_json_bytes)?;
        let graph_json = String::from_utf8(graph_json_bytes)
            .map_err(|e| Error::Deserialization(format!("Invalid UTF-8 in graph JSON: {}", e)))?;

        // Deserialize graph
        let serialized: SerializedModel = serde_json::from_str(&graph_json)
            .map_err(|e| Error::Json(format!("Failed to parse graph JSON: {}", e)))?;

        // Convert to Graph
        Self::deserialize_graph(serialized)
    }

    /// Deserializes a graph from the serializable format
    fn deserialize_graph(serialized: SerializedModel) -> Result<Graph, Error> {
        use blaze_core::GraphBuilder;
        use blaze_core::NodeId;
        use blaze_core::Node;

        let mut builder = GraphBuilder::new(&serialized.metadata.name);

        // Create nodes
        for serialized_node in &serialized.nodes {
            let node = Node {
                id: serialized_node.id,
                op_type: Self::parse_op_type(&serialized_node.op_type)?,
                inputs: serialized_node.inputs.clone(),
                outputs: Vec::new(), // Will be filled during type inference
                name: serialized_node.name.clone(),
                is_output: serialized_node.is_output,
                is_constant: serialized_node.is_constant,
            };

            builder.add_node(node)?;
        }

        // Mark inputs and outputs
        for &input_id in &serialized.inputs {
            builder.add_input(input_id)?;
        }
        for &output_id in &serialized.outputs {
            builder.set_output(output_id)?;
        }

        // Build graph
        builder.build().map_err(Error::Core)
    }

    /// Parses operation type from string
    fn parse_op_type(s: &str) -> Result<blaze_core::OpType, Error> {
        // This is a simplified version - in production, you'd have a comprehensive mapping
        match s {
            "ReLU" => Ok(blaze_core::OpType::ReLU),
            "Sigmoid" => Ok(blaze_core::OpType::Sigmoid),
            "Tanh" => Ok(blaze_core::OpType::Tanh),
            "GELU" => Ok(blaze_core::OpType::GELU),
            "Add" => Ok(blaze_core::OpType::Add),
            "Sub" => Ok(blaze_core::OpType::Sub),
            "Mul" => Ok(blaze_core::OpType::Mul),
            "Div" => Ok(blaze_core::OpType::Div),
            "MatMul" => Ok(blaze_core::OpType::MatMul),
            "Conv2d" => Ok(blaze_core::OpType::Conv2d {
                kernel_size: (3, 3),
                stride: (1, 1),
                padding: (0, 0),
                dilation: (1, 1),
                groups: 1,
                has_bias: false,
            }),
            "Linear" => Ok(blaze_core::OpType::Linear {
                out_features: 0,
                has_bias: false,
            }),
            "Reshape" => Ok(blaze_core::OpType::Reshape {
                shape: vec![],
            }),
            "Flatten" => Ok(blaze_core::OpType::Flatten {
                start_dim: 1,
                end_dim: usize::MAX,
            }),
            "ReduceSum" => Ok(blaze_core::OpType::ReduceSum {
                dims: vec![],
                keepdim: false,
            }),
            "ReduceMean" => Ok(blaze_core::OpType::ReduceMean {
                dims: vec![],
                keepdim: false,
            }),
            _ => Err(Error::Deserialization(format!("Unknown operation type: {}", s))),
        }
    }

    /// Reads weight tensors
    fn read_weights(&mut self) -> Result<HashMap<String, Tensor>, Error> {
        let mut constants = HashMap::new();

        // Read number of weights
        let mut num_weights_bytes = [0u8; 4];
        self.file.read_exact(&mut num_weights_bytes)?;
        let num_weights = u32::from_le_bytes(num_weights_bytes) as usize;

        for _ in 0..num_weights {
            let (name, tensor) = self.read_weight()?;
            constants.insert(name, tensor);
        }

        Ok(constants)
    }

    /// Reads a single weight tensor
    fn read_weight(&mut self) -> Result<(String, Tensor), Error> {
        // Read name
        let mut name_len_bytes = [0u8; 4];
        self.file.read_exact(&mut name_len_bytes)?;
        let name_len = u32::from_le_bytes(name_len_bytes) as usize;

        let mut name_bytes = vec![0u8; name_len];
        self.file.read_exact(&mut name_bytes)?;
        let name = String::from_utf8(name_bytes)
            .map_err(|e| Error::Deserialization(format!("Invalid UTF-8 in weight name: {}", e)))?;

        // Read dtype
        let mut dtype_len_bytes = [0u8; 1];
        self.file.read_exact(&mut dtype_len_bytes)?;
        let dtype_len = dtype_len_bytes[0] as usize;

        let mut dtype_bytes = vec![0u8; dtype_len];
        self.file.read_exact(&mut dtype_bytes)?;
        let dtype_str = String::from_utf8(dtype_bytes)
            .map_err(|e| Error::Deserialization(format!("Invalid UTF-8 in dtype: {}", e)))?;
        let dtype = DType::from_str(&dtype_str)
            .ok_or_else(|| Error::DataTypeConversion(format!("Unknown dtype: {}", dtype_str)))?;

        // Read shape
        let mut ndim_bytes = [0u8; 1];
        self.file.read_exact(&mut ndim_bytes)?;
        let ndim = ndim_bytes[0] as usize;

        let mut shape = Vec::with_capacity(ndim);
        for _ in 0..ndim {
            let mut dim_bytes = [0u8; 4];
            self.file.read_exact(&mut dim_bytes)?;
            let dim = u32::from_le_bytes(dim_bytes) as usize;
            shape.push(dim);
        }

        // Read data length and compression flag
        let mut data_len_bytes = [0u8; 4];
        self.file.read_exact(&mut data_len_bytes)?;
        let data_len = u32::from_le_bytes(data_len_bytes) as usize;

        let mut compressed_bytes = [0u8; 1];
        self.file.read_exact(&mut compressed_bytes)?;
        let compressed = compressed_bytes[0] != 0;

        // Read data
        let mut data_bytes = vec![0u8; data_len];
        self.file.read_exact(&mut data_bytes)?;

        // Decompress if needed
        let final_data = if compressed {
            decompress_size_prepended(&data_bytes)
                .map_err(|e| Error::Decompression(format!("Failed to decompress weight: {}", e)))?
        } else {
            data_bytes
        };

        // Create tensor
        let tensor = Tensor::from_raw_bytes(shape, dtype, &final_data)
            .map_err(Error::Core)?;

        Ok((name, tensor))
    }
}

/// Helper function to save a model to a file
pub fn save_model<P: AsRef<Path>>(
    graph: &Graph,
    path: P,
    compress_weights: bool,
) -> Result<(), Error> {
    let mut writer = BlazeWriter::new(path, compress_weights)?;
    writer.write_model(graph)?;
    Ok(())
}

/// Helper function to load a model from a file
pub fn load_model<P: AsRef<Path>>(path: P) -> Result<Graph, Error> {
    let mut reader = BlazeReader::open(path)?;
    reader.read_model()
}

/// Helper module for serde_bytes
mod serde_bytes {
    use serde::{Deserialize, Deserializer, Serializer};
    use std::io::Read;

    pub fn serialize<S, T>(value: &T, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
        T: AsRef<[u8]>,
    {
        serializer.serialize_bytes(value.as_ref())
    }

    pub fn deserialize<'de, D, T>(deserializer: D) -> Result<Vec<u8>, D::Error>
    where
        D: Deserializer<'de>,
        T: serde::de::Visitor<'de>,
    {
        struct VecBytesVisitor;

        impl<'de> serde::de::Visitor<'de> for VecBytesVisitor {
            type Value = Vec<u8>;

            fn expecting(&self, formatter: &mut std::fmt::Formatter) -> std::fmt::Result {
                formatter.write_str("a byte array")
            }

            fn visit_seq<A>(self, mut seq: A) -> Result<Self::Value, A::Error>
            where
                A: serde::de::SeqAccess<'de>,
            {
                let mut bytes = Vec::new();
                while let Some(byte) = seq.next_element()? {
                    bytes.push(byte);
                }
                Ok(bytes)
            }

            fn visit_bytes<E>(self, v: &[u8]) -> Result<Self::Value, E>
            where
                E: serde::de::Error,
            {
                Ok(v.to_vec())
            }
        }

        deserializer.deserialize_bytes(VecBytesVisitor)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use blaze_core::{GraphBuilder, Node, OpType, TensorMeta};
    use tempfile::NamedTempFile;

    #[test]
    fn test_magic_bytes() {
        assert_eq!(MAGIC_BYTES, b"BLZE");
        assert_eq!(CURRENT_VERSION, 1);
    }

    #[test]
    fn test_save_load_simple_graph() {
        // Create a simple graph
        let mut builder = GraphBuilder::new("test_graph");

        // Add input node
        let input_id = builder.add_node(
            Node::new(0, OpType::Input, vec![]),
            Some("input".to_string()),
        ).unwrap();
        builder.add_input(input_id).unwrap();

        // Add ReLU node
        let relu_id = builder.add_node(
            Node::new(1, OpType::ReLU, vec![input_id]),
            Some("relu".to_string()),
        ).unwrap();

        // Add output node
        builder.set_output(relu_id).unwrap();

        let graph = builder.build().unwrap();

        // Save to temp file
        let temp_file = NamedTempFile::new().unwrap();
        let path = temp_file.path();
        save_model(&graph, &path, false).unwrap();

        // Load back
        let loaded_graph = load_model(&path).unwrap();

        // Verify
        assert_eq!(loaded_graph.name, "test_graph");
        assert_eq!(loaded_graph.num_nodes(), 2);
        assert_eq!(loaded_graph.num_inputs(), 1);
        assert_eq!(loaded_graph.num_outputs(), 1);
    }

    #[test]
    fn test_save_load_with_constants() {
        use blaze_core::{DType, TensorMeta};

        // Create a graph with constant tensors
        let mut builder = GraphBuilder::new("test_with_constants");

        let input_id = builder.add_node(
            Node::new(0, OpType::Input, vec![]),
            Some("input".to_string()),
        ).unwrap();
        builder.add_input(input_id).unwrap();

        // Add constant weight
        let weight = Tensor::zeros(vec![10, 20], DType::F32).unwrap();
        let weight_id = builder.add_node(
            Node::new(1, OpType::Input, vec![]),
            Some("weight".to_string()),
        ).unwrap();
        builder.graph_mut().add_constant(weight_id, weight);

        let linear_id = builder.add_node(
            Node::new(2, OpType::Linear {
                out_features: 10,
                has_bias: false,
            }, vec![input_id, weight_id]),
            Some("linear".to_string()),
        ).unwrap();

        builder.set_output(linear_id).unwrap();

        let graph = builder.build().unwrap();

        // Save and load
        let temp_file = NamedTempFile::new().unwrap();
        let path = temp_file.path();
        save_model(&graph, &path, true).unwrap();
        let loaded_graph = load_model(&path).unwrap();

        // Verify constants
        assert_eq!(loaded_graph.constants.len(), 1);
        assert!(loaded_graph.get_constant(weight_id).is_some());
    }

    #[test]
    fn test_invalid_magic_bytes() {
        use std::io::Write;

        let temp_file = NamedTempFile::new().unwrap();
        let path = temp_file.path();

        // Write invalid file
        let mut file = File::create(&path).unwrap();
        file.write_all(b"INVALID").unwrap();
        file.flush().unwrap();

        // Try to load - should fail
        let result = load_model(&path);
        assert!(matches!(result, Err(Error::InvalidMagic { .. })));
    }

    #[test]
    fn test_serialized_node() {
        let node = SerializedNode {
            id: 0,
            op_type: "ReLU".to_string(),
            inputs: vec![],
            output_shapes: vec![vec![1, 10]],
            output_dtypes: vec!["f32".to_string()],
            name: Some("relu".to_string()),
            is_output: false,
            is_constant: false,
            attrs: HashMap::new(),
        };

        let json = serde_json::to_string(&node).unwrap();
        let deserialized: SerializedNode = serde_json::from_str(&json).unwrap();

        assert_eq!(deserialized.id, node.id);
        assert_eq!(deserialized.op_type, node.op_type);
        assert_eq!(deserialized.name, node.name);
    }

    #[test]
    fn test_serialized_tensor() {
        let tensor = SerializedTensor {
            name: Some("weight".to_string()),
            shape: vec![10, 20],
            dtype: "f32".to_string(),
            compressed: false,
            data: vec![1, 2, 3, 4],
        };

        let json = serde_json::to_string(&tensor).unwrap();
        let deserialized: SerializedTensor = serde_json::from_str(&json).unwrap();

        assert_eq!(deserialized.shape, tensor.shape);
        assert_eq!(deserialized.dtype, tensor.dtype);
        assert_eq!(deserialized.name, tensor.name);
    }

    #[test]
    fn test_format_version() {
        let version = FormatVersion::V1;
        assert_eq!(version.version(), 1);
    }
}
