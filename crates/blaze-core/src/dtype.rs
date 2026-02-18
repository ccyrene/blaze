```path/to/blaze/crates/blaze-core/src/dtype.rs//! Data Type Definitions
//!
//! This module defines the supported data types in Blaze, including various
//! floating-point and integer formats used in neural network computations.

use std::fmt;

/// Supported data types in Blaze
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
#[repr(u8)]
pub enum DType {
    /// 32-bit floating point
    F32 = 0,
    /// 16-bit floating point (half precision)
    F16 = 1,
    /// 16-bit brain floating point
    BF16 = 2,
    /// 64-bit floating point
    F64 = 3,
    /// 8-bit signed integer
    I8 = 4,
    /// 8-bit unsigned integer
    U8 = 5,
    /// 16-bit signed integer
    I16 = 6,
    /// 16-bit unsigned integer
    U16 = 7,
    /// 32-bit signed integer
    I32 = 8,
    /// 32-bit unsigned integer
    U32 = 9,
    /// 64-bit signed integer
    I64 = 10,
    /// 64-bit unsigned integer
    U64 = 11,
    /// Boolean
    Bool = 12,
}

impl DType {
    /// Returns the size in bytes for this data type
    #[inline]
    pub const fn size_in_bytes(self) -> usize {
        match self {
            DType::F32 | DType::I32 | DType::U32 => 4,
            DType::F16 | DType::BF16 | DType::I16 | DType::U16 => 2,
            DType::I8 | DType::U8 | DType::Bool => 1,
            DType::F64 | DType::I64 | DType::U64 => 8,
        }
    }

    /// Returns true if this is a floating-point type
    #[inline]
    pub const fn is_float(self) -> bool {
        matches!(self, DType::F16 | DType::BF16 | DType::F32 | DType::F64)
    }

    /// Returns true if this is an integer type
    #[inline]
    pub const fn is_int(self) -> bool {
        matches!(
            self,
            DType::I8 | DType::I16 | DType::I32 | DType::I64 |
            DType::U8 | DType::U16 | DType::U32 | DType::U64
        )
    }

    /// Returns true if this is a quantized type (typically 8-bit integers used for quantization)
    #[inline]
    pub const fn is_quantized(self) -> bool {
        matches!(self, DType::I8 | DType::U8)
    }

    /// Returns the name of this data type as a string
    pub fn name(self) -> &'static str {
        match self {
            DType::F32 => "f32",
            DType::F16 => "f16",
            DType::BF16 => "bf16",
            DType::F64 => "f64",
            DType::I8 => "i8",
            DType::U8 => "u8",
            DType::I16 => "i16",
            DType::U16 => "u16",
            DType::I32 => "i32",
            DType::U32 => "u32",
            DType::I64 => "i64",
            DType::U64 => "u64",
            DType::Bool => "bool",
        }
    }

    /// Creates a DType from its string representation
    pub fn from_str(s: &str) -> Option<Self> {
        match s.to_lowercase().as_str() {
            "f32" | "float32" => Some(DType::F32),
            "f16" | "float16" => Some(DType::F16),
            "bf16" | "bfloat16" => Some(DType::BF16),
            "f64" | "float64" => Some(DType::F64),
            "i8" | "int8" => Some(DType::I8),
            "u8" | "uint8" => Some(DType::U8),
            "i16" | "int16" => Some(DType::I16),
            "u16" | "uint16" => Some(DType::U16),
            "i32" | "int32" => Some(DType::I32),
            "u32" | "uint32" => Some(DType::U32),
            "i64" | "int64" => Some(DType::I64),
            "u64" | "uint64" => Some(DType::U64),
            "bool" | "boolean" => Some(DType::Bool),
            _ => None,
        }
    }

    /// Returns the corresponding numpy dtype string
    pub fn numpy_dtype(self) -> &'static str {
        match self {
            DType::F32 => "float32",
            DType::F16 => "float16",
            DType::BF16 => "bfloat16",
            DType::F64 => "float64",
            DType::I8 => "int8",
            DType::U8 => "uint8",
            DType::I16 => "int16",
            DType::U16 => "uint16",
            DType::I32 => "int32",
            DType::U32 => "uint32",
            DType::I64 => "int64",
            DType::U64 => "uint64",
            DType::Bool => "bool",
        }
    }

    /// Creates a DType from numpy dtype string
    pub fn from_numpy_dtype(s: &str) -> Option<Self> {
        match s {
            "float32" | "float" => Some(DType::F32),
            "float16" => Some(DType::F16),
            "bfloat16" => Some(DType::BF16),
            "float64" | "double" => Some(DType::F64),
            "int8" => Some(DType::I8),
            "uint8" => Some(DType::U8),
            "int16" => Some(DType::I16),
            "uint16" => Some(DType::U16),
            "int32" | "int" => Some(DType::I32),
            "uint32" => Some(DType::U32),
            "int64" => Some(DType::I64),
            "uint64" => Some(DType::U64),
            "bool" => Some(DType::Bool),
            _ => None,
        }
    }

    /// Returns the default compute precision for this type
    /// (e.g., BF16 often computes in F32)
    pub fn compute_dtype(self) -> DType {
        match self {
            DType::BF16 | DType::F16 => DType::F32, // Default to F32 for compute
            other => other,
        }
    }
}

impl fmt::Display for DType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.name())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_dtype_size() {
        assert_eq!(DType::F32.size_in_bytes(), 4);
        assert_eq!(DType::F16.size_in_bytes(), 2);
        assert_eq!(DType::I8.size_in_bytes(), 1);
        assert_eq!(DType::F64.size_in_bytes(), 8);
    }

    #[test]
    fn test_dtype_categories() {
        assert!(DType::F32.is_float());
        assert!(DType::I32.is_int());
        assert!(!DType::F32.is_int());
        assert!(!DType::I32.is_float());
    }

    #[test]
    fn test_dtype_parsing() {
        assert_eq!(DType::from_str("f32"), Some(DType::F32));
        assert_eq!(DType::from_str("INT8"), Some(DType::I8));
        assert_eq!(DType::from_str("invalid"), None);
    }

    #[test]
    fn test_quantized_types() {
        assert!(DType::I8.is_quantized());
        assert!(DType::U8.is_quantized());
        assert!(!DType::F32.is_quantized());
    }

    #[test]
    fn test_numpy_dtype() {
        assert_eq!(DType::F32.numpy_dtype(), "float32");
        assert_eq!(DType::I8.numpy_dtype(), "int8");
        assert_eq!(DType::from_numpy_dtype("float32"), Some(DType::F32));
    }
}
