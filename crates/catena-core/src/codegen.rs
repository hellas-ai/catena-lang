//! Shared generated-code schema. JSON is only its transport representation.
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Dialect {
    Cuda,
    Hip,
}
impl Dialect {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Cuda => "cuda",
            Self::Hip => "hip",
        }
    }
}

/// Generated source and its native calling convention, consumed by the runtime.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GeneratedModule {
    pub schema_version: u32,
    pub dialect: Dialect,
    pub source: String,
    pub compiler_flags: Vec<String>,
    pub functions: Vec<GeneratedFunction>,
    pub memory_identities: BTreeMap<String, u64>,
}
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GeneratedFunction {
    pub source_name: String,
    pub symbol: String,
    pub inputs: Vec<Parameter>,
    pub outputs: Vec<ValueType>,
}
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Parameter {
    pub name: String,
    pub value_type: ValueType,
}
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ValueType {
    pub kind: String,
}
