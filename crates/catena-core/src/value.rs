//! Typed execution values and lossless numeric representations.
use serde::{Deserialize, Serialize};
use std::{fmt, str::FromStr};

/// Arbitrary-precision natural, stored as canonical decimal digits (never a float).
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(try_from = "String", into = "String")]
pub struct Natural(String);
impl FromStr for Natural {
    type Err = &'static str;
    fn from_str(s: &str) -> Result<Self, Self::Err> {
        if s.is_empty() || !s.bytes().all(|b| b.is_ascii_digit()) {
            return Err("invalid natural");
        }
        let digits = s.trim_start_matches('0');
        Ok(Self(if digits.is_empty() { "0" } else { digits }.into()))
    }
}
impl TryFrom<String> for Natural {
    type Error = &'static str;
    fn try_from(s: String) -> Result<Self, Self::Error> {
        s.parse()
    }
}
impl From<Natural> for String {
    fn from(n: Natural) -> String {
        n.0
    }
}
impl From<u64> for Natural {
    fn from(n: u64) -> Self {
        Self(n.to_string())
    }
}
impl fmt::Display for Natural {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.0.fmt(f)
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Grid {
    pub block_count: Natural,
    pub threads_per_block: Natural,
}
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Mem {
    pub memory: String,
    pub byte_length: Natural,
}

/// Floating-point variants carry raw bits, preserving NaN payloads and signed zero.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(
    tag = "kind",
    content = "args",
    rename_all = "camelCase",
    deny_unknown_fields
)]
pub enum Value {
    Bool(bool),
    U16(u16),
    U32(u32),
    U8(u8),
    U64(u64),
    F32(u32),
    Bf16(u16),
    Shared(String),
    Grid(Grid),
    Mem(Mem),
}

/// Portable output identity excludes allocation names and native pointers.
/// Scalar must be an ABI scalar; backend validation rejects Mem/Grid/Shared.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(
    tag = "kind",
    content = "value",
    rename_all = "snake_case",
    deny_unknown_fields
)]
pub enum OutputValue {
    Scalar(Value),
    Buffer(Vec<u8>),
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(transparent)]
pub struct OutputData(pub Vec<OutputValue>);
