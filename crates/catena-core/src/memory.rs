//! Execution memory addresses and byte heaps.
use crate::Natural;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MemorySpace {
    Global,
    Shared,
}
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Address {
    pub space: MemorySpace,
    pub memory: String,
    pub index: u64,
    pub block: Natural,
}
pub type Heap = BTreeMap<Address, u8>;
