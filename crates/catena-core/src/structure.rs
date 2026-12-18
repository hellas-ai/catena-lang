//! Read-only structural inspection of backend-owned state.
use crate::Result;
use std::{fmt, sync::Arc};

/// Only scalar data crosses the structural interface; no language constructors.
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(untagged)]
pub enum Scalar {
    Null,
    Bool(bool),
    Number(serde_json::Number),
    Text(String),
}
/// Object fields include backend-defined constructor tags and named children.
/// Maps have unique stable keys; sequences have stable positional children.
#[derive(Clone, Debug)]
pub enum Node {
    Scalar(Scalar),
    Object(Vec<(String, Structure)>),
    Sequence(Vec<Structure>),
}
pub trait StructuralView: Send + Sync {
    fn node(&self) -> Result<Node>;
}
#[derive(Clone)]
pub struct Structure(Arc<dyn StructuralView>);
impl Structure {
    pub fn new(value: impl StructuralView + 'static) -> Self {
        Self(Arc::new(value))
    }
    pub fn node(&self) -> Result<Node> {
        self.0.node()
    }
}
impl fmt::Debug for Structure {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("Structure { .. }")
    }
}
