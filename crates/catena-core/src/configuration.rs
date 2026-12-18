//! Complete backend-owned execution state and persistence.
use crate::{OutputData, Result, Structure};
use serde::{Deserialize, Serialize};
use std::{any::Any, fmt, sync::Arc};

/// Read-only access under the configuration's bound semantics.
/// Exported JSON and the canonical tree must describe the same complete state.
pub trait ConfigurationData: Any + Send + Sync {
    fn as_any(&self) -> &dyn Any;
    fn export(&self) -> Result<Vec<u8>>;
    fn execution_status(&self) -> Result<ExecutionStatus>;
    fn canonical_structure(&self) -> Result<Structure>;
    fn returned_output(&self) -> Result<Option<OutputData>>;
}
#[derive(Clone)]
pub struct Configuration(Arc<dyn ConfigurationData>);
impl Configuration {
    /// Backend constructor; applications use execution or restoration.
    pub fn new(value: impl ConfigurationData) -> Self {
        Self(Arc::new(value))
    }
    pub fn backend<T: ConfigurationData>(&self) -> Result<&T> {
        self.0
            .as_any()
            .downcast_ref()
            .ok_or_else(|| "configuration belongs to a different backend".into())
    }
    pub fn export(&self) -> Result<Vec<u8>> {
        self.0.export()
    }
    /// Classify without changing state; backend failures remain errors.
    pub fn execution_status(&self) -> Result<ExecutionStatus> {
        self.0.execution_status()
    }
    /// Canonical exported state, including program, backend, and execution-profile bindings.
    /// Equivalent states have identical trees, unique object keys, and ordered sequences.
    /// Nodes remain valid after this configuration is dropped.
    pub fn canonical_structure(&self) -> Result<Structure> {
        self.0.canonical_structure()
    }
    /// ABI return values with buffer contents, or `None` if no return occurred.
    /// Invalid return data and backend failures are errors.
    pub fn returned_output(&self) -> Result<Option<OutputData>> {
        self.0.returned_output()
    }
}
impl fmt::Debug for Configuration {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("Configuration { .. }")
    }
}

/// State status, independent of execution budgets.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ExecutionStatus {
    Running,
    Halted,
    Faulted,
    Blocked,
}
