//! Complete backend-owned execution state and persistence.
use crate::{Result, Structure};
use std::{any::Any, fmt, sync::Arc};

/// The structure must describe exactly the complete exported state. Export uses
/// the corresponding scalar/object/array JSON encoding, for persistence/import.
/// Both operations are read-only and must preserve every execution-relevant field.
pub trait ConfigurationData: Any + Send + Sync {
    fn as_any(&self) -> &dyn Any;
    fn export(&self) -> Result<Vec<u8>>;
    fn structure(&self) -> Result<Structure>;
}
#[derive(Clone)]
pub struct Configuration(Arc<dyn ConfigurationData>);
impl Configuration {
    /// For backend adapters; applications obtain configurations through execution/restore.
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
    /// Read-only tree owned by the backend. Nodes remain valid after this object is dropped.
    pub fn structure(&self) -> Result<Structure> {
        self.0.structure()
    }
}
impl fmt::Debug for Configuration {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("Configuration { .. }")
    }
}
