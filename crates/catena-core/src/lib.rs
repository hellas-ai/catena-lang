//! Backend-neutral program verification, code generation, and execution interfaces.
pub mod backend;
pub mod codegen;
pub mod configuration;
pub mod json;
pub mod machine;
pub mod memory;
pub mod program;
pub mod structure;
pub mod value;

pub use backend::{
    BackendRegistration, Capability, CoreBackend, CoreDescription, ExecutionProfile, VerifyRequest,
};
pub use codegen::GeneratedModule;
pub use configuration::{Configuration, ConfigurationData, ExecutionStatus};
pub use json::{parse_json, validate_json_depth};
pub use machine::{ExecutionOutcome, Machine};
pub use memory::{Address, Heap, MemorySpace};
pub use program::{Program, ProgramData, ProgramUse, VerifiedProgram};
pub use structure::{Node, Scalar, StructuralView, Structure};
pub use value::{Grid, Mem, Natural, OutputData, OutputValue, Value};

pub type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
/// Shared byte limit for exported content consumed or produced by adapters.
pub const MAX_EXPORT: u64 = 256 * 1024 * 1024;
