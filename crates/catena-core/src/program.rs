//! Backend-owned programs and explicit certificate admission choices.
use crate::{OutputData, Result};
use std::{any::Any, fmt, sync::Arc};

/// Backend representation; carries no certificate admission guarantee.
pub trait ProgramData: Any + Send + Sync {
    fn name(&self) -> &str;
    fn as_any(&self) -> &dyn Any;
    fn export(&self) -> Result<Vec<u8>>;
    fn validate_output_shape(&self, output: &OutputData) -> Result<()>;
}
/// Immutable program with shared ownership and no certificate admission guarantee.
#[derive(Clone)]
pub struct Program(Arc<dyn ProgramData>);
impl Program {
    /// Backend constructor; applications use `CoreBackend::load_program`.
    pub fn new(value: impl ProgramData) -> Self {
        Self(Arc::new(value))
    }
    /// Access the backend representation, rejecting a type mismatch.
    pub fn backend<T: ProgramData>(&self) -> Result<&T> {
        self.0
            .as_any()
            .downcast_ref()
            .ok_or_else(|| "program belongs to a different backend".into())
    }
    pub fn name(&self) -> &str {
        self.0.name()
    }
    /// Original Lean export bytes. Reload with `load_program(bytes, self.name())`.
    pub fn export(&self) -> Result<Vec<u8>> {
        self.0.export()
    }
    /// Check the output's ABI shape, not its execution correctness.
    pub fn validate_output_shape(&self, output: &OutputData) -> Result<()> {
        self.0.validate_output_shape(output)
    }
}
impl fmt::Debug for Program {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("Program { .. }")
    }
}
/// A certificate-admitted program and its receipt. Exporting loses admission status.
#[derive(Clone, Debug)]
pub struct VerifiedProgram {
    program: Program,
    receipt: serde_json::Value,
}
impl VerifiedProgram {
    /// Backend only: requires checking this exact program's certificate.
    /// A saved receipt alone is insufficient.
    pub fn from_backend_verification(program: Program, receipt: serde_json::Value) -> Self {
        Self { program, receipt }
    }
    pub fn program(&self) -> &Program {
        &self.program
    }
    pub fn receipt(&self) -> &serde_json::Value {
        &self.receipt
    }
}

/// Explicit certificate policy for execution and code generation; no default.
///
/// ```compile_fail
/// use catena_core::{CoreBackend, Program};
/// fn implicit(core: &dyn CoreBackend, program: &Program) {
///     core.machine(program);
/// }
/// ```
/// ```compile_fail
/// use catena_core::{CoreBackend, Program};
/// fn implicit(core: &dyn CoreBackend, program: &Program) {
///     core.codegen(program, "cuda");
/// }
/// ```
#[derive(Clone, Copy, Debug)]
pub enum ProgramUse<'a> {
    Verified(&'a VerifiedProgram),
    AllowUnverified(&'a Program),
}
impl<'a> ProgramUse<'a> {
    /// The program selected by the caller's certificate policy.
    pub fn program(self) -> &'a Program {
        match self {
            Self::Verified(p) => p.program(),
            Self::AllowUnverified(p) => p,
        }
    }
}
