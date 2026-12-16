//! Backend-owned programs and explicit certificate admission choices.
use crate::Result;
use std::{any::Any, fmt, sync::Arc};

/// Implementation contract for a program. Implementing this is not proof admission.
pub trait ProgramData: Any + Send + Sync {
    fn name(&self) -> &str;
    fn as_any(&self) -> &dyn Any;
    fn export(&self) -> Result<Vec<u8>>;
}
/// Immutable, backend-owned program without a certificate admission guarantee.
/// Clone shares ownership, not syntax copies.
#[derive(Clone)]
pub struct Program(Arc<dyn ProgramData>);
impl Program {
    /// For backend adapters; applications normally use CoreBackend::load_program.
    pub fn new(value: impl ProgramData) -> Self {
        Self(Arc::new(value))
    }
    /// Backend adapter access. A different implementation is rejected safely.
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
}
impl fmt::Debug for Program {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("Program { .. }")
    }
}
/// A program and the receipt of its certificate admission by a trusted backend.
/// Exporting the program does not persist this status; loading it yields `Program`.
#[derive(Clone, Debug)]
pub struct VerifiedProgram {
    program: Program,
    receipt: serde_json::Value,
}
impl VerifiedProgram {
    /// Trusted backend implementation boundary. Call only after checking the
    /// certificate for this exact program. A saved receipt is not evidence.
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

/// Mandatory choice at execution and code-generation boundaries.
/// There is deliberately no default or implicit conversion from `Program`.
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
    /// Backend adapter access after the caller has made the certification choice.
    pub fn program(self) -> &'a Program {
        match self {
            Self::Verified(p) => p.program(),
            Self::AllowUnverified(p) => p,
        }
    }
}
