//! Backend services, identity, capabilities, and registration.
use crate::{GeneratedModule, Machine, Program, ProgramUse, Result, VerifiedProgram};
use serde::{Deserialize, Serialize};

pub struct VerifyRequest<'a> {
    pub content_bytes: &'a [u8],
    pub program_name: &'a str,
    pub certificate_name: &'a str,
}

/// Backend-owned DSL loading, certification, code generation, and machine binding.
pub trait CoreBackend {
    /// Check a Lean export and admit the named program, without certificate admission.
    fn load_program(&self, content_bytes: &[u8], program_name: &str) -> Result<Program>;
    /// Bind a program to this backend's canonical deterministic execution rules.
    /// Rejects incompatible programs; does not certify safety or reachability.
    fn machine(&self, program: ProgramUse<'_>) -> Result<Box<dyn Machine + '_>>;
    fn describe(&self) -> Result<CoreDescription>;
    /// Check proofs and admit the selected program/certificate under this backend's policy.
    fn verify(&self, request: VerifyRequest<'_>) -> Result<VerifiedProgram>;
    /// Generate native source and ABI metadata for the selected target.
    fn codegen(&self, program: ProgramUse<'_>, target: &str) -> Result<GeneratedModule>;
}
pub struct BackendRegistration {
    pub id: &'static str,
    pub create: fn() -> Result<Box<dyn CoreBackend>>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Capability {
    Verify,
    LoadProgram,
    Codegen,
    Initialize,
    Step,
    Advance,
    CheckTransition,
    ExecutionStatus,
    CanonicalStructure,
    ReturnedOutput,
    ValidateOutputShape,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExecutionProfile {
    pub scheduler: String,
    pub floating_point: String,
    pub target: String,
    pub os: String,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CoreDescription {
    pub implementation: String,
    pub build_sha256: String,
    pub trusted_environment_sha256: String,
    pub abi_version: u32,
    pub semantics_version: String,
    pub snapshot_version: u32,
    pub capabilities: Vec<Capability>,
    pub codegen_targets: Vec<String>,
    pub proof_checkers: Vec<String>,
    pub permitted_axioms: Vec<String>,
    pub always_exported_declarations: Vec<String>,
    pub execution_profile: ExecutionProfile,
}
