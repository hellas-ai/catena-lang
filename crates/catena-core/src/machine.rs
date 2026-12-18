//! Canonical execution of a backend-owned DSL program.
use crate::{Configuration, Heap, Program, Result, Value};

/// A program bound to deterministic execution rules; all mutable state is in `Configuration`.
/// Rejects incompatible program/backend bindings and uses the bound execution profile.
/// Construction certifies neither semantic refinement nor termination.
pub trait Machine {
    fn program(&self) -> &Program;

    /// Initialize with validated inputs; does not prove a certificate precondition.
    fn initialize(&self, inputs: &[Value], heap: &Heap) -> Result<Configuration>;

    /// Restore and validate state and bindings, without proving reachability.
    fn restore(&self, bytes: &[u8]) -> Result<Configuration>;

    /// Take one deterministic transition. Halted, faulted, or blocked states remain
    /// unchanged and report zero steps. Backend failures are errors, not transitions.
    fn step(&self, before: &Configuration) -> Result<ExecutionOutcome>;

    /// Take at most `max_steps` transitions; stop early only if none is available.
    /// Zero budget preserves the state. Budget exhaustion is not a semantic fault.
    fn advance(&self, before: &Configuration, max_steps: u64) -> Result<ExecutionOutcome>;

    /// Check exactly one transition, excluding stopped-state padding.
    /// Invalid bindings or unavailable state produce errors, not `false`.
    fn check_transition(&self, before: &Configuration, after: &Configuration) -> Result<bool>;
}

/// Executed transitions and resulting state. Inspect the configuration for status and output.
#[derive(Clone, Debug)]
pub struct ExecutionOutcome {
    pub configuration: Configuration,
    pub steps: u64,
}
