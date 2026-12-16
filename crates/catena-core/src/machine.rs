//! Canonical execution of a backend-owned DSL program.
use crate::{Configuration, Heap, Program, Result, Value};
use serde::{Deserialize, Serialize};

/// An immutable binding of a DSL program to its canonical execution rules.
/// All evolving control, stores, memory, and scheduler state live in Configuration.
/// Implementations must reject configurations with incompatible program/backend
/// bindings and interpret the DSL using the bound execution profile.
///
/// One-step determinism does not require certification. Agreement with the DSL's
/// interleaving semantics and successful termination require separate validity
/// and refinement results; constructing a Machine does not establish them.
pub trait Machine {
    fn program(&self) -> &Program;

    /// Construct the initial configuration from the bound program and inputs.
    /// Validates input structure, but does not establish a certificate precondition.
    fn initialize(&self, inputs: &[Value], heap: &Heap) -> Result<Configuration>;

    /// Restore a complete state, validating structure and program/backend binding.
    /// This does not establish reachability from the initial configuration.
    fn restore(&self, bytes: &[u8]) -> Result<Configuration>;

    /// Perform exactly one canonical small transition, with at most one successor.
    /// Advanced reports one step. Halted, Faulted, or Blocked report zero steps
    /// and leave the configuration unchanged. Errors represent implementation or
    /// storage failures, not modeled transitions. No hidden execution state may
    /// affect the result: the same configuration has the same semantic outcome.
    fn step(&self, before: &Configuration) -> Result<StepOutcome>;

    /// Iterate the same transition relation up to max_steps times.
    /// Reaching the budget is an execution limit, not a semantic fault.
    fn advance(&self, before: &Configuration, max_steps: u64) -> Result<StepOutcome>;

    /// Check that after is the successor of exactly one canonical transition.
    /// Terminal/blocked identity pairs are not transitions. Invalid bindings or
    /// unavailable state are errors, distinct from a well-formed false claim.
    fn check_transition(&self, before: &Configuration, after: &Configuration) -> Result<bool>;
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StepStatus {
    Advanced,
    Halted,
    Faulted,
    Blocked,
    StepLimitReached,
}
#[derive(Clone, Debug)]
pub struct StepOutcome {
    pub configuration: Configuration,
    pub status: StepStatus,
    pub steps: u64,
    pub result: Option<Vec<Value>>,
}
