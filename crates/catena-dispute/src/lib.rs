//! Reference-trace bisection and authenticated disputes, without transport or settlement.
pub mod arbiter;
pub mod bisection;
pub mod challenger;
mod commitment;
pub mod execution;
mod participant;
pub mod protocol;
pub mod provider;

pub use bisection::{Cursor, Expansion, Half};
pub use catena_core::{OutputData, OutputValue};
pub use commitment::Digest;
pub use execution::{AgreedLimits, Inputs, Job, LocalLimits, Program, Session};
pub use protocol::{Action, Agreement, Context, Outcome, SignedAgreement, SignedResult, State};

pub type Result<T> = std::result::Result<T, Error>;
#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("backend: {0}")]
    Backend(#[from] Box<dyn std::error::Error>),
    #[error("encoding: {0}")]
    Encoding(#[from] serde_json::Error),
    #[error("invalid or stale move")]
    InvalidMove,
    #[error("wrong computation or inputs")]
    BindingMismatch,
    #[error("opening does not match commitment")]
    InvalidOpening,
    #[error("invalid signature")]
    InvalidSignature,
    #[error("local execution or state size limit reached")]
    ExecutionLimit,
    #[error("no disagreement at this position")]
    NoDisagreement,
    #[error("reference output differs from claimed output")]
    OutputMismatch,
    #[error("reference execution did not return successfully")]
    UnsuccessfulExecution,
}
