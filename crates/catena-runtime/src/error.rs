//! Structured failures of loading, marshalling, memory operations and execution.
#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("could not load GPU API: {0}")]
    GpuLibrary(String),
    #[error("invalid runtime configuration: {0}")]
    Configuration(String),
    #[error("invalid runtime module: {0}")]
    Module(String),
    #[error("Compile: {0}")]
    Compile(String),
    #[error("unknown runtime entry `{0}`")]
    UnknownEntry(String),
    #[error("input arity mismatch for `{entry}`: expected {expected}, got {actual}")]
    InputArity {
        entry: String,
        expected: usize,
        actual: usize,
    },
    #[error("argument {index} of `{entry}` expects {expected}, got {actual}")]
    InputType {
        entry: String,
        index: usize,
        expected: String,
        actual: String,
    },
    #[error("memory belongs to another runtime")]
    ForeignMemory,
    #[error("invalid native output: {0}")]
    Output(String),
    #[error("{operation} failed ({code}): {message}")]
    Gpu {
        operation: &'static str,
        code: i32,
        message: String,
    },
    #[error("memory operation failed: {0}")]
    Memory(String),
    #[error("{0}")]
    Invalid(String),
    #[error(transparent)]
    Io(#[from] std::io::Error),
    #[error(transparent)]
    Library(#[from] libloading::Error),
    #[error(transparent)]
    Metadata(#[from] serde_json::Error),
    #[error(transparent)]
    Cache(#[from] tempfile::PersistError),
}
impl From<String> for Error {
    fn from(message: String) -> Self {
        Self::Invalid(message)
    }
}
impl From<&str> for Error {
    fn from(message: &str) -> Self {
        Self::Invalid(message.into())
    }
}
