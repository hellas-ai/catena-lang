//! Native CUDA/HIP execution, independent of language checking and code generation.
//!
//! Modules contain executable native source and must be trusted like any other
//! native program. Subprocess execution is fault isolation, not a security sandbox.
//! The caller supplies process supervision through [`Runtime::run_with`].
use catena_core::codegen::{Dialect, GeneratedModule};
use serde::{Deserialize, Serialize};
use std::{ffi::OsString, path::PathBuf, process::Command};

mod adapter;
pub type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

/// Native inputs in parameter order. Float values carry their exact bit patterns;
/// memory inputs describe distinct runtime-owned allocations.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "lowercase", deny_unknown_fields)]
pub enum Value {
    Bool { value: bool },
    U16 { value: u16 },
    U32 { value: u32 },
    U64 { value: u64 },
    F32 { bits: u32 },
    Mem { identity: u64, bytes: Vec<u8> },
}
impl Value {
    pub fn kind(&self) -> &'static str {
        match self {
            Self::Bool { .. } => "bool",
            Self::U16 { .. } => "u16",
            Self::U32 { .. } => "u32",
            Self::U64 { .. } => "u64",
            Self::F32 { .. } => "f32",
            Self::Mem { .. } => "mem",
        }
    }
}
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Mem {
    pub identity: u64,
    pub bytes: Vec<u8>,
}
/// Result memory handles are descriptors, never host/device pointers. Updated
/// contents of caller-owned allocations are returned separately in `buffers`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Execution {
    pub returned: bool,
    pub values: Vec<serde_json::Value>,
    pub buffers: Vec<Mem>,
}

#[derive(Debug, Clone, Default)]
pub struct Options {
    pub compiler: Option<PathBuf>,
    /// Additional compiler arguments, e.g. an architecture selection.
    pub compiler_args: Vec<OsString>,
    pub device: u32,
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Stage {
    Compile,
    Execute,
}

/// Owns the native module; each call builds a private executable with a typed
/// host adapter. Temporary source, executable, and result files live for the call.
pub struct Runtime {
    module: GeneratedModule,
    options: Options,
}
impl Runtime {
    pub fn new(module: GeneratedModule, options: Options) -> Result<Self> {
        if options.device > i32::MAX as u32 {
            return Err("device index exceeds native integer range".into());
        }
        if module.schema_version != 2 {
            return Err("unsupported runtime module schema".into());
        }
        let mut names = std::collections::BTreeSet::new();
        let mut symbols = std::collections::BTreeSet::new();
        for f in &module.functions {
            if !names.insert(&f.source_name) || !symbols.insert(&f.symbol) {
                return Err("duplicate runtime entry name or symbol".into());
            }
            if f.symbol.is_empty()
                || !f.symbol.bytes().enumerate().all(|(i, b)| {
                    b == b'_' || b.is_ascii_alphabetic() || (i > 0 && b.is_ascii_digit())
                })
            {
                return Err("invalid runtime entry symbol".into());
            }
            if f.inputs.iter().any(|p| {
                !matches!(
                    p.value_type.kind.as_str(),
                    "bool" | "u16" | "u32" | "u64" | "f32" | "mem"
                )
            }) {
                return Err("unsupported runtime input ABI type".into());
            }
            if f.result_abi != "catena_result* (release with catena_result_free)" {
                return Err("unsupported runtime result ABI".into());
            }
        }
        Ok(Self { module, options })
    }
    pub fn module(&self) -> &GeneratedModule {
        &self.module
    }

    /// Compile and execute with caller-provided timeout/cancellation/diagnostics.
    /// `run` must wait for each command, reject nonzero exits, and terminate its
    /// children before returning an error. Native sources are not proof checked.
    pub fn run_with(
        &self,
        entry: &str,
        inputs: &[Value],
        mut run: impl FnMut(Command, Stage) -> Result<()>,
    ) -> Result<Execution> {
        let function = self
            .module
            .functions
            .iter()
            .find(|f| f.source_name == entry)
            .ok_or("unknown runtime entry")?;
        let adapter = adapter::generate(&self.module, function, inputs, self.options.device)?;
        let directory = tempfile::tempdir()?;
        let source = directory.path().join(match self.module.dialect {
            Dialect::Cuda => "module.cu",
            Dialect::Hip => "module.hip",
        });
        let executable = directory.path().join("program");
        let result = directory.path().join("result.json");
        std::fs::write(&source, format!("{}\n{}", self.module.source, adapter))?;
        let mut compiler = Command::new(self.options.compiler.clone().unwrap_or_else(|| {
            (match self.module.dialect {
                Dialect::Cuda => "nvcc",
                Dialect::Hip => "hipcc",
            })
            .into()
        }));
        compiler
            .args(&self.module.compiler_flags)
            .args(&self.options.compiler_args);
        if self.module.dialect == Dialect::Hip {
            compiler.args(["-x", "hip"]);
        }
        compiler.arg(&source).arg("-o").arg(&executable);
        run(compiler, Stage::Compile)?;
        let mut command = Command::new(&executable);
        command.arg(&result);
        run(command, Stage::Execute)?;
        Ok(serde_json::from_slice(&std::fs::read(result)?)?)
    }
}
