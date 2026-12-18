use thiserror::Error;

use std::{
    error::Error as _,
    path::{Path, PathBuf},
    sync::Arc,
};

use libloading::Library;
#[cfg(unix)]
use libloading::os::unix::{Library as UnixLibrary, RTLD_LAZY, RTLD_LOCAL};
use serde::{Deserialize, Serialize};

use super::artifact::{ArtifactError, NativeConfig, SharedObject};
use super::executor::{AbiValue, Executor, ExecutorError};
use super::mem::{MemError, MemOwn};
use super::{
    GeneratedFunction, GpuDialect, RuntimeModule,
    signature::{FunctionSignature, SignatureTable, generated_signatures},
    value::{Value, ValueKind},
};
use crate::gpu::GpuApi;

/// A process-local GPU context for compiling artifacts and allocating memory.
#[derive(Debug)]
pub struct Runtime {
    /// GPU operations used to validate and release memory crossing the ABI.
    gpu: Arc<GpuApi>,
}

/// A compiled Catena program executable in this process.
///
/// It owns its execution state and remains usable after its [`Runtime`] is
/// dropped. Native code remains mapped until process exit.
#[derive(Debug)]
pub struct Artifact {
    /// GPU operations used to validate and release memory crossing the ABI.
    gpu: Arc<GpuApi>,
    // Keep the tempdir-backed shared object alive for as long as the library is loaded.
    _shared_object: SharedObject,
    /// Prepared entry points in the loaded shared object.
    executor: Executor,
    /// Function signatures (runtime Rust ↔ C typechecking)
    signatures: SignatureTable,
}

#[derive(Debug, Error)]
pub enum InitError {
    #[error(transparent)]
    Artifact(#[from] ArtifactError),
    #[error("failed to load compiled shared object {path}: {}", .source.source().unwrap_or(.source))]
    LoadLibrary {
        path: PathBuf,
        #[source]
        source: libloading::Error,
    },
    #[error("failed to resolve generated symbol `{symbol}`: {source}")]
    LoadSymbol {
        symbol: String,
        #[source]
        source: libloading::Error,
    },
    #[error("Function '{name}' has unsupported cap.ref output at index {index}")]
    UnsupportedRefOutput { name: String, index: usize },
    #[error("runtime module targets {module:?}, but this runtime uses {runtime:?}")]
    IncompatibleModuleDialect {
        runtime: GpuDialect,
        module: GpuDialect,
    },
    #[error(transparent)]
    Mem(#[from] MemError),
}

#[derive(Debug, Error, Serialize, Deserialize)]
pub enum ExecError {
    #[error("Unknown source function '{0}'")]
    UnknownSourceFunction(String),
    #[error("Argument {index} expected {expected:?}, got {actual:?}")]
    TypeMismatch {
        index: usize,
        expected: ValueKind,
        actual: ValueKind,
    },
    #[error("Function '{name}' expected {expected} inputs, got {actual}")]
    InputArityMismatch {
        name: String,
        expected: usize,
        actual: usize,
    },
    #[error("Function '{name}' expected {expected} outputs, got {actual}")]
    OutputArityMismatch {
        name: String,
        expected: usize,
        actual: usize,
    },
    #[error("Argument {index} contains device memory from a different GPU dialect")]
    IncompatibleDeviceMemory { index: usize },
}

impl Runtime {
    pub(crate) fn gpu_api(&self) -> Arc<GpuApi> {
        self.gpu.clone()
    }

    /// Create an empty runtime for the selected GPU dialect
    pub fn new(dialect: GpuDialect) -> Result<Runtime, InitError> {
        Ok(Self {
            gpu: GpuApi::load(dialect)?,
        })
    }

    /// The GPU dialect used by this runtime.
    pub fn dialect(&self) -> GpuDialect {
        self.gpu.dialect()
    }

    /// Compile a rendered runtime module and load its public entry points.
    pub fn load(&mut self, module: RuntimeModule) -> Result<Artifact, InitError> {
        self.load_with_native(module, &NativeConfig::from_env())
    }

    /// Use the caller's native module policy without changing the process environment.
    pub fn load_with_native(
        &mut self,
        mut module: RuntimeModule,
        native: &NativeConfig,
    ) -> Result<Artifact, InitError> {
        let dialect = self.gpu.dialect();
        if module.dialect != dialect {
            return Err(InitError::IncompatibleModuleDialect {
                runtime: dialect,
                module: module.dialect,
            });
        }
        let signature_table = generated_signatures(std::mem::take(&mut module.functions));
        if let Some((name, index)) = ref_output(&signature_table) {
            return Err(InitError::UnsupportedRefOutput { name, index });
        }

        let shared_object = module.shared_object(&self.gpu.arch()?, native)?;
        let library = load_generated_library(shared_object.path())?;
        let executor = Executor::new(library, &signature_table).map_err(|error| match error {
            ExecutorError::LoadSymbol { symbol, source } => {
                InitError::LoadSymbol { symbol, source }
            }
        })?;
        Ok(Artifact {
            gpu: self.gpu.clone(),
            _shared_object: shared_object,
            executor,
            signatures: signature_table,
        })
    }

    /// Compatibility wrapper for callers that have separate source and ABI metadata.
    #[deprecated(note = "construct a RuntimeModule and call Runtime::load")]
    pub fn load_generated_source(
        &mut self,
        source: &str,
        functions: impl IntoIterator<Item = GeneratedFunction>,
    ) -> Result<Artifact, InitError> {
        self.load(RuntimeModule::new(self.gpu.dialect(), source, functions))
    }

    /// Copy `u64` values into device memory for this context.
    pub fn mem_u64(&self, values: &[u64]) -> Result<MemOwn, MemError> {
        MemOwn::from_u64_slice(values, self.gpu.dialect())
    }

    /// Copy encoded bytes into device memory for this context.
    pub fn mem_u8(&self, values: &[u8]) -> Result<MemOwn, MemError> {
        MemOwn::from_u8_slice(values, self.gpu.dialect())
    }

    /// Copy `u16` values into device memory for this context.
    pub fn mem_u16(&self, values: &[u16]) -> Result<MemOwn, MemError> {
        MemOwn::from_u16_slice(values, self.gpu.dialect())
    }

    /// Copy `f32` values into device memory for this context.
    pub fn mem_f32(&self, values: &[f32]) -> Result<MemOwn, MemError> {
        MemOwn::from_f32_slice(values, self.gpu.dialect())
    }
}

impl Artifact {
    /// Run a source-level `program` definition.
    pub fn exec<'a, const M: usize, const N: usize>(
        &self,
        name: &str,
        args: [Value<'a>; M],
    ) -> Result<[Value<'static>; N], ExecError> {
        let signature = self
            .signatures
            .get(name)
            .ok_or_else(|| ExecError::UnknownSourceFunction(name.to_string()))?;
        if signature.outputs.len() != N {
            return Err(ExecError::OutputArityMismatch {
                name: name.to_string(),
                expected: signature.outputs.len(),
                actual: N,
            });
        }

        self.exec_symbol(name, signature, args.into())
            .map(|values| values.try_into().expect("output arity already validated"))
    }

    /// Run a source-level `program` with dynamically sized inputs and outputs.
    pub fn exec_values<'a>(
        &self,
        name: &str,
        args: Vec<Value<'a>>,
    ) -> Result<Vec<Value<'static>>, ExecError> {
        let signature = self
            .signatures
            .get(name)
            .ok_or_else(|| ExecError::UnknownSourceFunction(name.to_string()))?;
        self.exec_symbol(name, signature, args)
    }

    fn exec_symbol<'a>(
        &self,
        name: &str,
        signature: &FunctionSignature,
        args: Vec<Value<'a>>,
    ) -> Result<Vec<Value<'static>>, ExecError> {
        // Check input arity lines up with what's in the function signature.
        if signature.inputs.len() != args.len() {
            return Err(ExecError::InputArityMismatch {
                name: name.to_string(),
                expected: signature.inputs.len(),
                actual: args.len(),
            });
        }
        let mut raw_outputs = signature
            .outputs
            .iter()
            .copied()
            .map(AbiValue::zeroed)
            .collect::<Vec<_>>();

        for (index, (value, expected)) in args
            .iter()
            .zip(signature.inputs.iter().copied())
            .enumerate()
        {
            if value.kind() != expected {
                return Err(ExecError::TypeMismatch {
                    index,
                    expected,
                    actual: value.kind(),
                });
            }
            let memory_dialect = match value {
                Value::MemOwn(memory) => Some(memory.dialect()),
                Value::MemRef(memory) => Some(memory.dialect()),
                _ => None,
            };
            if let Some(dialect) = memory_dialect
                && self.gpu.dialect() != dialect
            {
                return Err(ExecError::IncompatibleDeviceMemory { index });
            }
        }

        let raw_inputs = args
            .into_iter()
            .map(|value| match value {
                Value::Bool(value) => AbiValue::Bool(value),
                Value::U16(value) => AbiValue::U16(value),
                Value::U32(value) => AbiValue::U32(value),
                Value::U64(value) => AbiValue::U64(value),
                Value::F32(value) => AbiValue::F32(value),
                Value::MemOwn(memory) => AbiValue::Mem(memory.into_abi()),
                Value::MemRef(memory) => AbiValue::Mem(memory.abi),
            })
            .collect::<Vec<_>>();

        self.executor
            .call(&signature.symbol, &raw_inputs, &mut raw_outputs);

        raw_outputs
            .into_iter()
            .map(|output| self.resolve_output(output))
            .collect()
    }

    fn resolve_output(&self, output: AbiValue) -> Result<Value<'static>, ExecError> {
        match output {
            AbiValue::Bool(value) => Ok(Value::Bool(value)),
            AbiValue::U16(value) => Ok(Value::U16(value)),
            AbiValue::U32(value) => Ok(Value::U32(value)),
            AbiValue::U64(value) => Ok(Value::U64(value)),
            AbiValue::F32(value) => Ok(Value::F32(value)),
            AbiValue::Mem(abi) => {
                // SAFETY: cap.ref outputs are rejected at initialization, so
                // every memory output transfers a GPU allocation owned by the
                // generated program to its caller.
                let memory =
                    unsafe { MemOwn::from_raw_parts_with_gpu(abi.data, abi.len, self.gpu.clone()) };
                Ok(Value::from(memory))
            }
        }
    }
}

fn ref_output(signatures: &SignatureTable) -> Option<(String, usize)> {
    signatures.iter().find_map(|(name, signature)| {
        signature
            .outputs
            .iter()
            .position(|kind| *kind == ValueKind::MemRef)
            .map(|index| (name.clone(), index))
    })
}

fn load_generated_library(path: &Path) -> Result<Library, InitError> {
    // Generated GPU shared objects must remain resident for the process lifetime.
    // If one is unloaded and a generated GPU object is loaded again later, ROCm/LLVM
    // initialization can re-register process-global LLVM command-line options and
    // abort with "Option 'ubsan-guard-checks' registered more than once".
    // RTLD_NODELETE and Windows module pinning both preserve that lifetime
    // independently of the Rust handle.
    #[cfg(unix)]
    let loaded =
        unsafe { UnixLibrary::open(Some(path), RTLD_LAZY | RTLD_LOCAL | libc::RTLD_NODELETE) };
    #[cfg(windows)]
    let loaded = unsafe { libloading::os::windows::Library::new(path) }.and_then(|library| {
        library.pin()?;
        Ok(library)
    });
    let library = loaded.map_err(|source| InitError::LoadLibrary {
        path: path.to_path_buf(),
        source,
    })?;
    Ok(library.into())
}

#[cfg(all(test, unix))]
#[test]
fn load_error_includes_loader_detail() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("missing.so");
    let error = load_generated_library(&path).unwrap_err();
    let detail = error.source().unwrap().source().unwrap().to_string();
    assert!(error.to_string().contains(&detail), "{error}");
}
