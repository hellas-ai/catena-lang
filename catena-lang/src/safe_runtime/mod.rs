//! Process-isolated execution for Catena programs.
//!
//! Generated GPU code runs through native libraries, so a failed Catena assertion,
//! GPU runtime failure, or native crash can terminate the process rather than return
//! a Rust error. [`SafeRuntime`] solves this by executing [`Runtime`] in a child
//! process and communicating over a framed protocol. If execution terminates the
//! child, the host process survives and receives a structured error with its exit
//! status and stderr.

use std::{
    env,
    io::{self, BufReader, Read},
    path::{Path, PathBuf},
    process::{Child, ChildStdin, ChildStdout, Command, ExitStatus, Stdio},
    sync::{Arc, Mutex},
    thread::{self, JoinHandle},
};

use thiserror::Error;

mod ipc;
mod protocol;

use self::{
    ipc::{ImportedIpcAllocation, IpcMemoryHandle, IpcTransport},
    protocol::{
        ProtocolError, RemoteExecError, Request, Response, WireExecution, WireIpcBuffer, WireValue,
        read_frame, write_frame,
    },
};
use crate::runtime::{
    Artifact as RuntimeArtifact, ExecError, GpuDialect, MemError, MemOwn, NativeConfig, Runtime,
    RuntimeModule, Value,
};

const CHILD_MODE_ENV: &str = "CATENA_SAFE_RUNTIME_CHILD";

/// Initialization failures for [`SafeRuntime`].
#[derive(Debug, Error)]
pub enum SafeInitError {
    #[error("failed to identify the current executable: {0}")]
    CurrentExecutable(#[source] io::Error),
    #[error("failed to spawn SafeRuntime child {executable}: {source}")]
    Spawn {
        executable: PathBuf,
        #[source]
        source: io::Error,
    },
    #[error("SafeRuntime setup transport failed: {0}")]
    Transport(String),
    #[error("SafeRuntime child initialization failed: {0}")]
    RemoteInitialization(String),
    #[error("SafeRuntime child failed to load module: {0}")]
    RemoteLoad(String),
    #[error("SafeRuntime child returned an unexpected setup response")]
    UnexpectedResponse,
    #[error(
        "SafeRuntime child terminated during initialization or loading with {status}: {stderr}"
    )]
    ChildTerminated { status: ExitStatus, stderr: String },
    #[error(transparent)]
    Memory(#[from] MemError),
}

/// Execution failures reported by a process-isolated [`Artifact`].
#[derive(Debug, Error)]
pub enum SafeExecError {
    #[error(transparent)]
    Runtime(#[from] ExecError),
    #[error("SafeRuntime artifact is no longer loaded in its child")]
    UnknownArtifact,
    #[error("SafeRuntime transport failed: {0}")]
    Transport(String),
    #[error("SafeRuntime child returned an unexpected execution response")]
    UnexpectedResponse,
    #[error("SafeRuntime child terminated with {status}: {stderr}")]
    ChildTerminated { status: ExitStatus, stderr: String },
    #[error("SafeRuntime is unavailable because its child terminated with {status}: {stderr}")]
    Unavailable { status: ExitStatus, stderr: String },
    #[error(transparent)]
    Memory(#[from] MemError),
}

/// Failure in the worker-mode entrypoint itself.
#[derive(Debug, Error)]
pub enum ChildMainError {
    #[error("SafeRuntime child protocol failed: {0}")]
    Protocol(String),
    #[error("SafeRuntime child expected Initialize as its first request")]
    ExpectedInitialization,
    #[error("SafeRuntime child received a second Initialize request")]
    AlreadyInitialized,
}

/// A process-isolated GPU context for loading and executing artifacts.
///
/// The host executable must call [`run_safe_runtime_child_if_requested`] before
/// parsing arguments or writing to stdout. `SafeRuntime` respawns that same
/// executable and reserves its stdin/stdout for the worker protocol.
#[derive(Debug)]
pub struct SafeRuntime {
    session: Arc<SafeSession>,
}

/// A compiled Catena program executable in the child process.
///
/// It keeps the child alive after its [`SafeRuntime`] is dropped. Dropping it
/// releases child-side artifact state; native code remains mapped until exit.
#[derive(Debug)]
pub struct Artifact {
    session: Arc<SafeSession>,
    remote_id: usize,
}

#[derive(Debug)]
struct SafeSession {
    worker: Mutex<WorkerProcess>,
    ipc: IpcTransport,
}

impl SafeRuntime {
    /// Create a process-isolated context for the selected GPU dialect.
    pub fn new(dialect: GpuDialect) -> Result<Self, SafeInitError> {
        let executable = env::current_exe().map_err(SafeInitError::CurrentExecutable)?;
        let ipc = IpcTransport::load(dialect)?;
        let mut worker = WorkerProcess::spawn(&executable)?;
        worker
            .send(&Request::Initialize { dialect })
            .map_err(map_init_worker_error)?;

        match worker.receive().map_err(map_init_worker_error)? {
            Response::Initialized(Ok(())) => Ok(Self {
                session: Arc::new(SafeSession {
                    worker: Mutex::new(worker),
                    ipc,
                }),
            }),
            Response::Initialized(Err(error)) => Err(SafeInitError::RemoteInitialization(error)),
            Response::Loaded(_) | Response::Executed(_) | Response::OutputsReleased => {
                Err(SafeInitError::UnexpectedResponse)
            }
        }
    }

    /// Load a rendered runtime module into an isolated child process.
    pub fn load(&mut self, module: RuntimeModule) -> Result<Artifact, SafeInitError> {
        self.load_with_native(module, NativeConfig::from_env())
    }

    /// Send the native module policy to the worker along with the module.
    pub fn load_with_native(
        &mut self,
        module: RuntimeModule,
        native: NativeConfig,
    ) -> Result<Artifact, SafeInitError> {
        let mut worker = self
            .session
            .worker
            .lock()
            .map_err(|_| SafeInitError::Transport("worker lock was poisoned".to_string()))?;
        worker
            .send(&Request::LoadModule { module, native })
            .map_err(map_init_worker_error)?;

        match worker.receive().map_err(map_init_worker_error)? {
            Response::Loaded(Ok(remote_id)) => Ok(Artifact {
                session: self.session.clone(),
                remote_id,
            }),
            Response::Loaded(Err(error)) => Err(SafeInitError::RemoteLoad(error)),
            Response::Initialized(_) | Response::Executed(_) | Response::OutputsReleased => {
                Err(SafeInitError::UnexpectedResponse)
            }
        }
    }
}

impl Artifact {
    /// Run a source-level program in the child process.
    pub fn exec<'a, const M: usize, const N: usize>(
        &self,
        name: &str,
        args: [Value<'a>; M],
    ) -> Result<[Value<'static>; N], SafeExecError> {
        self.exec_values(name, args.into())?
            .try_into()
            .map_err(|_| SafeExecError::UnexpectedResponse)
    }

    /// Run a source-level program with dynamically sized inputs and outputs.
    pub fn exec_values<'a>(
        &self,
        name: &str,
        args: Vec<Value<'a>>,
    ) -> Result<Vec<Value<'static>>, SafeExecError> {
        let mut worker = self
            .session
            .worker
            .lock()
            .map_err(|_| SafeExecError::Transport("worker lock was poisoned".to_string()))?;
        if let Some(termination) = worker.termination() {
            return Err(SafeExecError::Unavailable {
                status: termination.status,
                stderr: termination.stderr.clone(),
            });
        }

        let (buffers, wire_args) = self.encode_parent_arguments(&args)?;

        worker
            .send(&Request::Execute {
                artifact: self.remote_id,
                name: name.to_string(),
                buffers,
                args: wire_args,
            })
            .map_err(map_exec_worker_error)?;

        let response = worker.receive().map_err(map_exec_worker_error)?;
        // The child has closed its input mappings before replying. Free consumed
        // parent allocations before output copies can reuse their GEM handles.
        // Together with the release acknowledgment below, this mitigates the
        // HIP/KFD double-deletion bug for sequential calls. It cannot protect
        // arbitrary borrowed-buffer lifetimes, concurrent GPU allocation, other
        // sessions/processes, or deferred allocator cleanup.
        drop(args);
        let execution = match response {
            Response::Executed(Ok(execution)) => execution,
            Response::Executed(Err(RemoteExecError::Runtime(error))) => {
                return Err(SafeExecError::Runtime(error));
            }
            Response::Executed(Err(RemoteExecError::UnknownArtifact)) => {
                return Err(SafeExecError::UnknownArtifact);
            }
            Response::Executed(Err(RemoteExecError::Memory(error))) => {
                return Err(SafeExecError::Transport(format!(
                    "child memory IPC failed: {error}"
                )));
            }
            Response::Initialized(_) | Response::Loaded(_) | Response::OutputsReleased => {
                return Err(SafeExecError::UnexpectedResponse);
            }
        };
        let values = self.decode_child_outputs(execution);
        worker
            .send(&Request::ReleaseOutputs)
            .map_err(map_exec_worker_error)?;
        // Decode errors still require a complete release exchange. Do not let
        // caller allocations race the child's destruction of exported outputs.
        match worker.receive().map_err(map_exec_worker_error)? {
            Response::OutputsReleased => {}
            _ => return Err(SafeExecError::UnexpectedResponse),
        }
        values
    }

    /// Exports parent-owned arguments as views for the child to copy into its own allocations.
    fn encode_parent_arguments(
        &self,
        args: &[Value<'_>],
    ) -> Result<(Vec<WireIpcBuffer>, Vec<WireValue>), SafeExecError> {
        let mut buffers = Vec::new();
        let mut values = Vec::with_capacity(args.len());
        for (index, value) in args.iter().enumerate() {
            let wire = match value {
                Value::Bool(value) => WireValue::Bool(*value),
                Value::U16(value) => WireValue::U16(*value),
                Value::U32(value) => WireValue::U32(*value),
                Value::U64(value) => WireValue::U64(*value),
                Value::F32(value) => WireValue::F32(*value),
                Value::MemOwn(memory) => {
                    if memory.dialect() != self.session.ipc.dialect() {
                        return Err(SafeExecError::Runtime(
                            ExecError::IncompatibleDeviceMemory { index },
                        ));
                    }
                    let exported = self.session.ipc.export_view(memory.as_ref())?;
                    let buffer_index = intern_buffer(&mut buffers, encode_ipc_buffer(exported));
                    WireValue::MemOwn {
                        buffer: buffer_index,
                        view_offset: exported.view_offset(),
                        byte_len: exported.byte_len(),
                    }
                }
                Value::MemRef(memory) => {
                    if memory.dialect() != self.session.ipc.dialect() {
                        return Err(SafeExecError::Runtime(
                            ExecError::IncompatibleDeviceMemory { index },
                        ));
                    }
                    let exported = self.session.ipc.export_view(*memory)?;
                    let buffer_index = intern_buffer(&mut buffers, encode_ipc_buffer(exported));
                    WireValue::MemRef {
                        buffer: buffer_index,
                        view_offset: exported.view_offset(),
                        byte_len: exported.byte_len(),
                    }
                }
            };
            values.push(wire);
        }
        if !buffers.is_empty() {
            self.session.ipc.synchronize()?;
        }
        Ok((buffers, values))
    }

    /// Copies child-owned outputs into parent-owned allocations before releasing them remotely.
    fn decode_child_outputs(
        &self,
        execution: WireExecution,
    ) -> Result<Vec<Value<'static>>, SafeExecError> {
        let imported =
            import_ipc_buffers(&self.session.ipc, execution.buffers).map_err(|error| {
                SafeExecError::Transport(format!("child memory IPC failed: {error}"))
            })?;
        execution
            .values
            .into_iter()
            .map(|value| match value {
                WireValue::Bool(value) => Ok(Value::Bool(value)),
                WireValue::U16(value) => Ok(Value::U16(value)),
                WireValue::U32(value) => Ok(Value::U32(value)),
                WireValue::U64(value) => Ok(Value::U64(value)),
                WireValue::F32(value) => Ok(Value::F32(value)),
                WireValue::MemOwn {
                    buffer,
                    view_offset,
                    byte_len,
                } => imported
                    .get(buffer)
                    .ok_or_else(|| SafeExecError::Transport("invalid IPC memory view".to_string()))?
                    .copy_view_into_owned(view_offset, byte_len)?
                    .map(Value::MemOwn)
                    .ok_or_else(|| SafeExecError::Transport("invalid IPC memory view".to_string())),
                WireValue::MemRef { .. } => Err(SafeExecError::UnexpectedResponse),
            })
            .collect()
    }
}

impl Drop for Artifact {
    fn drop(&mut self) {
        let Ok(mut worker) = self.session.worker.lock() else {
            return;
        };
        if worker.termination().is_none() {
            let _ = worker.send(&Request::ReleaseArtifact {
                artifact: self.remote_id,
            });
        }
    }
}

fn encode_ipc_buffer(exported: ipc::ExportedIpcView) -> WireIpcBuffer {
    WireIpcBuffer {
        handle: exported.handle().map(|handle| handle.as_bytes().to_vec()),
        allocation_byte_len: exported.allocation_byte_len(),
    }
}

fn intern_buffer(buffers: &mut Vec<WireIpcBuffer>, buffer: WireIpcBuffer) -> usize {
    buffers
        .iter()
        .position(|existing| existing == &buffer)
        .unwrap_or_else(|| {
            buffers.push(buffer);
            buffers.len() - 1
        })
}

/// Run the SafeRuntime child loop when this executable was spawned as a worker.
///
/// Call this before argument parsing or writing to stdout. The return value is
/// `false` for a normal invocation and `true` after worker mode finishes.
pub fn run_safe_runtime_child_if_requested() -> Result<bool, ChildMainError> {
    if env::var_os(CHILD_MODE_ENV).is_none() {
        return Ok(false);
    }

    let stdin = io::stdin();
    let stdout = io::stdout();
    run_child_loop(stdin.lock(), stdout.lock())?;
    Ok(true)
}

fn run_child_loop(mut reader: impl Read, mut writer: impl io::Write) -> Result<(), ChildMainError> {
    let request = read_request(&mut reader)?.ok_or(ChildMainError::ExpectedInitialization)?;
    let Request::Initialize { dialect } = request else {
        return Err(ChildMainError::ExpectedInitialization);
    };

    let mut runtime = match Runtime::new(dialect) {
        Ok(runtime) => runtime,
        Err(error) => {
            write_response(&mut writer, &Response::Initialized(Err(error.to_string())))?;
            return Ok(());
        }
    };
    let ipc = IpcTransport::from_runtime(&runtime);
    // Generated code runs here and frees its arguments itself.
    ipc.stop_reusing_exports();
    write_response(&mut writer, &Response::Initialized(Ok(())))?;

    let mut artifacts: Vec<Option<RuntimeArtifact>> = Vec::new();
    let mut outputs = ChildOutputs::default();
    while let Some(request) = read_request(&mut reader)? {
        match request {
            Request::Initialize { .. } => return Err(ChildMainError::AlreadyInitialized),
            Request::LoadModule { module, native } => {
                let result = runtime
                    .load_with_native(module, &native)
                    .map(|artifact| {
                        let id = artifacts.len();
                        artifacts.push(Some(artifact));
                        id
                    })
                    .map_err(|error| error.to_string());
                write_response(&mut writer, &Response::Loaded(result))?;
            }
            Request::Shutdown => return Ok(()),
            Request::ReleaseArtifact { artifact } => {
                if let Some(artifact) = artifacts.get_mut(artifact) {
                    *artifact = None;
                }
            }
            Request::ReleaseOutputs => {
                outputs.release();
                write_response(&mut writer, &Response::OutputsReleased)?;
            }
            Request::Execute {
                artifact,
                name,
                buffers,
                args,
            } => {
                let response = if !outputs.is_pending() {
                    match artifacts.get(artifact).and_then(Option::as_ref) {
                        Some(artifact) => {
                            execute_in_child(&ipc, artifact, &name, buffers, args, &mut outputs)
                        }
                        None => Response::Executed(Err(RemoteExecError::UnknownArtifact)),
                    }
                } else {
                    Response::Executed(Err(RemoteExecError::Memory(
                        "previous owned outputs have not been released".to_string(),
                    )))
                };
                write_response(&mut writer, &response)?;
            }
        }
    }

    Ok(())
}

/// Copies owned arguments into the child, runs the program, and prepares its outputs for export.
fn execute_in_child(
    ipc: &IpcTransport,
    artifact: &RuntimeArtifact,
    name: &str,
    buffers: Vec<WireIpcBuffer>,
    wire_args: Vec<WireValue>,
    outputs: &mut ChildOutputs,
) -> Response {
    let imported = match import_ipc_buffers(ipc, buffers) {
        Ok(imported) => imported,
        Err(error) => return Response::Executed(Err(RemoteExecError::Memory(error))),
    };

    let args = match wire_args
        .into_iter()
        .map(|value| match value {
            WireValue::Bool(value) => Ok(Value::Bool(value)),
            WireValue::U16(value) => Ok(Value::U16(value)),
            WireValue::U32(value) => Ok(Value::U32(value)),
            WireValue::U64(value) => Ok(Value::U64(value)),
            WireValue::F32(value) => Ok(Value::F32(value)),
            WireValue::MemRef {
                buffer,
                view_offset,
                byte_len,
            } => imported
                .get(buffer)
                .and_then(|allocation| allocation.as_mem_ref(view_offset, byte_len))
                .map(Value::MemRef)
                .ok_or_else(|| "invalid IPC memory view".to_string()),
            WireValue::MemOwn {
                buffer,
                view_offset,
                byte_len,
            } => imported
                .get(buffer)
                .ok_or_else(|| "invalid IPC memory view".to_string())?
                .copy_view_into_owned(view_offset, byte_len)
                .map_err(|error| error.to_string())?
                .map(Value::MemOwn)
                .ok_or_else(|| "invalid IPC memory view".to_string()),
        })
        .collect::<Result<Vec<_>, _>>()
    {
        Ok(args) => args,
        Err(error) => return Response::Executed(Err(RemoteExecError::Memory(error))),
    };

    let values = match artifact.exec_values(name, args) {
        Ok(values) => values,
        Err(error) => return Response::Executed(Err(RemoteExecError::Runtime(error))),
    };
    if let Err(error) = ipc.synchronize() {
        return Response::Executed(Err(RemoteExecError::Memory(error.to_string())));
    }
    match encode_child_outputs(ipc, values, outputs) {
        Ok(execution) => Response::Executed(Ok(execution)),
        Err(error) => {
            outputs.release();
            Response::Executed(Err(error))
        }
    }
}

fn import_ipc_buffers(
    ipc: &IpcTransport,
    buffers: Vec<WireIpcBuffer>,
) -> Result<Vec<ImportedIpcAllocation>, String> {
    buffers
        .into_iter()
        .map(|buffer| {
            if buffer.handle.is_none() && buffer.allocation_byte_len != 0 {
                return Err("non-empty IPC allocation has no handle".to_string());
            }
            let handle =
                buffer
                    .handle
                    .map(|bytes| {
                        bytes.try_into().map(IpcMemoryHandle::from_bytes).map_err(
                            |bytes: Vec<u8>| format!("IPC memory handle has {} bytes", bytes.len()),
                        )
                    })
                    .transpose()?;
            ipc.import_allocation(handle, buffer.allocation_byte_len)
                .map_err(|error| error.to_string())
        })
        .collect()
}

/// Owned outputs of the last call, kept until the parent has copied them.
#[derive(Debug, Default)]
struct ChildOutputs {
    /// CUDA: the exported outputs themselves.
    pending: Vec<MemOwn>,
    /// HIP: one reused export that holds copies of the outputs; see
    /// [`IpcTransport::stages_outputs`].
    staging: Option<MemOwn>,
    staged: bool,
}

impl ChildOutputs {
    fn is_pending(&self) -> bool {
        self.staged || !self.pending.is_empty()
    }

    fn release(&mut self) {
        self.pending.clear();
        self.staged = false;
    }

    /// Copies owned outputs into the staging allocation and frees them unexported.
    fn stage(
        &mut self,
        ipc: &IpcTransport,
        values: Vec<Value<'static>>,
    ) -> Result<WireExecution, MemError> {
        const ALIGN: u64 = 256;
        let mut end = 0_u64;
        let offsets: Vec<u64> = values
            .iter()
            .map(|value| match value {
                Value::MemOwn(memory) => {
                    let offset = end.next_multiple_of(ALIGN);
                    end = offset + memory.byte_len();
                    offset
                }
                _ => 0,
            })
            .collect();
        let capacity = self.staging.as_ref().map_or(0, MemOwn::byte_len);
        if end > capacity {
            // The old staging allocation is exported, so freeing it retains it.
            self.staging = None;
            self.staging = Some(ipc.allocate(end.max(capacity.saturating_mul(2)))?);
        }
        let exported = match (&self.staging, end) {
            (Some(staging), 1..) => ipc.export_view(staging.as_ref())?,
            _ => ipc::ExportedIpcView::empty(),
        };
        let mut buffers = Vec::new();
        let mut wire_values = Vec::with_capacity(values.len());
        for (value, offset) in values.into_iter().zip(offsets) {
            let wire = match value {
                Value::Bool(value) => WireValue::Bool(value),
                Value::U16(value) => WireValue::U16(value),
                Value::U32(value) => WireValue::U32(value),
                Value::U64(value) => WireValue::U64(value),
                Value::F32(value) => WireValue::F32(value),
                Value::MemOwn(memory) => {
                    if let Some(staging) = &self.staging {
                        ipc.copy_into(staging, offset, &memory)?;
                    }
                    WireValue::MemOwn {
                        buffer: intern_buffer(&mut buffers, encode_ipc_buffer(exported)),
                        view_offset: exported.view_offset() + offset,
                        byte_len: memory.byte_len(),
                    }
                }
                Value::MemRef(_) => unreachable!("Runtime rejects borrowed memory outputs"),
            };
            wire_values.push(wire);
        }
        ipc.synchronize()?;
        self.staged = true;
        Ok(WireExecution {
            buffers,
            values: wire_values,
        })
    }
}

/// Exports owned outputs and retains them until the parent confirms it has copied them.
fn encode_child_outputs(
    ipc: &IpcTransport,
    values: Vec<Value<'static>>,
    outputs: &mut ChildOutputs,
) -> Result<WireExecution, RemoteExecError> {
    if ipc.stages_outputs() {
        return outputs
            .stage(ipc, values)
            .map_err(|error| RemoteExecError::Memory(error.to_string()));
    }
    let pending_outputs = &mut outputs.pending;
    let mut buffers = Vec::new();
    let mut wire_values = Vec::with_capacity(values.len());
    for value in values {
        let wire = match value {
            Value::Bool(value) => WireValue::Bool(value),
            Value::U16(value) => WireValue::U16(value),
            Value::U32(value) => WireValue::U32(value),
            Value::U64(value) => WireValue::U64(value),
            Value::F32(value) => WireValue::F32(value),
            Value::MemOwn(memory) => {
                let exported = ipc
                    .export_view(memory.as_ref())
                    .map_err(|error| RemoteExecError::Memory(error.to_string()))?;
                let buffer = intern_buffer(&mut buffers, encode_ipc_buffer(exported));
                let value = WireValue::MemOwn {
                    buffer,
                    view_offset: exported.view_offset(),
                    byte_len: exported.byte_len(),
                };
                pending_outputs.push(memory);
                value
            }
            Value::MemRef(_) => unreachable!("Runtime rejects borrowed memory outputs"),
        };
        wire_values.push(wire);
    }
    Ok(WireExecution {
        buffers,
        values: wire_values,
    })
}

fn read_request(reader: &mut impl Read) -> Result<Option<Request>, ChildMainError> {
    read_frame(reader).map_err(child_protocol_error)
}

fn write_response(writer: &mut impl io::Write, response: &Response) -> Result<(), ChildMainError> {
    write_frame(writer, response).map_err(child_protocol_error)
}

fn child_protocol_error(error: ProtocolError) -> ChildMainError {
    ChildMainError::Protocol(error.to_string())
}

#[derive(Debug, Clone)]
struct Termination {
    status: ExitStatus,
    stderr: String,
}

#[derive(Debug)]
struct WorkerProcess {
    child: Child,
    stdin: Option<ChildStdin>,
    stdout: BufReader<ChildStdout>,
    stderr_reader: Option<JoinHandle<Vec<u8>>>,
    termination: Option<Termination>,
}

#[derive(Debug, Error)]
enum WorkerError {
    #[error(transparent)]
    Protocol(#[from] ProtocolError),
    #[error("failed to wait for SafeRuntime child: {0}")]
    Wait(#[source] io::Error),
    #[error("SafeRuntime child terminated")]
    Terminated(Termination),
}

impl WorkerProcess {
    fn spawn(executable: &Path) -> Result<Self, SafeInitError> {
        let mut child = Command::new(executable)
            .env(CHILD_MODE_ENV, "1")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .map_err(|source| SafeInitError::Spawn {
                executable: executable.to_path_buf(),
                source,
            })?;
        let stdin = child
            .stdin
            .take()
            .expect("piped child stdin should be available");
        let stdout = child
            .stdout
            .take()
            .expect("piped child stdout should be available");
        let mut stderr = child
            .stderr
            .take()
            .expect("piped child stderr should be available");
        let stderr_reader = thread::spawn(move || {
            let mut bytes = Vec::new();
            let _ = stderr.read_to_end(&mut bytes);
            bytes
        });

        Ok(Self {
            child,
            stdin: Some(stdin),
            stdout: BufReader::new(stdout),
            stderr_reader: Some(stderr_reader),
            termination: None,
        })
    }

    fn send(&mut self, request: &Request) -> Result<(), WorkerError> {
        let Some(stdin) = self.stdin.as_mut() else {
            return Err(WorkerError::Terminated(
                self.termination
                    .clone()
                    .expect("closed worker stdin should have termination state"),
            ));
        };
        write_frame(stdin, request).map_err(WorkerError::Protocol)
    }

    fn receive(&mut self) -> Result<Response, WorkerError> {
        match read_frame(&mut self.stdout).map_err(WorkerError::Protocol)? {
            Some(response) => Ok(response),
            None => Err(WorkerError::Terminated(self.reap()?)),
        }
    }

    fn termination(&self) -> Option<&Termination> {
        self.termination.as_ref()
    }

    fn reap(&mut self) -> Result<Termination, WorkerError> {
        if let Some(termination) = &self.termination {
            return Ok(termination.clone());
        }
        self.stdin.take();
        let status = self.child.wait().map_err(WorkerError::Wait)?;
        let stderr = self.take_stderr();
        let termination = Termination { status, stderr };
        self.termination = Some(termination.clone());
        Ok(termination)
    }

    fn take_stderr(&mut self) -> String {
        let bytes = self
            .stderr_reader
            .take()
            .and_then(|reader| reader.join().ok())
            .unwrap_or_default();
        String::from_utf8_lossy(&bytes).trim().to_string()
    }
}

impl Drop for WorkerProcess {
    fn drop(&mut self) {
        if self.termination.is_none() {
            if let Some(stdin) = self.stdin.as_mut() {
                let _ = write_frame(stdin, &Request::Shutdown);
            }
            self.stdin.take();
            let _ = self.child.wait();
        }
        if self.stderr_reader.is_some() {
            let _ = self.take_stderr();
        }
    }
}

fn map_init_worker_error(error: WorkerError) -> SafeInitError {
    match error {
        WorkerError::Terminated(termination) => SafeInitError::ChildTerminated {
            status: termination.status,
            stderr: termination.stderr,
        },
        other => SafeInitError::Transport(other.to_string()),
    }
}

fn map_exec_worker_error(error: WorkerError) -> SafeExecError {
    match error {
        WorkerError::Terminated(termination) => SafeExecError::ChildTerminated {
            status: termination.status,
            stderr: termination.stderr,
        },
        other => SafeExecError::Transport(other.to_string()),
    }
}
