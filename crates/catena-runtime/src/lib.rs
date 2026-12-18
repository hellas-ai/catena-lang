//! Reusable native CUDA/HIP modules and runtime-owned device allocations.
//!
//! Loading native code requires trust in both source and ABI metadata. A certificate
//! is checked upstream; it does not prove native code generation correct.
use catena_core::codegen::{Dialect, GeneratedModule};
use std::{
    cell::RefCell,
    collections::BTreeSet,
    ffi::{OsString, c_void},
    path::PathBuf,
    process::Command,
    rc::Rc,
};
mod abi;
mod error;
pub use error::Error;
mod cache;
mod gpu;
use abi::{Call, Slot};
use libffi::middle::{Cif, CodePtr, Type};
pub type Result<T> = std::result::Result<T, Error>;

#[derive(Debug, Clone)]
pub struct Options {
    pub compiler: Option<PathBuf>,
    pub compiler_args: Vec<OsString>,
    pub device: u32,
    /// GPU runtime library override; otherwise use CUDA/HIP library discovery.
    pub gpu_library: Option<PathBuf>,
    /// Persistent native compilation cache. None disables caching.
    pub cache_dir: Option<PathBuf>,
}

impl Default for Options {
    fn default() -> Self {
        Self {
            compiler: None,
            compiler_args: Vec::new(),
            device: 0,
            gpu_library: None,
            cache_dir: cache::default_directory(),
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Descriptor {
    data: *mut c_void,
    bytes: u64,
    identity: u64,
}
type SetNextIdentity = unsafe extern "C" fn(u64);
struct Native {
    _library: libloading::Library,
    _compiled: cache::Compiled,
    set_next_identity: Option<SetNextIdentity>,
}
struct Context {
    gpu: gpu::Gpu,
    allocations: RefCell<BTreeSet<u64>>,
}
impl Context {
    // Zero signals exhaustion. Include empty allocations and outputs retained
    // from any loaded module in this runtime.
    fn next_identity(&self) -> u64 {
        self.allocations
            .borrow()
            .last()
            .copied()
            .unwrap_or(0)
            .checked_add(1)
            .unwrap_or(0)
    }
}
struct Allocation {
    descriptor: Descriptor,
    context: Rc<Context>,
    owns: bool,
    registered: bool,
}
impl Drop for Allocation {
    fn drop(&mut self) {
        if !self.owns {
            return;
        }
        let d = self.descriptor;
        // A unique owner retains the device API even after Runtime is dropped.
        if let Err(e) = self.context.gpu.free(d.data) {
            eprintln!(
                "catena-runtime: could not free device allocation {}: {e}",
                d.identity
            );
        }
        if self.registered {
            self.context.allocations.borrow_mut().remove(&d.identity);
        }
    }
}

/// Unique ownership of a device allocation. Moving this value transfers ownership;
/// dropping it frees the allocation. Handles are thread-confined and not Clone.
pub struct Mem(Box<Allocation>);
impl std::fmt::Debug for Mem {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Mem")
            .field("identity", &self.identity())
            .field("byte_length", &self.byte_length())
            .finish()
    }
}
impl Mem {
    fn transfer_to_native(&mut self) {
        self.0.owns = false;
        self.0
            .context
            .allocations
            .borrow_mut()
            .remove(&self.identity());
    }
    /// Adopt a unique initialized allocation returned by trusted native code.
    unsafe fn from_native(descriptor: Descriptor, context: Rc<Context>) -> Self {
        let registered = context.allocations.borrow_mut().insert(descriptor.identity);
        Self(Box::new(Allocation {
            descriptor,
            context,
            owns: true,
            registered,
        }))
    }
    pub fn identity(&self) -> u64 {
        self.0.descriptor.identity
    }
    pub fn byte_length(&self) -> usize {
        self.0.descriptor.bytes as usize
    }
    pub fn upload(&mut self, bytes: &[u8]) -> Result<()> {
        if bytes.len() != self.byte_length() {
            return Err(Error::Memory("upload length mismatch".into()));
        }
        let a = &self.0;
        a.context
            .gpu
            .copy(a.descriptor.data, bytes.as_ptr().cast(), bytes.len(), true)
    }

    /// Transfer a bounded slice without downloading unrelated model buffers.
    pub fn download_range(&self, offset: usize, length: usize) -> Result<Vec<u8>> {
        self.check_range(offset, length)?;
        let mut bytes = vec![0; length];
        if length != 0 {
            let a = &self.0;
            // Device addresses are opaque to the host; bounds are checked above.
            let source = a.descriptor.data.cast::<u8>().wrapping_add(offset);
            a.context
                .gpu
                .copy(bytes.as_mut_ptr().cast(), source.cast(), length, false)?;
        }
        Ok(bytes)
    }

    pub fn upload_range(&mut self, offset: usize, bytes: &[u8]) -> Result<()> {
        self.check_range(offset, bytes.len())?;
        if !bytes.is_empty() {
            let a = &self.0;
            // Device addresses are opaque to the host; bounds are checked above.
            let destination = a.descriptor.data.cast::<u8>().wrapping_add(offset);
            a.context
                .gpu
                .copy(destination.cast(), bytes.as_ptr().cast(), bytes.len(), true)?;
        }
        Ok(())
    }

    fn check_range(&self, offset: usize, length: usize) -> Result<()> {
        if offset > self.byte_length() || length > self.byte_length() - offset {
            return Err(Error::Memory("transfer range exceeds allocation".into()));
        }
        Ok(())
    }

    pub fn download(&self) -> Result<Vec<u8>> {
        self.download_range(0, self.byte_length())
    }
}

#[derive(Debug)]
pub enum Value {
    Bool(bool),
    U8(u8),
    U16(u16),
    U32(u32),
    U64(u64),
    F32(u32),
    Bf16(u16),
    Mem(Mem),
}
impl Value {
    pub fn kind(&self) -> &'static str {
        match self {
            Self::Bool(_) => "bool",
            Self::U8(_) => "u8",
            Self::U16(_) => "u16",
            Self::U32(_) => "u32",
            Self::U64(_) => "u64",
            Self::F32(_) => "f32",
            Self::Bf16(_) => "bf16",
            Self::Mem(_) => "mem",
        }
    }
}
/// Download actual native outputs into the portable representation used for
/// result commitments. Preserves scalar bits and buffer order, excluding device
/// pointers and allocation identities. Does not execute a reference program.
pub fn download_output(values: &[Value]) -> Result<catena_core::OutputData> {
    use catena_core::{OutputData, OutputValue, Value as V};
    Ok(OutputData(
        values
            .iter()
            .map(|value| {
                Ok(match value {
                    Value::Mem(memory) => OutputValue::Buffer(memory.download()?),
                    Value::Bool(v) => OutputValue::Scalar(V::Bool(*v)),
                    Value::U8(v) => OutputValue::Scalar(V::U8(*v)),
                    Value::U16(v) => OutputValue::Scalar(V::U16(*v)),
                    Value::U32(v) => OutputValue::Scalar(V::U32(*v)),
                    Value::U64(v) => OutputValue::Scalar(V::U64(*v)),
                    Value::F32(v) => OutputValue::Scalar(V::F32(*v)),
                    Value::Bf16(v) => OutputValue::Scalar(V::Bf16(*v)),
                })
            })
            .collect::<Result<_>>()?,
    ))
}

/// A GPU context and allocation registry, independent of loaded programs.
/// Dropping Runtime does not invalidate owned memory or loaded modules.
pub struct Runtime {
    dialect: Dialect,
    options: Options,
    context: Rc<Context>,
}
impl Runtime {
    pub fn new(dialect: Dialect, options: Options) -> Result<Self> {
        let device = i32::try_from(options.device).map_err(|_| {
            Error::Configuration("device index exceeds native integer range".into())
        })?;
        let gpu = gpu::Gpu::load(dialect, device, options.gpu_library.as_deref())?;
        Ok(Self {
            dialect,
            options,
            context: Rc::new(Context {
                gpu,
                allocations: RefCell::new(BTreeSet::new()),
            }),
        })
    }
    /// Compile once and load reusable entrypoints.
    ///
    /// # Safety
    /// Source, compiler and flags must be trusted. Native functions must obey
    /// their descriptors and be safe for every well-formed ABI input. They consume
    /// owned inputs, releasing every allocation not transferred into an output.
    /// Memory outputs transfer exclusive initialized allocation bases on this device,
    /// with unique identities not used by other live allocations. They may be newly
    /// allocated. Empty outputs have a null pointer and own no device allocation.
    /// Entries must not retain arguments or unwind. Every normal return must
    /// initialize all outputs, including program error/status returns. GPU failures
    /// and violated native preconditions abort. Work must finish before releasing
    /// allocations or returning. Modules that allocate expose catena_set_next_identity
    /// and use that seed for new logical memory identities.
    /// The compiler, GPU API and cache directory must be trusted.
    pub unsafe fn load(&self, module: GeneratedModule) -> Result<LoadedModule> {
        // SAFETY: caller provides the native-code trust contract above.
        unsafe {
            self.load_with(module, |mut command| {
                let status = command.status()?;
                if !status.success() {
                    return Err(Error::Compile(format!("compiler failed with {status}")));
                }
                Ok(())
            })
        }
    }
    /// Load with caller-provided compiler supervision. Cache hits skip the callback.
    /// It must finish compilation before returning and clean up children on cancellation.
    ///
    /// # Safety
    /// Same requirements as `load`; the callback must compile the supplied source
    /// to the requested output without changing its ABI. It must preserve the build
    /// inputs represented by the command and cache key; disable caching if it cannot.
    pub unsafe fn load_with(
        &self,
        module: GeneratedModule,
        compile: impl FnOnce(Command) -> Result<()>,
    ) -> Result<LoadedModule> {
        if module.schema_version != 7 {
            return Err(Error::Module("unsupported runtime module schema".into()));
        }
        if module.dialect != self.dialect {
            return Err(Error::Module("module GPU dialect mismatch".into()));
        }
        let mut names = std::collections::BTreeSet::new();
        let mut symbols = std::collections::BTreeSet::new();
        for f in &module.functions {
            if !names.insert(&f.source_name) || !symbols.insert(&f.symbol) {
                return Err(Error::Module("duplicate runtime entry".into()));
            }
            if f.symbol.is_empty()
                || matches!(f.symbol.as_str(), "catena_set_next_identity")
                || !f.symbol.bytes().enumerate().all(|(i, b)| {
                    b == b'_' || b.is_ascii_alphabetic() || (i > 0 && b.is_ascii_digit())
                })
            {
                return Err(Error::Module("invalid runtime entry symbol".into()));
            }
            for t in f.inputs.iter().map(|p| &p.value_type).chain(&f.outputs) {
                abi::ffi_type(&t.kind)?;
            }
        }
        let compiled = cache::compile(&module, &self.options, compile)?;
        // SAFETY: trusted native code by the load contract. Like master, keep GPU
        // code mapped until process exit to avoid ROCm global re-registration bugs.
        let library: libloading::Library = unsafe {
            libloading::os::unix::Library::open(
                Some(&compiled.path),
                libc::RTLD_NOW | libc::RTLD_LOCAL | libc::RTLD_NODELETE,
            )?
        }
        .into();
        // Only modules with allocation support need an identity seed.
        let set_next_identity = unsafe {
            library
                .get::<SetNextIdentity>(b"catena_set_next_identity")
                .ok()
                .map(|symbol| *symbol)
        };
        let calls = module
            .functions
            .iter()
            .map(|f| {
                let types = f
                    .inputs
                    .iter()
                    .map(|p| abi::ffi_type(&p.value_type.kind))
                    .chain(f.outputs.iter().map(|_| Ok(Type::pointer())))
                    .collect::<Result<Vec<_>>>()?;
                // SAFETY: load's trust contract binds metadata to these exact symbols.
                let code = unsafe { CodePtr(*library.get::<*mut c_void>(f.symbol.as_bytes())?) };
                Ok(Call {
                    code,
                    cif: Cif::new(types, Type::void()),
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let native = Native {
            _library: library,
            _compiled: compiled,
            set_next_identity,
        };
        Ok(LoadedModule {
            module,
            calls,
            native,
            context: self.context.clone(),
        })
    }
    /// Allocate initialized device memory. Identity is unique among live
    /// allocations in this runtime (including empty ones).
    pub fn allocate(&self, bytes: usize) -> Result<Mem> {
        if bytes > isize::MAX as usize {
            return Err(Error::Memory(
                "allocation exceeds host transfer length limit".into(),
            ));
        }
        let identity = self.context.next_identity();
        if identity == 0 {
            return Err(Error::Memory("memory identity space exhausted".into()));
        }
        let data = self.context.gpu.allocate(bytes)?;
        let allocation = Box::new(Allocation {
            descriptor: Descriptor {
                data,
                bytes: bytes as u64,
                identity,
            },
            context: self.context.clone(),
            owns: true,
            registered: true,
        });
        self.context.allocations.borrow_mut().insert(identity);
        Ok(Mem(allocation))
    }
    pub fn upload(&self, bytes: &[u8]) -> Result<Mem> {
        let mut memory = self.allocate(bytes.len())?;
        memory.upload(bytes)?;
        Ok(memory)
    }
}

/// Loaded native code and prepared entrypoints. Calls do not compile, allocate
/// device inputs or download their contents. Memory ownership moves through calls.
pub struct LoadedModule {
    module: GeneratedModule,
    calls: Vec<Call>,
    native: Native,
    context: Rc<Context>,
}
impl LoadedModule {
    pub fn module(&self) -> &GeneratedModule {
        &self.module
    }
    /// Consume inputs, transferring ownership to native code at invocation.
    /// Native code frees nonreturned allocations; outputs become new Rust owners.
    /// Before invocation, validation failures drop inputs normally. After invocation,
    /// output owners clean up even if synchronization or scalar decoding fails.
    pub fn call(&self, entry: &str, inputs: Vec<Value>) -> Result<Vec<Value>> {
        let (index, f) = self
            .module
            .functions
            .iter()
            .enumerate()
            .find(|(_, f)| f.source_name == entry)
            .ok_or_else(|| Error::UnknownEntry(entry.into()))?;
        if inputs.len() != f.inputs.len() {
            return Err(Error::InputArity {
                entry: entry.into(),
                expected: f.inputs.len(),
                actual: inputs.len(),
            });
        }
        for (i, (value, p)) in inputs.iter().zip(&f.inputs).enumerate() {
            if value.kind() != p.value_type.kind {
                return Err(Error::InputType {
                    entry: entry.into(),
                    index: i,
                    expected: p.value_type.kind.clone(),
                    actual: value.kind().into(),
                });
            }
            if let Value::Mem(m) = value {
                if !Rc::ptr_eq(&m.0.context, &self.context) {
                    return Err(Error::ForeignMemory);
                }
            }
        }
        let ins = inputs.iter().map(Slot::from_value).collect::<Vec<_>>();
        let mut outs = f
            .outputs
            .iter()
            .map(|t| Slot::zero(&t.kind))
            .collect::<Result<Vec<_>>>()?;
        self.context.gpu.select()?;
        // Seed above all live identities, including inputs about to transfer.
        // Zero signals exhaustion without preventing calls that do not allocate.
        let next_identity = self.context.next_identity();
        if let Some(seed) = self.native.set_next_identity {
            unsafe { seed(next_identity) };
        }
        // Prepare libffi arguments before relinquishing any input ownership.
        // SAFETY: load's contract transfers allocations to native code, which must
        // release or return them exactly once and cannot unwind into Rust.
        unsafe {
            self.calls[index].invoke(&ins, &mut outs, || {
                for value in inputs {
                    if let Value::Mem(mut memory) = value {
                        memory.transfer_to_native();
                    }
                }
            })
        };
        // Adopt every output before any fallible status/scalar decoding, so a
        // later error still releases outputs (including fresh native allocations).
        let mut output_memory = Vec::with_capacity(outs.len());
        let mut pointers = BTreeSet::new();
        let mut output_error = None;
        for slot in &outs {
            let memory = if let Slot::Mem(d) = slot {
                // SAFETY: native output validity and exclusivity are part of load's
                // contract, just as in master/catena2. There is no input lookup.
                if !d.data.is_null() && !pointers.insert(d.data) {
                    output_error = Some("duplicated memory output pointer");
                    None // The first output guard already owns this allocation.
                } else {
                    let memory = unsafe { Mem::from_native(*d, self.context.clone()) };
                    if !memory.0.registered {
                        output_error = Some("memory output identity is already owned");
                    }
                    if d.bytes > isize::MAX as u64 || (d.bytes == 0) != d.data.is_null() {
                        output_error = Some("invalid memory output descriptor");
                    }
                    Some(memory)
                }
            } else {
                None
            };
            output_memory.push(memory);
        }
        self.context.gpu.synchronize()?;
        if let Some(error) = output_error {
            return Err(Error::Output(error.into()));
        }
        outs.into_iter()
            .zip(output_memory)
            .map(|(s, memory)| {
                Ok(match s {
                    Slot::Bool(v) if v <= 1 => Value::Bool(v != 0),
                    Slot::Bool(_) => return Err(Error::Output("invalid native boolean".into())),
                    Slot::U8(v) => Value::U8(v),
                    Slot::U16(v) => Value::U16(v),
                    Slot::U32(v) => Value::U32(v),
                    Slot::U64(v) => Value::U64(v),
                    Slot::F32(v) => Value::F32(v.to_bits()),
                    Slot::Bf16(v) => Value::Bf16(v),
                    Slot::Mem(_) => Value::Mem(memory.expect("memory output owner")),
                })
            })
            .collect()
    }
}
