use std::{
    collections::HashMap,
    env,
    ffi::{CStr, CString, c_int, c_uint, c_void},
    path::PathBuf,
    sync::{Arc, Mutex, OnceLock, PoisonError},
};

use libloading::{Library, Symbol};

use crate::runtime::{GpuDialect, MemError};

const MEMCPY_HOST_TO_DEVICE: c_int = 1;
const MEMCPY_DEVICE_TO_HOST: c_int = 2;
const MEMCPY_DEVICE_TO_DEVICE: c_int = 3;
const IPC_LAZY_ENABLE_PEER_ACCESS: c_uint = 1;
pub(crate) const IPC_HANDLE_BYTES: usize = 64;

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct RawIpcMemHandle {
    pub(crate) bytes: [u8; IPC_HANDLE_BYTES],
}

/// The process-local HIP/CUDA operations needed to manage a [`crate::runtime::MemOwn`].
///
/// Transport-specific operations, including IPC and device-to-device copies,
/// deliberately live outside Runtime.
#[derive(Debug)]
pub(crate) struct GpuApi {
    dialect: GpuDialect,
    runtime_library: Library,
    cuda_driver_library: Option<Library>,
    /// HIP only. See [`ExportedAllocations`].
    exported: Option<Mutex<ExportedAllocations>>,
}

/// Allocations this process has exported through HIP IPC.
///
/// ROCm (seen on 7.2.x) cannot release an allocation once it has exported it.
/// `hipIpcGetMemHandle` imports the allocation's own dma-buf through libdrm and
/// keeps that buffer object handle, and `hipFree` never releases it. An
/// importer's `hipIpcCloseMemHandle` leaves its KFD registration in place
/// too. Both processes keep the pages (GTT on APUs) until they exit, so
/// freeing an exported allocation leaks it. Exported allocations are instead
/// kept here when their owner releases them and handed out again by
/// [`GpuApi::allocate`], which bounds what is pinned by the most exported
/// memory ever live at once.
#[derive(Debug)]
struct ExportedAllocations {
    /// Allocation byte length by base address.
    exported: HashMap<usize, usize>,
    /// Released exported allocations as `(base, byte_len)`.
    released: Vec<(usize, usize)>,
    /// See [`GpuApi::stop_reusing_exports`].
    reuse: bool,
}

impl Default for ExportedAllocations {
    fn default() -> Self {
        Self {
            exported: HashMap::new(),
            released: Vec::new(),
            reuse: true,
        }
    }
}

impl ExportedAllocations {
    /// The smallest released allocation that holds `byte_len` bytes.
    fn take(&mut self, byte_len: usize) -> Option<*mut c_void> {
        if !self.reuse {
            return None;
        }
        let (index, _) = self
            .released
            .iter()
            .enumerate()
            .filter(|(_, (_, len))| *len >= byte_len)
            .min_by_key(|(_, (_, len))| *len)?;
        Some(self.released.swap_remove(index).0 as *mut c_void)
    }
}

impl GpuApi {
    pub(crate) fn load(dialect: GpuDialect) -> Result<Arc<Self>, MemError> {
        static HIP: OnceLock<Arc<GpuApi>> = OnceLock::new();
        static CUDA: OnceLock<Arc<GpuApi>> = OnceLock::new();

        let cached = match dialect {
            GpuDialect::Hip => &HIP,
            GpuDialect::Cuda => &CUDA,
        };
        if let Some(gpu) = cached.get() {
            return Ok(gpu.clone());
        }

        let gpu = Arc::new(Self::load_uncached(dialect)?);
        Ok(cached.get_or_init(|| gpu).clone())
    }

    fn load_uncached(dialect: GpuDialect) -> Result<Self, MemError> {
        let library_name = match dialect {
            GpuDialect::Hip => "libamdhip64.so",
            GpuDialect::Cuda => "libcudart.so",
        };
        let mut tried = vec![PathBuf::from(library_name)];
        tried.extend(runtime_library_fallback_paths(dialect));
        let runtime_library = load_library(dialect, tried)?;
        let cuda_driver_library = match dialect {
            GpuDialect::Hip => None,
            GpuDialect::Cuda => Some(load_library(
                dialect,
                vec![PathBuf::from("libcuda.so.1"), PathBuf::from("libcuda.so")],
            )?),
        };
        Ok(Self {
            dialect,
            runtime_library,
            cuda_driver_library,
            exported: (dialect == GpuDialect::Hip).then(Mutex::default),
        })
    }

    pub(crate) fn dialect(&self) -> GpuDialect {
        self.dialect
    }

    pub(crate) fn allocate(&self, byte_len: usize) -> Result<*mut c_void, MemError> {
        if byte_len == 0 {
            return Ok(std::ptr::null_mut());
        }
        if let Some(data) = self
            .exported()
            .and_then(|mut exported| exported.take(byte_len))
        {
            return Ok(data);
        }

        let mut data = std::ptr::null_mut();
        let symbol = self.symbol("hipMalloc", "cudaMalloc");
        let function: Symbol<'_, unsafe extern "C" fn(*mut *mut c_void, usize) -> c_int> =
            unsafe { self.load_symbol(symbol)? };
        self.check("allocate device memory", unsafe {
            function(&mut data, byte_len)
        })?;
        Ok(data)
    }

    pub(crate) fn copy_host_to_device(
        &self,
        destination: *mut c_void,
        source: &[u8],
    ) -> Result<(), MemError> {
        if source.is_empty() {
            return Ok(());
        }
        self.copy(
            destination,
            source.as_ptr().cast(),
            source.len(),
            MEMCPY_HOST_TO_DEVICE,
            "copy host to device",
        )
    }

    pub(super) fn copy_device_to_host(
        &self,
        source: *const c_void,
        output: &mut [u8],
    ) -> Result<(), MemError> {
        if output.is_empty() {
            return Ok(());
        }
        self.copy(
            output.as_mut_ptr().cast(),
            source,
            output.len(),
            MEMCPY_DEVICE_TO_HOST,
            "copy device to host",
        )
    }

    pub(crate) fn copy_device_to_device(
        &self,
        destination: *mut c_void,
        source: *const c_void,
        byte_len: usize,
    ) -> Result<(), MemError> {
        if byte_len == 0 {
            return Ok(());
        }
        self.copy(
            destination,
            source,
            byte_len,
            MEMCPY_DEVICE_TO_DEVICE,
            "copy device memory",
        )
    }

    pub(super) fn free(&self, data: *mut c_void) -> Result<(), MemError> {
        if data.is_null() {
            return Ok(());
        }
        if let Some(mut exported) = self.exported()
            && let Some(&byte_len) = exported.exported.get(&(data as usize))
        {
            // hipFree would wait for pending work on the allocation; do the same
            // before it can be handed out again.
            self.synchronize()?;
            exported.released.push((data as usize, byte_len));
            return Ok(());
        }
        let symbol = self.symbol("hipFree", "cudaFree");
        let function: Symbol<'_, unsafe extern "C" fn(*mut c_void) -> c_int> =
            unsafe { self.load_symbol(symbol)? };
        self.check("free device memory", unsafe { function(data) })
    }

    pub(crate) fn address_range(
        &self,
        data: *const c_void,
    ) -> Result<(*mut c_void, usize), MemError> {
        match self.dialect {
            GpuDialect::Hip => {
                let mut base = std::ptr::null_mut();
                let mut byte_len = 0;
                let function: Symbol<
                    '_,
                    unsafe extern "C" fn(*mut *mut c_void, *mut usize, *const c_void) -> c_int,
                > = unsafe { self.load_symbol("hipMemGetAddressRange")? };
                self.check("query device memory address range", unsafe {
                    function(&mut base, &mut byte_len, data)
                })?;
                Ok((base, byte_len))
            }
            GpuDialect::Cuda => {
                let mut base = 0_u64;
                let mut byte_len = 0;
                let library = self
                    .cuda_driver_library
                    .as_ref()
                    .expect("CUDA GPU API should have loaded the driver library");
                // Modern CUDA headers map cuMemGetAddressRange to this 64-bit ABI symbol.
                let function: Symbol<'_, unsafe extern "C" fn(*mut u64, *mut usize, u64) -> c_int> =
                    unsafe { self.load_symbol_from(library, "cuMemGetAddressRange_v2")? };
                self.check("query device memory address range", unsafe {
                    function(&mut base, &mut byte_len, data as usize as u64)
                })?;
                Ok((base as usize as *mut c_void, byte_len))
            }
        }
    }

    /// Export the allocation at base address `data` of `byte_len` bytes.
    pub(crate) fn ipc_get_mem_handle(
        &self,
        data: *mut c_void,
        byte_len: usize,
    ) -> Result<RawIpcMemHandle, MemError> {
        let mut handle = RawIpcMemHandle {
            bytes: [0; IPC_HANDLE_BYTES],
        };
        let symbol = self.symbol("hipIpcGetMemHandle", "cudaIpcGetMemHandle");
        let function: Symbol<'_, unsafe extern "C" fn(*mut RawIpcMemHandle, *mut c_void) -> c_int> =
            unsafe { self.load_symbol(symbol)? };
        if let Some(mut exported) = self.exported() {
            // Recorded first: a failed export may already have pinned it.
            exported.exported.insert(data as usize, byte_len);
        }
        self.check("export IPC memory handle", unsafe {
            function(&mut handle, data)
        })?;
        Ok(handle)
    }

    pub(crate) fn ipc_open_mem_handle(
        &self,
        handle: RawIpcMemHandle,
    ) -> Result<*mut c_void, MemError> {
        let mut data = std::ptr::null_mut();
        let symbol = self.symbol("hipIpcOpenMemHandle", "cudaIpcOpenMemHandle");
        let function: Symbol<
            '_,
            unsafe extern "C" fn(*mut *mut c_void, RawIpcMemHandle, c_uint) -> c_int,
        > = unsafe { self.load_symbol(symbol)? };
        self.check("open IPC memory handle", unsafe {
            function(&mut data, handle, IPC_LAZY_ENABLE_PEER_ACCESS)
        })?;
        Ok(data)
    }

    pub(crate) fn ipc_close_mem_handle(&self, data: *mut c_void) -> Result<(), MemError> {
        if data.is_null() {
            return Ok(());
        }
        let symbol = self.symbol("hipIpcCloseMemHandle", "cudaIpcCloseMemHandle");
        let function: Symbol<'_, unsafe extern "C" fn(*mut c_void) -> c_int> =
            unsafe { self.load_symbol(symbol)? };
        self.check("close IPC memory handle", unsafe { function(data) })
    }

    /// Architecture of this thread's current device, without HIP target features.
    pub(crate) fn arch(&self) -> Result<String, MemError> {
        // hipDeviceProp_tR0600 is ABI-frozen: 1472 bytes, `gcnArchName` at 1160.
        #[repr(C, align(8))]
        struct Properties {
            _head: [u8; 1160],
            arch: [u8; 256],
            _tail: [u8; 56],
        }
        let get_device: Symbol<'_, unsafe extern "C" fn(*mut c_int) -> c_int> =
            unsafe { self.load_symbol(self.symbol("hipGetDevice", "cudaGetDevice"))? };
        let mut device = 0;
        self.check("get the current device", unsafe { get_device(&mut device) })?;
        if self.dialect == GpuDialect::Cuda {
            let attribute: Symbol<'_, unsafe extern "C" fn(*mut c_int, c_int, c_int) -> c_int> =
                unsafe { self.load_symbol("cudaDeviceGetAttribute")? };
            // cudaDevAttrComputeCapabilityMajor and cudaDevAttrComputeCapabilityMinor.
            let (mut major, mut minor) = (0, 0);
            self.check("get compute capability major", unsafe {
                attribute(&mut major, 75, device)
            })?;
            self.check("get compute capability minor", unsafe {
                attribute(&mut minor, 76, device)
            })?;
            return Ok(format!("sm_{major}{minor}"));
        }
        let get_properties: Symbol<'_, unsafe extern "C" fn(*mut Properties, c_int) -> c_int> =
            unsafe { self.load_symbol("hipGetDevicePropertiesR0600")? };
        let mut properties = Properties {
            _head: [0; 1160],
            arch: [0; 256],
            _tail: [0; 56],
        };
        self.check("get device properties", unsafe {
            get_properties(&mut properties, device)
        })?;
        // `gfx90a:sramecc+:xnack-` names the processor, then its features.
        let name = CStr::from_bytes_until_nul(&properties.arch)
            .ok()
            .and_then(|name| name.to_str().ok())
            .and_then(|name| name.split(':').next())
            .filter(|arch| !arch.is_empty())
            .ok_or(MemError::UnknownDeviceArchitecture)?;
        Ok(name.to_owned())
    }

    /// Keep released exports without handing them out again.
    ///
    /// For processes that run generated code: it frees the memory it is given
    /// with `hipFree` directly, so a reused export could be freed behind this
    /// API's back and its address reallocated with another length.
    pub(crate) fn stop_reusing_exports(&self) {
        if let Some(mut exported) = self.exported() {
            exported.reuse = false;
        }
    }

    fn exported(&self) -> Option<std::sync::MutexGuard<'_, ExportedAllocations>> {
        self.exported
            .as_ref()
            .map(|exported| exported.lock().unwrap_or_else(PoisonError::into_inner))
    }

    pub(crate) fn synchronize(&self) -> Result<(), MemError> {
        let symbol = self.symbol("hipDeviceSynchronize", "cudaDeviceSynchronize");
        let function: Symbol<'_, unsafe extern "C" fn() -> c_int> =
            unsafe { self.load_symbol(symbol)? };
        self.check("synchronize device", unsafe { function() })
    }

    fn copy(
        &self,
        destination: *mut c_void,
        source: *const c_void,
        byte_len: usize,
        kind: c_int,
        operation: &'static str,
    ) -> Result<(), MemError> {
        let symbol = self.symbol("hipMemcpy", "cudaMemcpy");
        let function: Symbol<
            '_,
            unsafe extern "C" fn(*mut c_void, *const c_void, usize, c_int) -> c_int,
        > = unsafe { self.load_symbol(symbol)? };
        self.check(operation, unsafe {
            function(destination, source, byte_len, kind)
        })
    }

    fn symbol(&self, hip: &'static str, cuda: &'static str) -> &'static str {
        match self.dialect {
            GpuDialect::Hip => hip,
            GpuDialect::Cuda => cuda,
        }
    }

    unsafe fn load_symbol<T>(&self, symbol: &'static str) -> Result<Symbol<'_, T>, MemError> {
        unsafe { self.load_symbol_from(&self.runtime_library, symbol) }
    }

    unsafe fn load_symbol_from<'a, T>(
        &self,
        library: &'a Library,
        symbol: &'static str,
    ) -> Result<Symbol<'a, T>, MemError> {
        let symbol_cstr =
            CString::new(symbol).expect("runtime symbol names should not contain NUL");
        unsafe { library.get::<T>(symbol_cstr.as_bytes_with_nul()) }.map_err(|source| {
            MemError::LoadSymbol {
                dialect: self.dialect,
                symbol,
                source,
            }
        })
    }

    fn check(&self, operation: &'static str, status: c_int) -> Result<(), MemError> {
        if status == 0 {
            Ok(())
        } else {
            Err(MemError::GpuOperation {
                dialect: self.dialect,
                operation,
                status,
            })
        }
    }
}

fn load_library(dialect: GpuDialect, tried: Vec<PathBuf>) -> Result<Library, MemError> {
    let mut paths = tried.iter();
    let first = paths
        .next()
        .expect("GPU library candidate list should not be empty");
    let mut last_error = match unsafe { Library::new(first) } {
        Ok(library) => return Ok(library),
        Err(error) => error,
    };
    for path in paths {
        match unsafe { Library::new(path) } {
            Ok(library) => return Ok(library),
            Err(error) => last_error = error,
        }
    }
    Err(MemError::LoadLibrary {
        dialect,
        tried,
        source: last_error,
    })
}

/// Return a small, ordered set of runtime-library locations.
///
/// The bare soname delegates discovery to the platform loader. The remaining
/// paths come from explicitly configured toolkit roots, followed by conventional
/// installation locations; this intentionally performs no filesystem search.
fn runtime_library_fallback_paths(dialect: GpuDialect) -> Vec<PathBuf> {
    let mut paths = Vec::new();
    match dialect {
        GpuDialect::Hip => {
            for variable in ["ROCM_PATH", "HIP_PATH"] {
                if let Some(root) = env::var_os(variable) {
                    let root = PathBuf::from(root);
                    push_unique(&mut paths, root.join("lib/libamdhip64.so"));
                    push_unique(&mut paths, root.join("lib64/libamdhip64.so"));
                }
            }
            push_unique(&mut paths, PathBuf::from("/opt/rocm/lib/libamdhip64.so"));
            push_unique(&mut paths, PathBuf::from("/opt/rocm/lib64/libamdhip64.so"));
        }
        GpuDialect::Cuda => {
            for variable in ["CUDA_PATH", "CUDA_HOME"] {
                if let Some(root) = env::var_os(variable) {
                    let root = PathBuf::from(root);
                    push_unique(&mut paths, root.join("lib64/libcudart.so"));
                    push_unique(&mut paths, root.join("lib/libcudart.so"));
                }
            }
        }
    }
    paths
}

fn push_unique(paths: &mut Vec<PathBuf>, path: PathBuf) {
    if !paths.contains(&path) {
        paths.push(path);
    }
}
