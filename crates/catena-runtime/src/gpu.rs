//! Device API loaded independently of generated program libraries.
use crate::{Error, Result};
use catena_core::codegen::Dialect;
use std::{
    ffi::{CStr, c_char, c_void},
    path::{Path, PathBuf},
};

type Status = i32;
type SetDevice = unsafe extern "C" fn(i32) -> Status;
type Allocate = unsafe extern "C" fn(*mut *mut c_void, usize) -> Status;
type Free = unsafe extern "C" fn(*mut c_void) -> Status;
type Copy = unsafe extern "C" fn(*mut c_void, *const c_void, usize, i32) -> Status;
type Fill = unsafe extern "C" fn(*mut c_void, i32, usize) -> Status;
type Sync = unsafe extern "C" fn() -> Status;
type ErrorString = unsafe extern "C" fn(Status) -> *const c_char;

pub(crate) struct Gpu {
    _library: libloading::Library,
    device: i32,
    set_device: SetDevice,
    allocate: Allocate,
    free: Free,
    copy: Copy,
    fill: Fill,
    sync: Sync,
    error: ErrorString,
}
impl Gpu {
    pub(crate) fn load(dialect: Dialect, device: i32, path: Option<&Path>) -> Result<Self> {
        let name = match dialect {
            Dialect::Cuda => "libcudart.so",
            Dialect::Hip => "libamdhip64.so",
        };
        let candidates = if let Some(path) = path {
            vec![path.to_owned()]
        } else {
            let mut paths = vec![PathBuf::from(name)];
            let (variable, fallback, subdirs) = match dialect {
                Dialect::Cuda => (
                    "CUDA_HOME",
                    "/usr/local/cuda",
                    &["lib64", "targets/x86_64-linux/lib"][..],
                ),
                Dialect::Hip => ("ROCM_PATH", "/opt/rocm", &["lib", "lib64"][..]),
            };
            let root = std::env::var_os(variable)
                .map(PathBuf::from)
                .unwrap_or_else(|| fallback.into());
            paths.extend(subdirs.iter().map(|dir| root.join(dir).join(name)));
            paths
        };
        let mut errors = Vec::new();
        let mut loaded = None;
        for path in candidates {
            // SAFETY: the configured GPU runtime is trusted native platform code.
            match unsafe { libloading::Library::new(&path) } {
                Ok(library) => {
                    loaded = Some(library);
                    break;
                }
                Err(e) => errors.push(format!("{}: {e}", path.display())),
            }
        }
        let library = loaded.ok_or_else(|| Error::GpuLibrary(errors.join("; ")))?;
        let prefix = dialect.as_str();
        // SAFETY: CUDA and HIP expose these documented C signatures; the library
        // is retained for every function pointer's lifetime.
        unsafe {
            let gpu = Self {
                device,
                set_device: *library.get(format!("{prefix}SetDevice").as_bytes())?,
                allocate: *library.get(format!("{prefix}Malloc").as_bytes())?,
                free: *library.get(format!("{prefix}Free").as_bytes())?,
                copy: *library.get(format!("{prefix}Memcpy").as_bytes())?,
                fill: *library.get(format!("{prefix}Memset").as_bytes())?,
                sync: *library.get(format!("{prefix}DeviceSynchronize").as_bytes())?,
                error: *library.get(format!("{prefix}GetErrorString").as_bytes())?,
                _library: library,
            };
            gpu.select()?;
            Ok(gpu)
        }
    }
    fn check(&self, operation: &'static str, status: Status) -> Result<()> {
        if status == 0 {
            return Ok(());
        }
        // SAFETY: error strings are static storage in the retained GPU library.
        let message = unsafe { (self.error)(status) };
        let message = if message.is_null() {
            format!("GPU error {status}")
        } else {
            unsafe { CStr::from_ptr(message) }
                .to_string_lossy()
                .into_owned()
        };
        Err(Error::Gpu {
            operation,
            code: status,
            message,
        })
    }
    pub(crate) fn select(&self) -> Result<()> {
        self.check("SetDevice", unsafe { (self.set_device)(self.device) })
    }
    pub(crate) fn synchronize(&self) -> Result<()> {
        self.check("DeviceSynchronize", unsafe { (self.sync)() })
    }
    pub(crate) fn allocate(&self, bytes: usize) -> Result<*mut c_void> {
        self.select()?;
        if bytes == 0 {
            return Ok(std::ptr::null_mut());
        }
        let mut pointer = std::ptr::null_mut();
        self.check("Malloc", unsafe { (self.allocate)(&mut pointer, bytes) })?;
        if pointer.is_null() {
            return Err(Error::Memory("GPU allocator returned null".into()));
        }
        if let Err(error) = self
            .check("Memset", unsafe { (self.fill)(pointer, 0, bytes) })
            .and_then(|_| self.synchronize())
        {
            if let Err(cleanup) = self.free(pointer) {
                eprintln!("catena-runtime: allocation cleanup failed: {cleanup}");
            }
            return Err(error);
        }
        Ok(pointer)
    }
    pub(crate) fn free(&self, pointer: *mut c_void) -> Result<()> {
        if pointer.is_null() {
            return Ok(());
        }
        self.select()?;
        self.check("Free", unsafe { (self.free)(pointer) })
    }
    pub(crate) fn copy(
        &self,
        dst: *mut c_void,
        src: *const c_void,
        bytes: usize,
        upload: bool,
    ) -> Result<()> {
        self.select()?;
        if bytes == 0 {
            return Ok(());
        }
        self.check("Memcpy", unsafe {
            (self.copy)(dst, src, bytes, if upload { 1 } else { 2 })
        })?;
        self.synchronize()
    }
}
