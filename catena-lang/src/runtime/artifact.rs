//! Compile generated GPU C++ code to a shared object file.

use std::{
    ffi::OsString,
    fs, io,
    path::{Path, PathBuf},
    process::{Command, ExitStatus},
};

use sha2::{Digest, Sha256};
use thiserror::Error;

use super::{GpuDialect, RuntimeModule};

#[derive(Debug, Error)]
pub enum ArtifactError {
    #[error("native module {key} for {arch} was not precompiled")]
    NotPrecompiled { key: String, arch: String },
    #[error("invalid {dialect:?} native target {arch}")]
    InvalidTarget { dialect: GpuDialect, arch: String },
    #[error("native module I/O failed: {0}")]
    TempDir(#[from] std::io::Error),
    #[error("GPU compiler `{compiler}` is unavailable: {source}")]
    CompilerUnavailable {
        compiler: String,
        #[source]
        source: std::io::Error,
    },
    #[error("GPU compilation with `{compiler}` failed with status {status}: {stderr}")]
    CompilerFailed {
        compiler: String,
        status: ExitStatus,
        stderr: String,
    },
}

/// Trusted, read-only native module directories in lookup order. A provider
/// with compilation disabled never reads the writable development cache.
#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct NativeConfig {
    pub stores: Vec<PathBuf>,
    pub compile: bool,
}

fn compile_enabled() -> bool {
    std::env::var_os("CATENA_NATIVE_COMPILE").is_none_or(|v| v != "0")
}

impl NativeConfig {
    pub fn from_env() -> Self {
        Self {
            stores: std::env::var_os("CATENA_NATIVE_STORE")
                .map(|paths| {
                    std::env::split_paths(&paths)
                        .filter(|p| !p.as_os_str().is_empty())
                        .collect()
                })
                .unwrap_or_default(),
            compile: compile_enabled(),
        }
    }

    fn lookup(&self, key: &str, arch: &str) -> Result<Option<PathBuf>, ArtifactError> {
        for dir in &self.stores {
            let path = dir.join(format!("{key}.so"));
            match fs::metadata(&path) {
                Ok(metadata) if metadata.is_file() => return Ok(Some(path)),
                Ok(_) => {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        format!("{} is not a file", path.display()),
                    )
                    .into());
                }
                Err(e) if e.kind() == io::ErrorKind::NotFound => continue,
                Err(e) => return Err(e.into()),
            }
        }
        if !self.compile || !compile_enabled() {
            return Err(ArtifactError::NotPrecompiled {
                key: key.into(),
                arch: arch.into(),
            });
        }
        Ok(None)
    }
}

#[derive(Debug)]
pub(super) struct SharedObject {
    _build_dir: Option<tempfile::TempDir>,
    path: PathBuf,
}

impl SharedObject {
    pub(super) fn path(&self) -> &Path {
        &self.path
    }
}

#[derive(Clone, Copy, Debug)]
struct NativeTarget<'a> {
    dialect: GpuDialect,
    arch: &'a str,
}

impl RuntimeModule {
    fn keyed_target<'a>(&self, arch: &'a str) -> Result<(NativeTarget<'a>, String), ArtifactError> {
        let valid = match self.dialect {
            GpuDialect::Hip => arch
                .strip_prefix("gfx")
                .is_some_and(|n| !n.is_empty() && n.bytes().all(|c| c.is_ascii_hexdigit())),
            GpuDialect::Cuda => arch
                .strip_prefix("sm_")
                .and_then(|n| n.parse::<u32>().ok())
                .is_some_and(|sm| {
                    (!self.source.contains("// CATENA_CUDA_ARCH=sm_120a") || sm == 120)
                        && (!self.source.contains("// CATENA_CUDA_MIN_SM=89") || sm >= 89)
                }),
        };
        if !valid {
            return Err(ArtifactError::InvalidTarget {
                dialect: self.dialect,
                arch: arch.into(),
            });
        }
        let target = NativeTarget {
            dialect: self.dialect,
            arch,
        };
        Ok((
            target,
            native_key(self.source.as_bytes(), target, NATIVE_CACHE_VERSION),
        ))
    }

    /// The key used by the runtime on a device with this architecture.
    pub fn native_key(&self, arch: &str) -> Result<String, ArtifactError> {
        Ok(self.keyed_target(arch)?.1)
    }

    /// Build the rendered module for an explicit target without opening a GPU.
    /// Always use the selected toolchain, independent of the development cache.
    pub fn precompile(&self, arch: &str, store: &Path) -> Result<PathBuf, ArtifactError> {
        let (target, key) = self.keyed_target(arch)?;
        if !compile_enabled() {
            return Err(ArtifactError::NotPrecompiled {
                key,
                arch: arch.into(),
            });
        }
        fs::create_dir_all(store)?;
        let path = store.join(format!("{key}.so"));
        let object = build(
            &self.source,
            target,
            &key,
            Command::new(gpu_compiler(self.dialect)),
            None,
        )?;
        let tmp = tempfile::NamedTempFile::new_in(store)?;
        fs::copy(object.path(), tmp.path())?;
        tmp.persist(&path).map_err(io::Error::other)?;
        Ok(path)
    }

    pub(super) fn shared_object(
        &self,
        arch: &str,
        native: &NativeConfig,
    ) -> Result<SharedObject, ArtifactError> {
        let (target, key) = self.keyed_target(arch)?;
        if let Some(path) = native.lookup(&key, arch)? {
            diagnostic(&key, "store hit");
            return Ok(SharedObject {
                _build_dir: None,
                path,
            });
        }
        build(
            &self.source,
            target,
            &key,
            Command::new(gpu_compiler(self.dialect)),
            native_cache_root(),
        )
    }
}

fn build(
    source: &str,
    target: NativeTarget<'_>,
    key: &str,
    command: Command,
    cache: Option<PathBuf>,
) -> Result<SharedObject, ArtifactError> {
    let dir = tempfile::Builder::new()
        .prefix("catena-module-")
        .tempdir()?;
    let module_path = dir.path().join(match target.dialect {
        GpuDialect::Hip => "module.cpp",
        GpuDialect::Cuda => "module.cu",
    });
    let path = dir.path().join("module.so");
    let compile = || {
        fs::write(&module_path, source)?;
        compile_uncached(&module_path, &path, target, key, command)
    };
    if let Some(root) = cache {
        compile_cached(&root, key, &path, compile)?;
    } else {
        compile()?;
    }
    Ok(SharedObject {
        _build_dir: Some(dir),
        path,
    })
}

fn compile_uncached(
    module_path: &Path,
    so_path: &Path,
    target: NativeTarget<'_>,
    key: &str,
    mut command: Command,
) -> Result<(), ArtifactError> {
    let compiler_display = command.get_program().to_string_lossy().into_owned();
    command.arg("-shared").arg("-O2");
    match target.dialect {
        GpuDialect::Hip => {
            let arch = target.arch;
            command
                // Name the target: otherwise hipcc runs rocm_agent_enumerator,
                // which needs python and a visible GPU, and falls back to gfx906.
                .arg(format!("--offload-arch={arch}"))
                // Clang otherwise hashes the temporary source path into __hip_cuid.
                .arg(format!("-cuid={key}"))
                .arg("-fPIC")
                .arg("--std=c++17")
                // Keep multiply/add as separately rounded operations. This prevents a
                // future generated `a * b + c` expression from being contracted to FMA.
                .arg("-ffp-contract=off")
                // This is the default, but keep it explicit because reproducibility
                // depends on avoiding reassociation and other fast-math transforms.
                .arg("-fno-fast-math");
        }
        GpuDialect::Cuda => {
            command
                // Drop local symbols, including nvcc's PID-based intermediate filename.
                .arg("-Xlinker=-x")
                .arg("-Xcompiler")
                .arg("-fPIC")
                .arg("--std=c++17")
                // The NVFP4 instruction needs an architecture-specific cubin.
                .arg({
                    let source = fs::read_to_string(module_path)?;
                    if source.contains("// CATENA_CUDA_ARCH=sm_120a") {
                        "-gencode=arch=compute_120a,code=sm_120a".to_owned()
                    } else {
                        format!("-arch={}", target.arch)
                    }
                })
                // Match the no-FMA intent for generated arithmetic.
                .arg("--fmad=false");
        }
    }
    let output = command
        .arg(module_path)
        .arg("-o")
        .arg(so_path)
        .output()
        .map_err(|source| ArtifactError::CompilerUnavailable {
            compiler: compiler_display.clone(),
            source,
        })?;

    if !output.status.success() {
        return Err(ArtifactError::CompilerFailed {
            compiler: compiler_display,
            status: output.status,
            stderr: String::from_utf8_lossy(&output.stderr).trim().to_string(),
        });
    }

    Ok(())
}

// v4 also binds CUDA modules to the selected compute capability.
const NATIVE_CACHE_VERSION: &[u8] = b"catena-native-v4";

fn native_key(source: &[u8], target: NativeTarget<'_>, version: &[u8]) -> String {
    let mut hash = Sha256::new();
    hash.update((version.len() as u64).to_le_bytes());
    hash.update(version);
    hash.update([match target.dialect {
        GpuDialect::Hip => 0,
        GpuDialect::Cuda => 1,
    }]);
    hash.update((target.arch.len() as u64).to_le_bytes());
    hash.update(target.arch);
    hash.update(source);
    format!("{:x}", hash.finalize())
}

fn native_cache_root() -> Option<PathBuf> {
    if std::env::var_os("CATENA_GPU_CACHE").is_some_and(|v| v == "0")
        || std::env::var_os("CATENA_NATIVE_CACHE").is_some_and(|v| v == "0")
    {
        return None;
    }
    super::module_cache::cache_root().map(|root| root.join("native"))
}

fn diagnostic(key: &str, state: &str) {
    if std::env::var_os("CATENA_COMPILE_TIMINGS").is_some() {
        eprintln!("[compile] Native cache {state}: {key}");
    }
}

fn compile_cached(
    root: &Path,
    key: &str,
    so_path: &Path,
    build: impl FnOnce() -> Result<(), ArtifactError>,
) -> Result<(), ArtifactError> {
    let guard = (|| -> io::Result<fs::File> {
        fs::create_dir_all(root)?;
        let file = fs::OpenOptions::new()
            .create(true)
            .truncate(false)
            .read(true)
            .write(true)
            .open(root.join(format!("{key}.lock")))?;
        file.lock()?;
        Ok(file)
    })();
    let _guard = match guard {
        Ok(guard) => guard,
        Err(error) => {
            diagnostic(key, &format!("unavailable: {error}"));
            return build();
        }
    };
    let cached_path = root.join(format!("{key}.so"));
    match fs::copy(&cached_path, so_path) {
        Ok(_) => {
            diagnostic(key, "hit");
            return Ok(());
        }
        Err(error) if error.kind() == io::ErrorKind::NotFound => diagnostic(key, "miss"),
        Err(error) => diagnostic(key, &format!("could not read, compiling: {error}")),
    }
    build()?;
    let stored = (|| -> io::Result<()> {
        let tmp = tempfile::NamedTempFile::new_in(root)?;
        fs::copy(so_path, tmp.path())?;
        tmp.persist(cached_path).map_err(io::Error::other)?;
        Ok(())
    })();
    if let Err(error) = stored {
        diagnostic(key, &format!("could not store: {error}"));
    }
    Ok(())
}

fn gpu_compiler(dialect: GpuDialect) -> OsString {
    match dialect {
        GpuDialect::Hip => OsString::from("hipcc"),
        GpuDialect::Cuda => OsString::from("nvcc"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Fixture {
        dir: tempfile::TempDir,
        compiler: PathBuf,
        source: PathBuf,
        cache: PathBuf,
    }

    impl Fixture {
        fn new() -> Self {
            let dir = tempfile::tempdir().unwrap();
            let compiler = dir.path().join("compiler");
            fs::write(
                &compiler,
                r#"#!/bin/sh
echo compile >> "$0.calls"
echo "$@" >> "$0.args"
if [ -f "$0.fail" ]; then
    echo 'deliberate failure' >&2
    exit 1
fi
while [ "$#" -gt 0 ]; do
    case "$1" in
        *.cpp|*.cu) source="$1" ;;
        -o) shift; output="$1" ;;
    esac
    shift
done
cat "$source" > "$output"
"#,
            )
            .unwrap();
            let source = dir.path().join("input.cpp");
            fs::write(&source, b"generated source").unwrap();
            let cache = dir.path().join("native");
            Self {
                dir,
                compiler,
                source,
                cache,
            }
        }

        fn command(&self) -> Command {
            let mut command = Command::new("/bin/sh");
            command.arg(&self.compiler);
            command
        }

        fn compile(&self) -> Result<SharedObject, ArtifactError> {
            self.compile_for(GFX1151)
        }

        fn compile_for(&self, target: NativeTarget<'_>) -> Result<SharedObject, ArtifactError> {
            let source = fs::read_to_string(&self.source)?;
            let key = native_key(source.as_bytes(), target, NATIVE_CACHE_VERSION);
            build(
                &source,
                target,
                &key,
                self.command(),
                Some(self.cache.clone()),
            )
        }

        fn last_args(&self) -> String {
            fs::read_to_string(self.compiler.with_extension("args"))
                .unwrap()
                .lines()
                .last()
                .unwrap()
                .to_owned()
        }

        fn calls(&self) -> usize {
            fs::read_to_string(self.compiler.with_extension("calls"))
                .unwrap()
                .lines()
                .count()
        }
    }

    const SM89: NativeTarget<'static> = NativeTarget {
        dialect: GpuDialect::Cuda,
        arch: "sm_89",
    };
    const GFX1151: NativeTarget<'static> = NativeTarget {
        dialect: GpuDialect::Hip,
        arch: "gfx1151",
    };
    const GFX1100: NativeTarget<'static> = NativeTarget {
        dialect: GpuDialect::Hip,
        arch: "gfx1100",
    };

    #[test]
    fn hip_compiles_for_the_named_arch() {
        // Without a target, hipcc asks rocm_agent_enumerator, which needs
        // python and a visible GPU, and otherwise falls back to gfx906.
        let fixture = Fixture::new();
        fixture.compile_for(GFX1151).unwrap();
        let args = fixture.last_args();
        assert!(
            args.split(' ').any(|arg| arg == "--offload-arch=gfx1151"),
            "{args}"
        );
        let key = native_key(b"generated source", GFX1151, NATIVE_CACHE_VERSION);
        assert!(args.contains(&format!("-cuid={key}")));
        fixture.compile_for(SM89).unwrap();
        assert!(fixture.last_args().contains("-arch=sm_89"));
        assert!(fixture.last_args().contains("-Xlinker=-x"));
        assert!(!fixture.last_args().contains("-cuid="));
        assert!(!fixture.last_args().contains("--offload-arch"));
    }

    #[test]
    fn native_cache_separates_arches() {
        assert_ne!(
            native_key(b"source", GFX1151, NATIVE_CACHE_VERSION),
            native_key(b"source", GFX1100, NATIVE_CACHE_VERSION)
        );
        // A module built for one GPU must not be served to another.
        let fixture = Fixture::new();
        fixture.compile_for(GFX1151).unwrap();
        fixture.compile_for(GFX1100).unwrap();
        assert_eq!(fixture.calls(), 2);
        fixture.compile_for(GFX1151).unwrap();
        assert_eq!(fixture.calls(), 2);
    }

    #[test]
    fn warm_load_skips_compiler_and_uses_private_paths() {
        let fixture = Fixture::new();
        let first = fixture.compile().unwrap();
        let second = fixture.compile().unwrap();
        assert_eq!(fixture.calls(), 1);
        assert_ne!(first.path(), second.path());
        assert_eq!(
            fs::read(first.path()).unwrap(),
            fs::read(second.path()).unwrap()
        );
        drop(first);
        assert_eq!(fs::read(second.path()).unwrap(), b"generated source");

        fs::write(&fixture.source, b"changed source").unwrap();
        let changed = fixture.compile().unwrap();
        assert_eq!(fixture.calls(), 2);
        assert_eq!(fs::read(changed.path()).unwrap(), b"changed source");
        fixture.compile_for(SM89).unwrap();
        assert_eq!(fixture.calls(), 3);
        assert_ne!(
            native_key(b"source", GFX1151, NATIVE_CACHE_VERSION),
            native_key(b"source", GFX1151, b"next-version")
        );
    }

    #[test]
    fn competing_requests_compile_once() {
        let fixture = Fixture::new();
        std::thread::scope(|scope| {
            for _ in 0..4 {
                let fixture = &fixture;
                scope.spawn(move || {
                    fixture.compile().unwrap();
                });
            }
        });
        assert_eq!(fixture.calls(), 1);
    }

    #[test]
    fn failures_retry_and_unavailable_storage_or_disabled_cache_still_compile() {
        let mut fixture = Fixture::new();
        let fail = fixture.compiler.with_extension("fail");
        fs::write(&fail, b"").unwrap();
        for _ in 0..2 {
            assert!(matches!(
                fixture.compile(),
                Err(ArtifactError::CompilerFailed { .. })
            ));
        }
        assert_eq!(fixture.calls(), 2);
        assert!(
            !fs::read_dir(&fixture.cache).unwrap().any(|p| p
                .unwrap()
                .path()
                .extension()
                .is_some_and(|ext| ext == "so"))
        );
        fs::remove_file(fail).unwrap();
        fixture.compile().unwrap();
        assert_eq!(fixture.calls(), 3);

        fixture.cache = fixture.dir.path().join("file");
        fs::write(&fixture.cache, b"not a directory").unwrap();
        fixture.compile().unwrap();
        assert_eq!(fixture.calls(), 4);
        let key = native_key(b"generated source", GFX1151, NATIVE_CACHE_VERSION);
        for _ in 0..2 {
            build("generated source", GFX1151, &key, fixture.command(), None).unwrap();
        }
        assert_eq!(fixture.calls(), 6);
    }

    #[cfg(unix)]
    #[test]
    fn offline_modules_load_in_place_and_misses_never_compile() {
        use std::os::unix::fs::PermissionsExt;
        const CHILD: &str = "CATENA_TEST_NATIVE_DIR";
        if let Some(dir) = std::env::var_os(CHILD) {
            let dir = PathBuf::from(dir);
            let native = NativeConfig::from_env();
            for (dialect, arch) in [(GpuDialect::Hip, "gfx1151"), (GpuDialect::Cuda, "sm_89")] {
                let module = RuntimeModule::new(dialect, "generated source", []);
                let key = module.native_key(arch).unwrap();
                let store = dir.join("store");
                let path = store.join(format!("{key}.so"));
                if native.compile {
                    assert_eq!(module.precompile(arch, &store).unwrap(), path);
                    let jit = module.shared_object(arch, &native).unwrap();
                    assert_ne!(jit.path(), path);
                    assert_eq!(fs::read(jit.path()).unwrap(), fs::read(&path).unwrap());
                    assert!(dir.join("native").join(format!("{key}.so")).exists());
                } else {
                    assert_eq!(module.shared_object(arch, &native).unwrap().path(), path);
                    let cold = RuntimeModule::new(dialect, "different source", []);
                    assert!(matches!(
                        cold.shared_object(arch, &native),
                        Err(ArtifactError::NotPrecompiled { .. })
                    ));
                    fs::remove_file(path).unwrap();
                    // Even a warm writable cache must not supply provider code.
                    assert!(matches!(
                        module.shared_object(arch, &native),
                        Err(ArtifactError::NotPrecompiled { key: k, arch: a }) if k == key && a == arch
                    ));
                }
            }
            return;
        }
        let fixture = Fixture::new();
        let dir = fixture.dir.path();
        for name in ["hipcc", "nvcc"] {
            let path = dir.join(name);
            fs::copy(&fixture.compiler, &path).unwrap();
            fs::set_permissions(&path, fs::Permissions::from_mode(0o755)).unwrap();
        }
        let path = std::env::join_paths(
            std::iter::once(dir.to_owned())
                .chain(std::env::split_paths(&std::env::var_os("PATH").unwrap())),
        )
        .unwrap();
        for compile in ["1", "0"] {
            let mut child = Command::new(std::env::current_exe().unwrap());
            child.args(["--exact", "runtime::artifact::tests::offline_modules_load_in_place_and_misses_never_compile"])
                .env("PATH", &path)
                .env("CATENA_GPU_CACHE_DIR", dir)
                .env("CATENA_GPU_CACHE", "1").env("CATENA_NATIVE_CACHE", "1")
                .env_remove("CATENA_NATIVE_STORE")
                .env("CATENA_NATIVE_COMPILE", compile)
                .env(CHILD, dir);
            if compile == "0" {
                child.env(
                    "CATENA_NATIVE_STORE",
                    std::env::join_paths([dir.join("empty"), dir.join("store")]).unwrap(),
                );
            }
            assert!(child.status().unwrap().success());
            for name in ["hipcc", "nvcc"] {
                let calls = fs::read_to_string(dir.join(format!("{name}.calls"))).unwrap();
                assert_eq!(calls.lines().count(), 2);
            }
        }
    }

    #[test]
    fn environment_switches() {
        const CHILD: &str = "CATENA_TEST_NATIVE_CACHE_ENABLED";
        if let Some(expected) = std::env::var_os(CHILD) {
            let root = native_cache_root();
            assert_eq!(root.is_some(), expected == "1");
            if let Some(root) = root {
                assert_eq!(
                    root,
                    PathBuf::from(std::env::var_os("CATENA_GPU_CACHE_DIR").unwrap()).join("native")
                );
            }
            return;
        }
        let dir = tempfile::tempdir().unwrap();
        for (global, native, hex, enabled) in [
            ("1", "1", "1", "1"),
            ("0", "1", "1", "0"),
            ("1", "0", "1", "0"),
            ("1", "1", "0", "1"),
        ] {
            let output = Command::new(std::env::current_exe().unwrap())
                .args(["--exact", "runtime::artifact::tests::environment_switches"])
                .env("CATENA_GPU_CACHE_DIR", dir.path())
                .env("CATENA_GPU_CACHE", global)
                .env("CATENA_NATIVE_CACHE", native)
                .env("CATENA_HEX_CACHE", hex)
                .env(CHILD, enabled)
                .output()
                .unwrap();
            assert!(
                output.status.success(),
                "{}",
                String::from_utf8_lossy(&output.stdout)
            );
        }
    }
}
