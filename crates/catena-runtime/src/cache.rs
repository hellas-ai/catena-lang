//! Content-addressed native compilation cache. Publication is atomic; every load
//! gets a private library copy (GPU registration state must not be shared by path).
use crate::{Options, Result};
use catena_core::codegen::{Dialect, GeneratedModule};
use sha2::{Digest, Sha256};
use std::{ffi::OsStr, io::Write, path::PathBuf, process::Command};

pub(crate) struct Compiled {
    pub(crate) path: PathBuf,
    pub(crate) _directory: tempfile::TempDir,
}
pub(crate) fn default_directory() -> Option<PathBuf> {
    if std::env::var_os("CATENA_NATIVE_CACHE").as_deref() == Some(OsStr::new("0")) {
        return None;
    }
    std::env::var_os("CATENA_NATIVE_CACHE_DIR")
        .map(PathBuf::from)
        .or_else(|| {
            std::env::var_os("XDG_CACHE_HOME")
                .map(PathBuf::from)
                .or_else(|| std::env::var_os("HOME").map(|p| PathBuf::from(p).join(".cache")))
                .map(|p| p.join("catena/native"))
        })
}
fn field(hash: &mut Sha256, data: &[u8]) {
    hash.update((data.len() as u64).to_le_bytes());
    hash.update(data);
}
fn key(module: &GeneratedModule, command: &Command) -> Result<Option<String>> {
    // Unknown compiler identity disables caching rather than risking a stale hit.
    let compiler = PathBuf::from(command.get_program());
    let compiler = if compiler.components().count() > 1 {
        Some(compiler)
    } else {
        std::env::var_os("PATH").and_then(|path| {
            std::env::split_paths(&path)
                .map(|p| p.join(&compiler))
                .find(|p| p.is_file())
        })
    };
    let Some(compiler) = compiler else {
        return Ok(None);
    };
    let version = Command::new(&compiler).arg("--version").output()?;
    if !version.status.success() {
        return Ok(None);
    }
    let mut hash = Sha256::new();
    field(&mut hash, b"catena-native-owned-v5");
    field(&mut hash, &serde_json::to_vec(module)?);
    field(&mut hash, std::env::consts::ARCH.as_bytes());
    field(&mut hash, std::env::consts::OS.as_bytes());
    field(
        &mut hash,
        compiler.canonicalize()?.as_os_str().as_encoded_bytes(),
    );
    field(&mut hash, &std::fs::read(&compiler)?);
    field(&mut hash, &version.stdout);
    field(&mut hash, &version.stderr);
    field(
        &mut hash,
        std::env::current_dir()?.as_os_str().as_encoded_bytes(),
    );
    for arg in command.get_args() {
        field(&mut hash, arg.as_encoded_bytes());
    }
    // Compiler wrappers and toolkit discovery may depend on the environment.
    let env = std::env::vars_os().collect::<std::collections::BTreeMap<_, _>>();
    for (name, value) in env {
        field(&mut hash, name.as_encoded_bytes());
        field(&mut hash, value.as_encoded_bytes());
    }
    Ok(Some(format!("{:x}", hash.finalize())))
}
pub(crate) fn compile(
    module: &GeneratedModule,
    options: &Options,
    compile: impl FnOnce(Command) -> Result<()>,
) -> Result<Compiled> {
    let directory = tempfile::tempdir()?;
    let source = directory.path().join(if module.dialect == Dialect::Cuda {
        "module.cu"
    } else {
        "module.hip"
    });
    let output = directory.path().join("module.so");
    std::fs::write(&source, &module.source)?;
    let mut command = Command::new(options.compiler.clone().unwrap_or_else(|| {
        if module.dialect == Dialect::Cuda {
            "nvcc".into()
        } else {
            "hipcc".into()
        }
    }));
    command
        .args(&module.compiler_flags)
        .args(&options.compiler_args)
        .arg("-shared");
    if module.dialect == Dialect::Cuda {
        command.args(["-Xcompiler", "-fPIC"]);
    } else {
        command.args(["-fPIC", "-x", "hip"]);
    }
    let cached = match &options.cache_dir {
        Some(root) => key(module, &command)?.map(|key| root.join(format!("{key}.bin"))),
        None => None,
    };
    if let Some(path) = &cached {
        if let Ok(bytes) = std::fs::read(path) {
            // Detect incomplete/corrupted cache entries before loading native code.
            if bytes.len() > 32 && Sha256::digest(&bytes[32..])[..] == bytes[..32] {
                std::fs::write(&output, &bytes[32..])?;
                return Ok(Compiled {
                    path: output,
                    _directory: directory,
                });
            }
        }
    }
    command.arg(&source).arg("-o").arg(&output);
    compile(command)?;
    let bytes = std::fs::read(&output)?;
    if bytes.is_empty() {
        return Err(crate::Error::Compile(
            "compiler produced an empty library".into(),
        ));
    }
    if let Some(path) = cached {
        let root = path.parent().expect("cache file parent");
        std::fs::create_dir_all(root)?;
        let mut staging = tempfile::NamedTempFile::new_in(root)?;
        staging.write_all(&Sha256::digest(&bytes))?;
        staging.write_all(&bytes)?;
        staging.as_file().sync_all()?;
        staging.persist(path)?;
    }
    Ok(Compiled {
        path: output,
        _directory: directory,
    })
}
