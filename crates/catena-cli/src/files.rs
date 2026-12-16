//! Artifact input and atomic, non-overwriting output.
use catena_core::{MAX_EXPORT, Result};
use std::{
    fs::File,
    io::{Read, Write},
    path::Path,
};

pub fn read_export(path: &Path) -> Result<Vec<u8>> {
    let mut bytes = Vec::new();
    File::open(path)?
        .take(MAX_EXPORT + 1)
        .read_to_end(&mut bytes)?;
    if bytes.is_empty() || bytes.len() as u64 > MAX_EXPORT {
        return Err("export must be nonempty and within the core's export size limit".into());
    }
    Ok(bytes)
}

pub fn write(path: Option<&Path>, bytes: &[u8]) -> Result<()> {
    match path {
        Some(path) => {
            let parent = path
                .parent()
                .filter(|p| !p.as_os_str().is_empty())
                .unwrap_or(Path::new("."));
            let mut staged = tempfile::NamedTempFile::new_in(parent)?;
            staged.write_all(bytes)?;
            staged.as_file().sync_all()?;
            staged
                .persist_noclobber(path)
                .map_err(|error| error.error)?;
        }
        None => {
            let mut stdout = std::io::stdout().lock();
            stdout.write_all(bytes)?;
            stdout.flush()?;
        }
    }
    Ok(())
}
