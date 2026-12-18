//! CLI packaging for readable generated modules; core/runtime types stay unchanged.
use catena_core::{GeneratedModule, Result};
use std::path::Path;

pub fn write(path: &Path, module: &GeneratedModule) -> Result<()> {
    let parent = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    let staged = tempfile::tempdir_in(parent)?;
    let filename = format!(
        "source.{}",
        match module.dialect {
            catena_core::codegen::Dialect::Cuda => "cu",
            catena_core::codegen::Dialect::Hip => "hip",
        }
    );
    let mut meta = serde_json::to_value(module)?;
    meta.as_object_mut().unwrap().remove("source");
    meta["source_file"] = filename.clone().into();
    let mut bytes = serde_json::to_vec_pretty(&meta)?;
    bytes.push(b'\n');
    std::fs::write(staged.path().join("meta.json"), bytes)?;
    std::fs::write(staged.path().join(filename), &module.source)?;
    publish_directory(staged.path(), path)?;
    Ok(())
}

pub(crate) fn publish_directory(staged: &Path, path: &Path) -> Result<()> {
    match rustix::fs::renameat_with(
        rustix::fs::CWD,
        staged,
        rustix::fs::CWD,
        path,
        rustix::fs::RenameFlags::NOREPLACE,
    ) {
        Ok(()) => Ok(()),
        Err(error)
            if matches!(
                error,
                rustix::io::Errno::INVAL | rustix::io::Errno::NOSYS | rustix::io::Errno::OPNOTSUPP
            ) =>
        {
            // Some filesystems lack rename-with-no-replace. Reserve the destination
            // exclusively, then replace our empty directory with the completed artifact.
            // Readers may briefly see an empty directory on this fallback path.
            std::fs::create_dir(path)?;
            if let Err(error) = std::fs::rename(staged, path) {
                let _ = std::fs::remove_dir(path);
                return Err(error.into());
            }
            Ok(())
        }
        Err(error) => Err(error.into()),
    }
}

pub fn read(path: &Path) -> Result<GeneratedModule> {
    if !path.is_dir() {
        let document = catena_core::parse_json(&std::fs::read(path)?)?;
        return Ok(serde_json::from_value(
            document.get("runtime_module").unwrap_or(&document).clone(),
        )?);
    }
    let mut meta = catena_core::parse_json(&std::fs::read(path.join("meta.json"))?)?;
    if meta.get("source").is_some() {
        return Err("directory metadata must use source_file, not embedded source".into());
    }
    let filename = meta
        .get("source_file")
        .and_then(|v| v.as_str())
        .ok_or("missing source_file in meta.json")?;
    // A package is self-contained; never follow a path or symlink outside it.
    if !matches!(filename, "source.cu" | "source.hip") {
        return Err("source_file must be source.cu or source.hip".into());
    }
    let root = path.canonicalize()?;
    let source = root.join(filename).canonicalize()?;
    if source.parent() != Some(root.as_path()) {
        return Err("source_file must remain inside the module directory".into());
    }
    meta["source"] = std::fs::read_to_string(source)?.into();
    meta.as_object_mut().unwrap().remove("source_file");
    Ok(serde_json::from_value(meta)?)
}

#[cfg(test)]
mod tests {
    use super::*;
    use catena_core::codegen::Dialect;

    #[test]
    fn roundtrip_both_dialects_and_refuse_existing_directories() {
        let root = tempfile::tempdir().unwrap();
        for dialect in [Dialect::Cuda, Dialect::Hip] {
            let module = GeneratedModule {
                schema_version: 7,
                dialect,
                source: "// readable source\n".into(),
                compiler_flags: vec!["-O2".into()],
                functions: vec![],
                memory_identities: Default::default(),
            };
            let path = root.path().join(dialect.as_str());
            write(&path, &module).unwrap();
            let meta: serde_json::Value =
                serde_json::from_slice(&std::fs::read(path.join("meta.json")).unwrap()).unwrap();
            assert!(meta.get("source").is_none());
            assert_eq!(
                serde_json::to_value(read(&path).unwrap()).unwrap(),
                serde_json::to_value(&module).unwrap()
            );
            assert!(write(&path, &module).is_err());
            let empty = root.path().join(format!("empty-{}", dialect.as_str()));
            std::fs::create_dir(&empty).unwrap();
            assert!(write(&empty, &module).is_err());
            assert_eq!(std::fs::read_dir(empty).unwrap().count(), 0);
            let mut bad = meta;
            bad["source_file"] = "../outside.cu".into();
            std::fs::write(path.join("meta.json"), serde_json::to_vec(&bad).unwrap()).unwrap();
            assert!(read(&path).is_err());
        }
    }
}
