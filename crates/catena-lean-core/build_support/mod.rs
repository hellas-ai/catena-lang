//! Build the bundled backend using only inputs owned by this crate.
type Error = Box<dyn std::error::Error>;
pub fn lean_version() -> &'static str {
    include_str!("../lean/lean-toolchain")
        .trim()
        .strip_prefix("leanprover/lean4:v")
        .expect("expected a pinned Lean release")
}
use sha2::{Digest, Sha256};
use std::{path::Path, process::Command};
pub const LIBRARIES: &[&str] = &[
    "LeanExport",
    "Lean",
    "Std",
    "Init",
    "leanrt",
    "leancpp",
    "leanmanifest",
    "cadical",
    "c++",
    "c++abi",
    "gmp",
    "uv",
    "ssl",
    "crypto",
];
pub fn digest(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}
fn command(tc: &Path, project: &Path, bin: &str, args: &[&str]) -> Command {
    let mut c = Command::new(tc.join("bin").join(bin));
    c.current_dir(project)
        .args(args)
        .env("LEAN_ABORT_ON_PANIC", "1");
    c
}
pub fn trusted_environment(
    tc: &Path,
    project: &Path,
    run: &mut impl FnMut(Command) -> Result<Vec<u8>, Error>,
) -> Result<Vec<u8>, Error> {
    let version = lean_version();
    let v = run(command(tc, project, "lean", &["--version"]))?;
    if !String::from_utf8_lossy(&v).starts_with(&format!("Lean (version {version},")) {
        return Err(format!("expected a trusted Lean {version} installation").into());
    }
    run(command(
        tc,
        project,
        "lake",
        &["--keep-toolchain", "build", "CatenaLean"],
    ))?;
    let config: serde_json::Value =
        serde_json::from_slice(&std::fs::read(project.join("trusted-environment.json"))?)?;
    let mut roots = Vec::new();
    for field in [
        "verification_contract_declarations",
        "always_exported_declarations",
    ] {
        roots.extend(serde_json::from_value::<Vec<String>>(
            config[field].clone(),
        )?);
    }
    let mut c = command(tc, project, "lake", &["--keep-toolchain", "env"]);
    c.arg(tc.join("bin/leanexport"))
        .args(["CatenaLean", "--"])
        .args(&roots);
    let bytes = run(c)?;
    if bytes.is_empty() {
        return Err("empty trusted environment".into());
    }
    Ok(bytes)
}
pub fn build(
    tc: &Path,
    source: &Path,
    out: &Path,
    run: &mut impl FnMut(Command) -> Result<Vec<u8>, Error>,
) -> Result<(), Error> {
    std::fs::create_dir_all(out)?;
    let staged = out.join("lean");
    sync_sources(&source.join("lean"), &staged)?;
    let project = staged.as_path();
    let trusted_environment = trusted_environment(tc, project, run)?;
    run(command(
        tc,
        project,
        "lake",
        &["--keep-toolchain", "build", "CatenaLean:static"],
    ))?;
    let archive = std::fs::read(project.join(".lake/build/lib/libcatena__lean_CatenaLean.a"))?;
    std::fs::write(out.join("libcatena__lean_CatenaLean.a"), &archive)?;
    std::fs::write(out.join("trusted-environment.ndjson"), &trusted_environment)?;
    std::fs::write(
        out.join("core.h"),
        &std::fs::read(source.join("native/core.h"))?,
    )?;
    std::fs::write(
        out.join("shim.c"),
        &std::fs::read(source.join("native/shim.c"))?,
    )?;
    // Fixed bytes owned by this bundle; the request API cannot replace them.
    let config = std::fs::read(project.join("trusted-environment.json"))?;
    let mut embedded = String::new();
    for (name, bytes) in [
        ("catena_trusted_environment", &trusted_environment),
        ("catena_trusted_environment_config_bytes", &config),
    ] {
        use std::fmt::Write;
        writeln!(&mut embedded, "static const unsigned char {name}[] = {{").unwrap();
        for chunk in bytes.chunks(64) {
            for byte in chunk {
                write!(&mut embedded, "{byte},").unwrap();
            }
            embedded.push('\n');
        }
        embedded.push_str("};\n");
    }
    std::fs::write(out.join("trusted-environment.h"), embedded)?;
    let mut c = Command::new("cc");
    if std::env::var_os("CARGO_FEATURE_TEST_SUPPORT").is_some() {
        c.arg("-DCATENA_TEST_SUPPORT");
    }
    c.args(["-O2", "-fPIC", "-c"])
        .arg(out.join("shim.c"))
        .arg("-I")
        .arg(tc.join("include"))
        .arg("-o")
        .arg(out.join("shim.o"));
    run(c)?;
    let mut c = Command::new("ar");
    c.arg("crs")
        .arg(out.join("libcatena_shim.a"))
        .arg(out.join("shim.o"));
    run(c)?;
    let mut libraries = serde_json::Map::new();
    for lib in LIBRARIES {
        let filename = format!("lib{lib}.a");
        let path = [
            tc.join("lib/lean").join(&filename),
            tc.join("lib").join(&filename),
        ]
        .into_iter()
        .find(|p| p.exists())
        .ok_or_else(|| format!("missing {filename}"))?;
        libraries.insert(filename, serde_json::json!(digest(&std::fs::read(path)?)));
    }
    let identity = serde_json::json!({
        "archive_sha256": digest(&archive),
        "shim_sha256": digest(&std::fs::read(out.join("libcatena_shim.a"))?),
        "trusted_environment_sha256": digest(&trusted_environment), "runtime_libraries": libraries,
        "header_sha256": digest(&std::fs::read(out.join("core.h"))?),
        "source_files": source_files(source)?,
        "lean_version": lean_version(), "target": std::env::var("TARGET")?,

    });
    let manifest = serde_json::json!({
        "manifest_version": 1, "abi_version": 1, "implementation": "lean", "build_sha256": digest(&serde_json::to_vec(&identity)?),
        "identity": identity,
        "link": {"static_libraries": LIBRARIES, "system_libraries": ["m", "dl", "pthread"],
                 "toolchain_required_at_link_time": true},
    });
    std::fs::write(
        out.join("manifest.json"),
        serde_json::to_vec_pretty(&manifest)?,
    )?;
    Ok(())
}

// Keep Lake's incremental cache, but synchronize additions, changes and deletions.
fn sync_sources(source: &Path, target: &Path) -> Result<(), Error> {
    std::fs::create_dir_all(target)?;
    for entry in std::fs::read_dir(target)? {
        let entry = entry?;
        let name = entry.file_name();
        if name == ".lake" || name == "lake-manifest.json" {
            continue;
        }
        if !source.join(&name).exists() {
            if entry.file_type()?.is_dir() {
                std::fs::remove_dir_all(entry.path())?;
            } else {
                std::fs::remove_file(entry.path())?;
            }
        }
    }
    for entry in std::fs::read_dir(source)? {
        let entry = entry?;
        let name = entry.file_name();
        if name == ".lake" || name == "lake-manifest.json" {
            continue;
        }
        let destination = target.join(name);
        if entry.file_type()?.is_dir() {
            sync_sources(&entry.path(), &destination)?;
        } else {
            let bytes = std::fs::read(entry.path())?;
            if std::fs::read(&destination).ok().as_deref() != Some(bytes.as_slice()) {
                std::fs::write(destination, bytes)?;
            }
        }
    }
    Ok(())
}

fn source_files(root: &Path) -> Result<std::collections::BTreeMap<String, String>, Error> {
    fn collect(
        root: &Path,
        path: &Path,
        files: &mut std::collections::BTreeMap<String, String>,
    ) -> Result<(), Error> {
        if path.is_dir() {
            for entry in std::fs::read_dir(path)? {
                let entry = entry?;
                if entry.file_name() == ".lake" || entry.file_name() == "lake-manifest.json" {
                    continue;
                }
                collect(root, &entry.path(), files)?;
            }
        } else {
            files.insert(
                path.strip_prefix(root)?.to_string_lossy().into_owned(),
                digest(&std::fs::read(path)?),
            );
        }
        Ok(())
    }
    let mut files = std::collections::BTreeMap::new();
    for path in [
        "lean",
        "native",
        "src",
        "build_support",
        "build.rs",
        "Cargo.toml",
    ] {
        collect(root, &root.join(path), &mut files)?;
    }
    Ok(files)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn staging_tracks_edits_and_deletions_without_copying_or_destroying_lake_cache() {
        let source = tempfile::tempdir().unwrap();
        let target = tempfile::tempdir().unwrap();
        let source = source.path();
        let target = target.path();
        std::fs::create_dir(source.join("CatenaLean")).unwrap();
        std::fs::create_dir(source.join(".lake")).unwrap();
        std::fs::write(source.join(".lake/source-cache"), "not a build input").unwrap();
        std::fs::write(source.join("CatenaLean/Old.lean"), "old").unwrap();
        sync_sources(source, target).unwrap();
        assert!(!target.join(".lake").exists());

        std::fs::create_dir(target.join(".lake")).unwrap();
        std::fs::write(target.join(".lake/cache"), "keep").unwrap();
        std::fs::remove_file(source.join("CatenaLean/Old.lean")).unwrap();
        std::fs::write(source.join("CatenaLean/New.lean"), "new").unwrap();
        sync_sources(source, target).unwrap();
        assert!(!target.join("CatenaLean/Old.lean").exists());
        assert_eq!(
            std::fs::read_to_string(target.join("CatenaLean/New.lean")).unwrap(),
            "new"
        );

        std::fs::write(source.join("CatenaLean/New.lean"), "updated").unwrap();
        sync_sources(source, target).unwrap();
        assert_eq!(
            std::fs::read_to_string(target.join("CatenaLean/New.lean")).unwrap(),
            "updated"
        );
        assert_eq!(
            std::fs::read_to_string(target.join(".lake/cache")).unwrap(),
            "keep"
        );
    }
}
