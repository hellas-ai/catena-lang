//! External Lean/Lake process wrapper. Only `lean` commands use this module.
use catena_core::{MAX_EXPORT, Result};
use catena_lean_core::LEAN_VERSION;
use std::{
    io::{Read, Seek, SeekFrom},
    path::{Path, PathBuf},
    process::{Command, Stdio},
};

pub struct Lean {
    project: PathBuf,
    toolchain: PathBuf,
}

impl Lean {
    pub fn open(project: &Path, toolchain: Option<&Path>) -> Result<Self> {
        let project = project.canonicalize()?;
        if !project.is_dir() {
            return Err("project must be a directory".into());
        }
        let toolchain = match toolchain {
            Some(path) => path.canonicalize()?,
            None => {
                let mut command = Command::new("lean");
                command.current_dir(&project).arg("--print-prefix");
                let bytes = capture(&mut command, 16 * 1024)?;
                PathBuf::from(String::from_utf8(bytes)?.trim()).canonicalize()?
            }
        };
        let lean = Self { project, toolchain };
        let version = capture(lean.command("lean").arg("--version"), 16 * 1024)?;
        if !String::from_utf8(version)?.starts_with(&format!("Lean (version {LEAN_VERSION},")) {
            return Err(format!("expected Lean {LEAN_VERSION} to match the bundled core").into());
        }
        Ok(lean)
    }

    pub fn export(&self, module: &str, roots: &[String]) -> Result<Vec<u8>> {
        validate_name(module)?;
        if roots.is_empty() {
            return Err("export requires a declaration".into());
        }
        for root in roots {
            validate_name(root)?;
        }
        // Always build first so changed sources cannot silently reuse stale exports.
        run(self
            .command("lake")
            .args(["--keep-toolchain", "build", module])
            .stdout(Stdio::from(std::io::stderr())))?;
        let bytes = capture(
            self.command("lake")
                .args(["--keep-toolchain", "env"])
                .arg(self.toolchain.join("bin/leanexport"))
                .args([module, "--"])
                .args(roots),
            MAX_EXPORT,
        )?;
        if bytes.is_empty() {
            return Err("Lean exporter produced no content".into());
        }
        Ok(bytes)
    }

    fn command(&self, executable: &str) -> Command {
        let mut command = Command::new(self.toolchain.join("bin").join(executable));
        command
            .current_dir(&self.project)
            .env("LEAN_ABORT_ON_PANIC", "1");
        command
    }
}

fn run(command: &mut Command) -> Result<()> {
    let status = command
        .stdin(Stdio::null())
        .stderr(Stdio::inherit())
        .status()
        .map_err(|error| format!("could not start {command:?}: {error}"))?;
    if !status.success() {
        return Err(format!("{command:?} failed with {status}").into());
    }
    Ok(())
}

fn capture(command: &mut Command, limit: u64) -> Result<Vec<u8>> {
    // Spool exports to disk rather than buffering unbounded subprocess output.
    let mut output = tempfile::tempfile()?;
    command.stdout(output.try_clone()?);
    run(command)?;
    if output.metadata()?.len() > limit {
        return Err("Lean output exceeds the size limit".into());
    }
    output.seek(SeekFrom::Start(0))?;
    let mut bytes = Vec::new();
    output.read_to_end(&mut bytes)?;
    Ok(bytes)
}

fn validate_name(name: &str) -> Result<()> {
    if !name.split('.').all(|part| {
        !part.is_empty()
            && part.starts_with(|c: char| c.is_ascii_alphabetic() || c == '_')
            && part
                .chars()
                .all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '\'')
    }) {
        return Err(
            "expected a dotted Lean identifier (quoted identifiers are not supported)".into(),
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn rejects_options_and_lake_targets() {
        for name in ["--help", "A:shared", "A..B", "", "A/B"] {
            assert!(validate_name(name).is_err());
        }
        assert!(validate_name("Example.program").is_ok());
    }
}

#[cfg(all(test, unix))]
mod process_tests {
    use super::*;

    #[test]
    fn capture_rejects_failed_processes_and_oversized_output() {
        assert!(
            capture(
                Command::new("sh").args(["-c", "printf partial; exit 7"]),
                100
            )
            .is_err()
        );
        assert!(capture(Command::new("sh").args(["-c", "printf large"]), 4).is_err());
        assert_eq!(
            capture(Command::new("sh").args(["-c", "printf valid"]), 5).unwrap(),
            b"valid"
        );
    }
}
