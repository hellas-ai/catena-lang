//! Native compilation/execution; the runtime owns adapter and ABI handling.
use crate::{cli::RuntimeRunArgs, files, module_artifact};
use catena_core::Result;
use catena_runtime::{Options, Runtime};
use std::process::Stdio;

pub fn run(args: RuntimeRunArgs) -> Result<()> {
    // Reject existing output before performing a potentially expensive computation.
    if let Some(path) = &args.output.output {
        if path.try_exists()? {
            return Err(format!("output already exists: {}", path.display()).into());
        }
    }
    let module = module_artifact::read(&args.input)?;
    let entry = match args.entry {
        Some(entry) => entry,
        None if module.functions.len() == 1 => module.functions[0].source_name.clone(),
        None => return Err("--entry is required unless the module has exactly one entry".into()),
    };
    let inputs = match args.inputs {
        Some(path) => serde_json::from_slice(&std::fs::read(path)?)?,
        None => Vec::new(),
    };
    let runtime = Runtime::new(
        module,
        Options {
            compiler: args.compiler,
            compiler_args: args.compiler_arg,
            device: args.device,
        },
    )?;
    let execution = runtime.run_with(&entry, &inputs, |mut command, stage| {
        let status = command
            .stdin(Stdio::null())
            .stdout(Stdio::from(std::io::stderr()))
            .stderr(Stdio::inherit())
            .status()
            .map_err(|error| format!("{stage:?}: could not start {command:?}: {error}"))?;
        if !status.success() {
            return Err(format!("{stage:?}: {command:?} failed with {status}").into());
        }
        Ok(())
    })?;
    let result = serde_json::json!({
        "status": "native_executed", "entry": entry,
        "dialect": runtime.module().dialect, "execution": execution,
    });
    let mut bytes = serde_json::to_vec_pretty(&result)?;
    bytes.push(b'\n');
    files::write(args.output.output.as_deref(), &bytes)
}
