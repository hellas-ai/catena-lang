//! Native compilation/execution; the runtime owns adapter and ABI handling.
use crate::{cli::RuntimeRunArgs, files, module_artifact};
use catena_core::Result;
use catena_runtime::{Options, Runtime, Value};
use serde::Deserialize;

#[derive(Deserialize)]
#[serde(tag = "kind", rename_all = "lowercase", deny_unknown_fields)]
enum Input {
    Bool { value: bool },
    U8 { value: u8 },
    Bf16 { bits: u16 },
    U16 { value: u16 },
    U32 { value: u32 },
    U64 { value: u64 },
    F32 { bits: u32 },
    Mem { bytes: Vec<u8> },
}
fn output(value: &Value) -> serde_json::Value {
    use serde_json::json;
    match value {
        Value::Bool(v) => json!({"kind":"bool","value":v}),
        Value::U8(v) => json!({"kind":"u8","value":v}),
        Value::Bf16(v) => json!({"kind":"bf16","bits":v}),
        Value::U16(v) => json!({"kind":"u16","value":v}),
        Value::U32(v) => json!({"kind":"u32","value":v}),
        Value::U64(v) => json!({"kind":"u64","value":v}),
        Value::F32(v) => json!({"kind":"f32","bits":v}),
        Value::Mem(m) => {
            json!({"kind":"mem","identity":m.identity(),"byte_length":m.byte_length()})
        }
    }
}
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
    let inputs: Vec<Input> = match args.inputs {
        Some(path) => serde_json::from_slice(&std::fs::read(path)?)?,
        None => Vec::new(),
    };
    let runtime = Runtime::new(
        module.dialect,
        Options {
            compiler: args.compiler,
            compiler_args: args.compiler_arg,
            device: args.device,
            gpu_library: args.gpu_library,
            cache_dir: if args.no_cache {
                None
            } else {
                args.cache_dir.or_else(|| Options::default().cache_dir)
            },
        },
    )?;
    // SAFETY: this command explicitly runs user-selected native code and compiler.
    let loaded = unsafe {
        runtime.load_with(module, |mut command| {
            let status = command
                .stdin(Stdio::null())
                .stdout(Stdio::from(std::io::stderr()))
                .stderr(Stdio::inherit())
                .status()?;
            if !status.success() {
                return Err(format!("Compile: compiler failed with {status}").into());
            }
            Ok(())
        })
    }?;
    let inputs = inputs
        .into_iter()
        .map(|input| {
            Ok(match input {
                Input::Bool { value } => Value::Bool(value),
                Input::U8 { value } => Value::U8(value),
                Input::Bf16 { bits } => Value::Bf16(bits),
                Input::U16 { value } => Value::U16(value),
                Input::U32 { value } => Value::U32(value),
                Input::U64 { value } => Value::U64(value),
                Input::F32 { bits } => Value::F32(bits),
                Input::Mem { bytes } => Value::Mem(runtime.upload(&bytes)?),
            })
        })
        .collect::<Result<Vec<_>>>()?;
    let returned = loaded.call(&entry, inputs)?;
    // JSON is a CLI transport choice. The library never downloads automatically.
    let mut buffers = returned
        .iter()
        .filter_map(|v| if let Value::Mem(m) = v { Some(m) } else { None })
        .collect::<Vec<_>>();
    buffers.sort_by_key(|m| m.identity());
    let buffers = buffers
        .into_iter()
        .map(|m| Ok(serde_json::json!({"identity":m.identity(),"bytes":m.download()?})))
        .collect::<Result<Vec<_>>>()?;
    let execution = serde_json::json!({"values":returned.iter().map(output).collect::<Vec<_>>(),"buffers":buffers});
    let result = serde_json::json!({
        "status": "native_executed", "entry": entry,
        "dialect": loaded.module().dialect, "execution": execution,
    });
    let mut bytes = serde_json::to_vec_pretty(&result)?;
    bytes.push(b'\n');
    files::write(args.output.output.as_deref(), &bytes)
}
