//! Persistent native session. One response per request; EOF releases all buffers.
use crate::{cli::RuntimeSessionArgs, module_artifact};
use catena_core::Result;
use catena_runtime::{Mem, Options, Runtime, Value};
use serde::Deserialize;
use serde_json::json;
use std::{
    collections::{BTreeMap, BTreeSet},
    io::{BufRead, Read, Write},
    path::PathBuf,
    time::Instant,
};

#[derive(Deserialize)]
#[serde(tag = "op", rename_all = "snake_case", deny_unknown_fields)]
enum Request {
    Allocate {
        id: String,
        bytes: usize,
    },
    Upload {
        id: String,
        file: PathBuf,
    },
    Download {
        id: String,
        file: PathBuf,
        offset: usize,
        length: usize,
    },
    Drop {
        id: String,
    },
    Call {
        entry: String,
        inputs: Vec<Input>,
        outputs: Vec<Option<String>>,
    },
}
#[derive(Deserialize)]
#[serde(untagged)]
enum Input {
    Memory { mem: String },
    Scalar { u64: u64 },
}

pub fn run(args: RuntimeSessionArgs) -> Result<()> {
    let started = Instant::now();
    let module = module_artifact::read(&args.input)?;
    let runtime = Runtime::new(
        module.dialect,
        Options {
            device: args.device,
            compiler: args.compiler,
            gpu_library: args.gpu_library,
            cache_dir: if args.no_cache {
                None
            } else {
                args.cache_dir.or_else(|| Options::default().cache_dir)
            },
            ..Options::default()
        },
    )?;
    // SAFETY: like runtime run, the user explicitly selects trusted native code.
    let loaded = unsafe {
        runtime.load_with(module, |mut command| {
            let status = command
                .stdout(std::process::Stdio::from(std::io::stderr()))
                .status()?;
            if !status.success() {
                return Err("native compilation failed".into());
            }
            Ok(())
        })
    }?;
    let mut out = std::io::stdout().lock();
    writeln!(
        out,
        "{}",
        json!({"ready":true,"compile_load_seconds":started.elapsed().as_secs_f64()})
    )?;
    out.flush()?;
    let mut buffers: BTreeMap<String, Mem> = BTreeMap::new();
    for line in std::io::stdin().lock().lines() {
        let started = Instant::now();
        let response = (|| -> Result<serde_json::Value> {
            let request: Request = serde_json::from_str(&line?)?;
            match request {
                Request::Allocate { id, bytes } => {
                    if buffers.contains_key(&id) {
                        return Err("buffer already exists".into());
                    }
                    buffers.insert(id, runtime.allocate(bytes)?);
                    Ok(json!({}))
                }
                Request::Upload { id, file } => {
                    if buffers.contains_key(&id) {
                        return Err("buffer already exists".into());
                    }
                    let mut file = std::fs::File::open(file)?;
                    let length = usize::try_from(file.metadata()?.len())?;
                    let mut memory = runtime.allocate(length)?;
                    let mut chunk = vec![0; (8 * 1024 * 1024).min(length)];
                    let mut offset = 0;
                    while offset < length {
                        let count = chunk.len().min(length - offset);
                        file.read_exact(&mut chunk[..count])?;
                        memory.upload_range(offset, &chunk[..count])?;
                        offset += count;
                    }
                    buffers.insert(id, memory);
                    Ok(json!({}))
                }
                Request::Download {
                    id,
                    file,
                    offset,
                    length,
                } => {
                    let memory = buffers.get(&id).ok_or("unknown buffer")?;
                    let bytes = memory.download_range(offset, length)?;
                    let mut file = std::fs::OpenOptions::new()
                        .write(true)
                        .create_new(true)
                        .open(file)?;
                    file.write_all(&bytes)?;
                    Ok(json!({}))
                }
                Request::Drop { id } => {
                    buffers.remove(&id).ok_or("unknown buffer")?;
                    Ok(json!({}))
                }
                Request::Call {
                    entry,
                    inputs,
                    outputs,
                } => {
                    let function = loaded
                        .module()
                        .functions
                        .iter()
                        .find(|f| f.source_name == entry)
                        .ok_or("unknown entry")?;
                    if outputs.len() != function.outputs.len()
                        || inputs.len() != function.inputs.len()
                    {
                        return Err("call arity mismatch".into());
                    }
                    let mut consumed = BTreeSet::new();
                    for (input, parameter) in inputs.iter().zip(&function.inputs) {
                        let kind = match input {
                            Input::Memory { mem } => {
                                if !buffers.contains_key(mem) || !consumed.insert(mem.clone()) {
                                    return Err("unknown or repeated input buffer".into());
                                }
                                "mem"
                            }
                            Input::Scalar { .. } => "u64",
                        };
                        if parameter.value_type.kind != kind {
                            return Err("input type mismatch".into());
                        }
                    }
                    let mut names = BTreeSet::new();
                    for (name, ty) in outputs.iter().zip(&function.outputs) {
                        if !matches!(ty.kind.as_str(), "mem" | "u64") {
                            return Err("session outputs must be mem or u64".into());
                        }
                        if (ty.kind == "mem") != name.is_some() {
                            return Err("memory outputs need names; scalars need null".into());
                        }
                        if let Some(name) = name {
                            if !names.insert(name)
                                || (buffers.contains_key(name) && !consumed.contains(name))
                            {
                                return Err("output buffer name collision".into());
                            }
                        }
                    }
                    let values = inputs
                        .into_iter()
                        .map(|input| match input {
                            Input::Memory { mem } => Value::Mem(buffers.remove(&mem).unwrap()),
                            Input::Scalar { u64 } => Value::U64(u64),
                        })
                        .collect();
                    let returned = loaded.call(&entry, values)?;
                    let values = returned
                        .into_iter()
                        .zip(outputs)
                        .map(|(value, name)| match value {
                            Value::Mem(memory) => {
                                let id = name.unwrap();
                                let value = json!({"mem":id,"bytes":memory.byte_length()});
                                buffers.insert(id, memory);
                                value
                            }
                            Value::U64(value) => json!({"u64":value}),
                            _ => json!({"error":"unsupported scalar output"}),
                        })
                        .collect::<Vec<_>>();
                    Ok(json!({"values":values}))
                }
            }
        })();
        let failed = response.is_err();
        let response = match response {
            Ok(value) => {
                json!({"ok":true,"result":value,"seconds":started.elapsed().as_secs_f64()})
            }
            Err(error) => json!({"ok":false,"error":error.to_string()}),
        };
        writeln!(out, "{response}")?;
        out.flush()?;
        if failed {
            return Err("runtime session request failed".into());
        }
    }
    Ok(())
}
