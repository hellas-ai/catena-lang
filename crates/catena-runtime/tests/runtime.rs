mod support;
use catena_core::codegen::Dialect;
use catena_runtime::{Options, Runtime, Stage, Value};
use serde_json::json;

#[test]
fn native_adapter_roundtrips_all_inputs_and_updated_buffers() {
    for dialect in [Dialect::Cuda, Dialect::Hip] {
        let runtime = Runtime::new(support::module(dialect), Options::default()).unwrap();
        let mut stages = Vec::new();
        let result = runtime
            .run_with("example", &support::inputs(), |mut command, stage| {
                stages.push(stage);
                if stage == Stage::Compile {
                    assert_eq!(
                        command.get_program(),
                        match dialect {
                            Dialect::Cuda => "nvcc",
                            Dialect::Hip => "hipcc",
                        }
                    );
                    // Compile the actual adapter with a CPU implementation of GPU
                    // allocation/copies. Production compiler commands are checked too.
                    let args: Vec<_> = command.get_args().map(|s| s.to_owned()).collect();
                    let source = args
                        .iter()
                        .find(|a| {
                            a.to_string_lossy().ends_with(if dialect == Dialect::Cuda {
                                ".cu"
                            } else {
                                ".hip"
                            })
                        })
                        .unwrap();
                    let output = args.last().unwrap();
                    if dialect == Dialect::Hip {
                        assert_eq!(&args[1..3], &["-x", "hip"]);
                    }
                    command = std::process::Command::new("g++");
                    command
                        .args(["-std=c++17", "-x", "c++"])
                        .arg(source)
                        .arg("-o")
                        .arg(output);
                }
                let output = command.output()?;
                if !output.status.success() {
                    return Err(String::from_utf8_lossy(&output.stderr).into_owned().into());
                }
                Ok(())
            })
            .unwrap();
        assert_eq!(stages, [Stage::Compile, Stage::Execute]);
        assert!(result.returned);
        assert_eq!(result.values[1], json!({"kind":"u64","value":u64::MAX}));
        assert_eq!(result.values[2], json!({"kind":"f32","bits":0x80000000u32}));
        assert_eq!(result.values[3], json!({"kind":"bf16","bits":0x7fc1}));
        assert_eq!(result.values[4], json!({"kind":"nat","limbs":[0,0,17]}));
        assert_eq!(
            result.values[6],
            json!({"kind":"mem","identity":7,"byte_length":3})
        );
        assert_eq!(result.buffers[0].bytes, [255, 2, 3]);
        assert!(result.buffers[1].bytes.is_empty());
    }
}

#[test]
fn rejects_invalid_calls_before_compilation() {
    let runtime = Runtime::new(support::module(Dialect::Cuda), Options::default()).unwrap();
    let mut cases = vec![vec![]];
    let mut args = support::inputs();
    args[0] = Value::Mem { identity: 99 };
    cases.push(args);
    let mut args = support::inputs();
    args[1] = Value::U64 { value: 1 };
    cases.push(args);
    let mut args = support::inputs();
    args[8] = Value::Buffer {
        identity: 7,
        bytes: vec![],
    };
    cases.push(args);
    let mut args = support::inputs();
    args[6] = Value::Grid {
        blocks: u64::MAX,
        threads: 2,
    };
    cases.push(args);
    for inputs in cases {
        assert!(
            runtime
                .run_with("example", &inputs, |_, _| panic!("must not compile"))
                .is_err()
        );
    }
    assert!(
        runtime
            .run_with("unknown", &support::inputs(), |_, _| panic!(
                "must not compile"
            ))
            .is_err()
    );
    let mut module = support::module(Dialect::Hip);
    module.schema_version = 2;
    assert!(Runtime::new(module, Options::default()).is_err());
}

#[test]
fn compiler_errors_stop_before_execution() {
    let runtime = Runtime::new(support::module(Dialect::Hip), Options::default()).unwrap();
    let error = runtime
        .run_with("example", &support::inputs(), |_, stage| {
            assert_eq!(stage, Stage::Compile);
            Err("compiler failed".into())
        })
        .unwrap_err();
    assert_eq!(error.to_string(), "compiler failed");
}

/// Requires an installed CUDA/HIP compiler and a compatible GPU.
#[test]
#[ignore = "requires GPU toolkit and hardware"]
fn native_gpu_roundtrip() {
    let dialect = match std::env::var("CATENA_TEST_GPU_DIALECT").as_deref() {
        Ok("hip") => Dialect::Hip,
        Ok("cuda") | Err(_) => Dialect::Cuda,
        _ => panic!("expected cuda or hip"),
    };
    let mut module = support::module(dialect);
    let header = if dialect == Dialect::Cuda {
        "cuda_runtime.h"
    } else {
        "hip/hip_runtime.h"
    };
    let prefix = if dialect == Dialect::Cuda {
        "cuda"
    } else {
        "hip"
    };
    module.source = module.source.replace(
        &include_str!("support/stub.cpp").replace("GPU", prefix),
        &format!("#include <{header}>\n#include <stdint.h>\n#include <stdio.h>\n#include <stdlib.h>\n#include <string.h>\n#include <math.h>\n"),
    ).replace("extern \"C\" void entry", "__global__ void write_byte(uint8_t* p, uint8_t x) { p[0] = x; }\nextern \"C\" void entry")
     .replace("alias.data[0] = a;", "write_byte<<<1,1>>>(alias.data, a);");
    let options = Options {
        compiler: std::env::var_os("CATENA_TEST_GPU_COMPILER").map(Into::into),
        ..Options::default()
    };
    let runtime = Runtime::new(module, options).unwrap();
    let result = runtime
        .run_with("example", &support::inputs(), |mut command, _| {
            let output = command.output()?;
            if !output.status.success() {
                return Err(String::from_utf8_lossy(&output.stderr).into_owned().into());
            }
            Ok(())
        })
        .unwrap();
    assert_eq!(result.buffers[0].bytes, [255, 2, 3]);
}
