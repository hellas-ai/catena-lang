mod support;
use catena_core::codegen::{Dialect, GeneratedModule};
use catena_runtime::{LoadedModule, Options, Runtime, Value};
use std::{path::PathBuf, process::Command};

struct Fixture {
    directory: tempfile::TempDir,
    library: libloading::Library,
    path: PathBuf,
    dialect: Dialect,
}
impl Fixture {
    fn new(dialect: Dialect) -> Self {
        let directory = tempfile::tempdir().unwrap();
        let path = support::gpu_library(directory.path(), dialect);
        let library = unsafe { libloading::Library::new(&path) }.unwrap();
        Self {
            directory,
            library,
            path,
            dialect,
        }
    }
    fn options(&self) -> Options {
        Options {
            gpu_library: Some(self.path.clone()),
            cache_dir: None,
            compiler_args: vec![self.path.clone().into_os_string()],
            ..Options::default()
        }
    }
    fn runtime(&self) -> Runtime {
        Runtime::new(self.dialect, self.options()).unwrap()
    }
    fn stats(&self) -> [u64; 4] {
        let mut counters = [0; 4];
        unsafe {
            self.library
                .get::<unsafe extern "C" fn(*mut u64)>(b"gpu_stats")
                .unwrap()(counters.as_mut_ptr());
        }
        counters
    }
}
fn compile(command: Command) -> catena_runtime::Result<()> {
    let args = command.get_args().collect::<Vec<_>>();
    assert!(args.contains(&std::ffi::OsStr::new("-shared")));
    assert!(args.contains(&std::ffi::OsStr::new("-fPIC")));
    let source = args
        .iter()
        .find(|a| a.to_string_lossy().ends_with(".cu") || a.to_string_lossy().ends_with(".hip"))
        .unwrap();
    let output = Command::new("g++")
        .args(["-std=c++17", "-shared", "-fPIC", "-x", "c++"])
        .arg(source)
        .args(["-x", "none"])
        .args(
            args.iter()
                .filter(|a| a.to_string_lossy().ends_with(".so") && **a != *args.last().unwrap()),
        )
        .arg("-o")
        .arg(args.last().unwrap())
        .output()?;
    if !output.status.success() {
        return Err(String::from_utf8_lossy(&output.stderr)
            .chars()
            .take(4000)
            .collect::<String>()
            .into());
    }
    Ok(())
}
fn load(runtime: &Runtime, module: GeneratedModule) -> LoadedModule {
    // SAFETY: the CPU fixture obeys the native ABI and ownership contracts.
    unsafe { runtime.load_with(module, compile) }.unwrap()
}

#[test]
fn host_allocations_use_fresh_identity_and_native_ownership() {
    for dialect in [Dialect::Cuda, Dialect::Hip] {
        let fixture = Fixture::new(dialect);
        let runtime = fixture.runtime();
        let resident = runtime.allocate(4).unwrap();
        let module = load(&runtime, support::module(dialect));
        let input = runtime.allocate(4).unwrap();
        let input_identity = input.identity();
        let mut output = module
            .call(
                "allocate_with_input",
                vec![Value::Mem(input), Value::U64(0)],
            )
            .unwrap();
        let Value::Mem(memory) = output.remove(0) else {
            panic!()
        };
        assert_ne!(memory.identity(), input_identity);
        assert_ne!(memory.identity(), resident.identity());
        drop(memory);
        let input = runtime.allocate(4).unwrap();
        let result = module
            .call(
                "allocate_with_input",
                vec![Value::Mem(input), Value::U64(1)],
            )
            .unwrap();
        assert!(matches!(result[1], Value::U64(1)));
        drop(result);
        // A second loaded module must avoid retained output identities, including
        // empty allocations whose pointers are all null.
        let other_module = load(&runtime, support::module(dialect));
        let mut retained = Vec::new();
        let mut identities = std::collections::BTreeSet::new();
        for entry in [&module, &other_module, &module] {
            let mut values = entry
                .call("lifecycle", vec![Value::U64(0), Value::U64(0)])
                .unwrap();
            let Value::Mem(memory) = values.remove(0) else {
                panic!()
            };
            assert!(identities.insert(memory.identity()));
            retained.push(memory);
        }
        let empty = runtime.allocate(0).unwrap();
        assert!(identities.insert(empty.identity()));
        assert_ne!(empty.identity(), resident.identity());
        retained.push(empty);
        drop(retained);
        for bytes in [0, 4] {
            for mode in [0, 3] {
                let mut values = module
                    .call("lifecycle", vec![Value::U64(bytes), Value::U64(mode)])
                    .unwrap();
                let Value::Mem(memory) = values.remove(0) else {
                    panic!()
                };
                assert_ne!(memory.identity(), resident.identity());
                assert_eq!(memory.download().unwrap(), vec![0; bytes as usize]);
                drop(memory);
            }
        }
        // Identity exhaustion does not prevent calls which do not allocate.
        let highest = module.call("fresh", vec![Value::U64(u64::MAX)]).unwrap();
        assert!(
            runtime
                .allocate(0)
                .unwrap_err()
                .to_string()
                .contains("identity space exhausted")
        );
        module.call("consume", highest).unwrap();
        assert_eq!(resident.download().unwrap(), [0; 4]);
        drop(resident);
        assert_eq!(fixture.stats()[0], fixture.stats()[1]);
        assert!(matches!(
            module.call("missing", vec![]),
            Err(catena_runtime::Error::UnknownEntry(_))
        ));
        assert!(matches!(
            module.call("lifecycle", vec![]),
            Err(catena_runtime::Error::InputArity { .. })
        ));
        assert!(matches!(
            runtime.allocate(17),
            Err(catena_runtime::Error::Gpu {
                operation: "Malloc",
                ..
            })
        ));
    }
}
// GPU faults must terminate, rather than unwind or return partially valid outputs.
#[test]
fn native_gpu_failure_aborts() {
    use std::os::unix::process::ExitStatusExt;
    if let Ok(case) = std::env::var("CATENA_ABORT_TEST") {
        let (dialect, bytes) = case.split_once(':').unwrap();
        let dialect = if dialect == "cuda" {
            Dialect::Cuda
        } else {
            Dialect::Hip
        };
        let fixture = Fixture::new(dialect);
        let runtime = fixture.runtime();
        let module = load(&runtime, support::module(dialect));
        unsafe {
            let limit = libc::rlimit {
                rlim_cur: 0,
                rlim_max: 0,
            };
            libc::setrlimit(libc::RLIMIT_CORE, &limit);
        }
        let _highest = if bytes == "identity" {
            Some(module.call("fresh", vec![Value::U64(u64::MAX)]).unwrap())
        } else {
            None
        };
        if bytes == "sync" {
            unsafe {
                fixture
                    .library
                    .get::<unsafe extern "C" fn()>(b"gpu_fail_sync_once")
                    .unwrap()();
            }
        }
        let _ = module.call(
            "lifecycle",
            vec![Value::U64(bytes.parse().unwrap_or(4)), Value::U64(0)],
        );
        panic!("GPU failure returned");
    }
    for case in [
        "cuda:13",
        "cuda:17",
        "cuda:sync",
        "cuda:identity",
        "cuda:18446744073709551615",
        "hip:13",
        "hip:17",
        "hip:sync",
    ] {
        let output = Command::new(std::env::current_exe().unwrap())
            .args(["--exact", "native_gpu_failure_aborts", "--nocapture"])
            .env("CATENA_ABORT_TEST", case)
            .output()
            .unwrap();
        assert_eq!(output.status.signal(), Some(libc::SIGABRT), "{output:?}");
        assert!(String::from_utf8_lossy(&output.stderr).contains("Catena "));
    }
}
fn inputs(runtime: &Runtime) -> Vec<Value> {
    vec![
        Value::Bool(true),
        Value::U16(u16::MAX),
        Value::U32(u32::MAX),
        Value::U64(u64::MAX),
        Value::F32(0x80000000),
        Value::Mem(runtime.upload(&[0, 2, 3]).unwrap()),
        Value::Mem(runtime.allocate(0).unwrap()),
        Value::U8(255),
        Value::Bf16(0x7fc1),
    ]
}
#[test]
fn allocation_before_load_and_owned_roundtrips_without_implicit_copies() {
    for dialect in [Dialect::Cuda, Dialect::Hip] {
        let fixture = Fixture::new(dialect);
        let runtime = fixture.runtime();
        let mut args = inputs(&runtime); // No program has been loaded.
        assert_eq!(fixture.stats(), [1, 0, 1, 0]);
        let identities = args
            .iter()
            .filter_map(|v| match v {
                Value::Mem(m) => Some(m.identity()),
                _ => None,
            })
            .collect::<Vec<_>>();
        assert_ne!(identities[0], identities[1]);
        let module = load(&runtime, support::module(dialect));
        for _ in 0..3 {
            args = module.call("example", args).unwrap();
            assert!(matches!(args[0], Value::Bool(true)));
            assert!(matches!(args[1], Value::U16(u16::MAX)));
            assert!(matches!(args[2], Value::U32(u32::MAX)));
            assert!(matches!(args[3], Value::U64(u64::MAX)));
            assert!(matches!(args[4], Value::F32(0x80000000)));
            assert!(matches!(args[7], Value::U8(255)));
            assert!(matches!(args[8], Value::Bf16(0x7fc1))); // Preserve NaN payload.
            let returned = args
                .iter()
                .filter_map(|v| match v {
                    Value::Mem(m) => Some(m.identity()),
                    _ => None,
                })
                .collect::<Vec<_>>();
            assert_eq!(returned, identities);
            assert_eq!(fixture.stats(), [1, 0, 1, 0]);
        }
        let Value::Mem(mut memory) = args.remove(5) else {
            panic!()
        };
        drop(args);
        assert_eq!(memory.download().unwrap(), [255, 2, 3]);
        memory.upload(&[1, 2, 3]).unwrap();
        assert!(memory.upload(&[1]).is_err());
        drop(memory);
        assert_eq!(fixture.stats(), [1, 1, 2, 1]);
        let zero = runtime.allocate(3).unwrap();
        assert_eq!(zero.download().unwrap(), [0, 0, 0]);
        // A nonreturned input is freed by the call.
        assert!(
            module
                .call("consume", vec![Value::Mem(zero)])
                .unwrap()
                .is_empty()
        );
        assert_eq!(fixture.stats(), [2, 2, 2, 2]);
    }
}
#[test]
fn ownership_moves_across_modules_and_outlives_runtime() {
    let fixture = Fixture::new(Dialect::Cuda);
    let runtime = fixture.runtime();
    let args = inputs(&runtime);
    let first = load(&runtime, support::module(Dialect::Cuda));
    let second = load(&runtime, support::module(Dialect::Cuda));
    drop(runtime);
    let args = first.call("example", args).unwrap();
    drop(first);
    let args = second.call("example", args).unwrap();
    drop(second);
    let Value::Mem(memory) = &args[5] else {
        panic!()
    };
    assert_eq!(memory.download().unwrap(), [255, 2, 3]);
    drop(args);
    assert_eq!(fixture.stats(), [1, 1, 1, 1]);
}
#[test]
fn failures_and_invalid_results_free_owned_inputs_once() {
    let fixture = Fixture::new(Dialect::Hip);
    let runtime = fixture.runtime();
    assert!(runtime.allocate(17).is_err());
    assert!(runtime.allocate(13).is_err()); // memset failure cleans up
    assert_eq!(fixture.stats(), [1, 1, 0, 0]);
    assert!(runtime.upload(&[238]).is_err());
    assert_eq!(fixture.stats(), [2, 2, 0, 0]);
    let module = load(&runtime, support::module(Dialect::Hip));
    for (i, (mode, message)) in [(15, "duplicated"), (17, "boolean")]
        .into_iter()
        .enumerate()
    {
        let mut args = inputs(&runtime);
        args[3] = Value::U64(mode);
        assert!(
            module
                .call("example", args)
                .unwrap_err()
                .to_string()
                .contains(message)
        );
        assert_eq!(
            fixture.stats(),
            [3 + i as u64, 3 + i as u64, 1 + i as u64, 0]
        );
    }
    drop(module.call("example", inputs(&runtime)).unwrap());
    assert_eq!(fixture.stats(), [5, 5, 3, 0]);
}
#[test]
fn native_code_allocates_replaces_and_releases_memory() {
    for dialect in [Dialect::Cuda, Dialect::Hip] {
        let fixture = Fixture::new(dialect);
        let runtime = fixture.runtime();
        let module = load(&runtime, support::module(dialect));
        let mut output = module.call("fresh", vec![Value::U64(42)]).unwrap();
        assert_eq!(fixture.stats(), [1, 0, 0, 0]);
        let Value::Mem(memory) = &output[0] else {
            panic!()
        };
        assert_eq!(memory.identity(), 42);
        assert_eq!(memory.download().unwrap(), [42; 4]);
        let empty = runtime.allocate(0).unwrap();
        assert!(empty.identity() > memory.identity());
        drop(empty);
        output = module.call("replace", output).unwrap();
        assert_eq!(fixture.stats(), [2, 1, 0, 1]); // Native code freed the input, allocated an output.
        drop(output);
        assert_eq!(fixture.stats(), [2, 2, 0, 1]);
        let input = runtime.upload(&[1, 2, 3]).unwrap();
        let result = module.call("replace", vec![Value::Mem(input)]).unwrap();
        let Value::Mem(memory) = &result[0] else {
            panic!()
        };
        assert_eq!(memory.byte_length(), 4); // Output need not match any input descriptor.
        drop(result);
        assert_eq!(fixture.stats(), [4, 4, 1, 1]);
        assert!(module.call("freshinvalid", vec![Value::U64(42)]).is_err());
        assert_eq!(fixture.stats(), [5, 5, 1, 1]); // Output guard runs on invalid scalar decoding.
    }
}

#[test]
fn output_identity_errors_preserve_other_owners() {
    let fixture = Fixture::new(Dialect::Cuda);
    let runtime = fixture.runtime();
    let module = load(&runtime, support::module(Dialect::Cuda));
    let resident = runtime.allocate(4).unwrap();
    assert!(
        module
            .call("fresh", vec![Value::U64(resident.identity())])
            .is_err()
    );
    assert_eq!(resident.download().unwrap(), [0; 4]);
    drop(resident);
    assert_eq!(fixture.stats(), [2, 2, 0, 1]);
    drop(runtime.allocate(4).unwrap());
}

#[test]
fn validation_errors_free_inputs_and_reject_foreign_contexts() {
    let fixture = Fixture::new(Dialect::Cuda);
    let runtime = fixture.runtime();
    let module = load(&runtime, support::module(Dialect::Cuda));
    assert!(module.call("unknown", inputs(&runtime)).is_err());
    assert!(module.call("example", vec![]).is_err());
    let mut args = inputs(&runtime);
    args[0] = Value::U64(1);
    assert!(module.call("example", args).is_err());
    let other = fixture.runtime();
    assert!(module.call("example", inputs(&other)).is_err());
    assert_eq!(fixture.stats(), [3, 3, 3, 0]);
    let mut previous_protocol = support::module(Dialect::Cuda);
    previous_protocol.schema_version = 6;
    assert!(
        unsafe { runtime.load_with(previous_protocol, |_| panic!("must not compile")) }.is_err()
    );
    for kind in ["nat", "grid", "shared"] {
        let mut bad = support::module(Dialect::Cuda);
        bad.functions[0].outputs[0].kind = kind.into();
        assert!(unsafe { runtime.load_with(bad, |_| panic!("must not compile")) }.is_err());
    }
}
#[test]
fn free_uses_original_device_and_runtime_allocation_failures_clean_up() {
    let fixture = Fixture::new(Dialect::Cuda);
    let first = fixture.runtime();
    let mut options = fixture.options();
    options.device = 1;
    let second = Runtime::new(Dialect::Cuda, options).unwrap();
    let a = first.allocate(4).unwrap();
    let b = second.allocate(4).unwrap();
    drop(first);
    drop(second);
    drop(a); // Current device was 1; this owner must select device 0.
    drop(b);
    assert_eq!(fixture.stats(), [2, 2, 0, 0]);
    let runtime = fixture.runtime();
    unsafe {
        fixture
            .library
            .get::<unsafe extern "C" fn()>(b"gpu_fail_sync_once")
            .unwrap()();
    }
    assert!(runtime.allocate(4).is_err());
    assert_eq!(fixture.stats(), [3, 3, 0, 0]);
}

#[test]
fn compilation_failure_does_not_affect_allocator() {
    let fixture = Fixture::new(Dialect::Cuda);
    let runtime = fixture.runtime();
    let memory = runtime.allocate(4).unwrap();
    assert!(
        unsafe {
            runtime.load_with(support::module(Dialect::Cuda), |_| {
                Err("compiler failure".into())
            })
        }
        .is_err()
    );
    assert_eq!(memory.download().unwrap(), [0; 4]);
    drop(memory);
    drop(runtime.allocate(4).unwrap());
    assert_eq!(fixture.stats(), [2, 2, 0, 1]);
}
#[test]
fn persistent_cache_hits_invalidation_and_corruption_recovery() {
    let fixture = Fixture::new(Dialect::Cuda);
    let cache = fixture.directory.path().join("cache");
    let mut options = fixture.options();
    options.compiler = Some("g++".into()); // Stable, available compiler identity.
    options.cache_dir = Some(cache.clone());
    let runtime = Runtime::new(Dialect::Cuda, options.clone()).unwrap();
    let module = support::module(Dialect::Cuda);
    load(&runtime, module.clone());
    let second = Runtime::new(Dialect::Cuda, options.clone()).unwrap();
    let hit = unsafe { second.load_with(module.clone(), |_| panic!("cache miss")) }.unwrap();
    drop(hit.call("example", inputs(&second)).unwrap());
    let files = || {
        std::fs::read_dir(&cache)
            .unwrap()
            .map(|p| p.unwrap().path())
            .collect::<Vec<_>>()
    };
    assert_eq!(files().len(), 1);
    std::fs::write(&files()[0], b"corrupt").unwrap();
    let mut rebuilt = false;
    unsafe {
        runtime.load_with(module.clone(), |c| {
            rebuilt = true;
            compile(c)
        })
    }
    .unwrap();
    assert!(rebuilt);
    let mut different = module.clone();
    different.source.push_str("\n// changed source\n");
    load(&runtime, different);
    let mut different = module.clone();
    different.functions[0].source_name = "renamed".into();
    load(&runtime, different);
    options.compiler_args.push("-DTEST=1".into());
    let changed = Runtime::new(Dialect::Cuda, options).unwrap();
    load(&changed, module);
    assert_eq!(files().len(), 4);
    // Failed compiles must not publish a cache entry.
    let mut bad = support::module(Dialect::Cuda);
    bad.source.push_str("\n// failed\n");
    assert!(unsafe { runtime.load_with(bad, |_| Err("failed".into())) }.is_err());
    assert_eq!(files().len(), 4);
}
#[test]
#[ignore = "requires GPU toolkit and hardware"]
fn native_gpu_roundtrip() {
    let dialect = if std::env::var("CATENA_TEST_GPU_DIALECT").as_deref() == Ok("hip") {
        Dialect::Hip
    } else {
        Dialect::Cuda
    };
    let mut fixture = support::module(dialect);
    let header = if dialect == Dialect::Cuda {
        "cuda_runtime.h"
    } else {
        "hip/hip_runtime.h"
    };
    fixture.source=fixture.source.replace(&support::CPU_HEADER.replace("@GPU@",dialect.as_str()), &format!("#include <{header}>\n#include <stdint.h>\n#include <string.h>\n#include <stdlib.h>\n#include <stdio.h>\ninline void catena_gpu_check(int e) {{ if(e) {{ fprintf(stderr,\"GPU error\\n\"); abort(); }} }}\n"))
        .replace("extern \"C\" void entry", "__global__ void store(uint8_t* p,uint8_t v){p[0]=v;}\nextern \"C\" void entry")
        .replace("buffer.data[0] = uint8_t(b);", "store<<<1,1>>>(buffer.data,uint8_t(b));");
    let runtime = Runtime::new(
        dialect,
        Options {
            compiler: std::env::var_os("CATENA_TEST_GPU_COMPILER").map(Into::into),
            ..Options::default()
        },
    )
    .unwrap();
    let mut args = inputs(&runtime);
    let module = unsafe { runtime.load(fixture) }.unwrap();
    for _ in 0..2 {
        args = module.call("example", args).unwrap();
    }
    let Value::Mem(m) = &args[5] else { panic!() };
    assert_eq!(m.download().unwrap(), [255, 2, 3]);
}

#[test]
fn scalar_modules_need_no_support_exports() {
    let fixture = Fixture::new(Dialect::Cuda);
    let runtime = fixture.runtime();
    let module: GeneratedModule = serde_json::from_value(serde_json::json!({
        "schema_version":7,"dialect":"cuda", "compiler_flags":["-std=c++17"], "memory_identities":{},
        "source":"#include <stdint.h>\nextern \"C\" void scalar(uint64_t x,uint64_t* out) noexcept { *out=x; }",
        "functions":[{"source_name":"scalar","symbol":"scalar","inputs":[{"name":"x","value_type":{"kind":"u64"}}],"outputs":[{"kind":"u64"}]}]
    })).unwrap();
    let module = load(&runtime, module);
    assert!(matches!(
        module.call("scalar", vec![Value::U64(42)]).unwrap()[0],
        Value::U64(42)
    ));
}

#[test]
fn partial_transfers_preserve_other_bytes_and_reject_overflow() {
    let fixture = Fixture::new(Dialect::Cuda);
    let runtime = fixture.runtime();
    let mut memory = runtime.upload(&[1, 2, 3, 4, 5]).unwrap();
    memory.upload_range(1, &[9, 8]).unwrap();
    assert_eq!(memory.download_range(1, 3).unwrap(), [9, 8, 4]);
    assert_eq!(memory.download().unwrap(), [1, 9, 8, 4, 5]);
    assert!(memory.download_range(4, 2).is_err());
    assert!(memory.download_range(usize::MAX, 1).is_err());
    assert!(memory.upload_range(5, &[0]).is_err());
    assert!(memory.download_range(5, 0).unwrap().is_empty());
    let mut empty = runtime.allocate(0).unwrap();
    empty.upload_range(0, &[]).unwrap();
    assert!(empty.download().unwrap().is_empty());
}

#[test]
fn portable_outputs_download_contents_and_exclude_allocation_identity() {
    use catena_core::{OutputData, OutputValue, Value as V};
    let fixture = Fixture::new(Dialect::Cuda);
    let runtime = fixture.runtime();
    let a = runtime.upload(&[1, 2, 255]).unwrap();
    let b = runtime.upload(&[1, 2, 255]).unwrap();
    assert_ne!(a.identity(), b.identity());
    let first = catena_runtime::download_output(&[Value::F32(0x7fc00001), Value::Mem(a)]).unwrap();
    let second = catena_runtime::download_output(&[Value::F32(0x7fc00001), Value::Mem(b)]).unwrap();
    assert_eq!(first, second);
    assert_eq!(
        first,
        OutputData(vec![
            OutputValue::Scalar(V::F32(0x7fc00001)),
            OutputValue::Buffer(vec![1, 2, 255])
        ])
    );
}
