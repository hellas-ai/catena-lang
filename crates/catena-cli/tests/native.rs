#![cfg(unix)]
#[path = "../../catena-runtime/tests/support/mod.rs"]
mod support;
use catena_core::codegen::Dialect;
use serde_json::{Value, json};
use std::{fs, os::unix::fs::PermissionsExt, process::Command};

#[test]
fn native_cli_runs_module_envelopes_and_publishes_without_overwriting() {
    let dir = tempfile::tempdir().unwrap();
    let compiler = dir.path().join("test compiler");
    fs::write(&compiler, "#!/bin/sh\nif [ \"$1\" = \"--version\" ]; then exec /usr/bin/g++ --version; fi\nprintf 'compile\\n' >> \"$0.count\"\nlibrary=\"\"\nfor arg do\n case \"$arg\" in *.cu|*.hip) source=\"$arg\";; *.so) if [ -z \"$library\" ]; then library=\"$arg\"; fi;; esac\n last=\"$arg\"\ndone\nexec /usr/bin/g++ -std=c++17 -shared -fPIC -x c++ \"$source\" -x none \"$library\" -o \"$last\"\n").unwrap();
    fs::set_permissions(&compiler, fs::Permissions::from_mode(0o700)).unwrap();
    let input = dir.path().join("inputs.json");
    fs::write(&input, serde_json::to_vec(&support::inputs()).unwrap()).unwrap();
    for dialect in [Dialect::Cuda, Dialect::Hip] {
        let gpu = support::gpu_library(dir.path(), dialect);
        let module = dir.path().join(format!("{dialect:?}.json"));
        let output = dir.path().join(format!("{dialect:?}.result.json"));
        fs::write(
            &module,
            serde_json::to_vec(&match dialect {
                Dialect::Cuda => serde_json::to_value(support::module(dialect)).unwrap(),
                Dialect::Hip => json!({"runtime_module": support::module(dialect)}),
            })
            .unwrap(),
        )
        .unwrap();
        let run = || {
            Command::new(env!("CARGO_BIN_EXE_catena"))
                .args(["runtime", "run", "--entry", "example"])
                .arg(&module)
                .arg("--inputs")
                .arg(&input)
                .arg("--compiler")
                .arg(&compiler)
                .arg("--compiler-arg")
                .arg(&gpu)
                .arg("--gpu-library")
                .arg(&gpu)
                .arg("--cache-dir")
                .arg(dir.path().join("cache"))
                .arg("--output")
                .arg(&output)
                .output()
                .unwrap()
        };
        let first = run();
        assert!(
            first.status.success(),
            "{}",
            String::from_utf8_lossy(&first.stderr)
        );
        let result: Value = serde_json::from_slice(&fs::read(&output).unwrap()).unwrap();
        assert_eq!(result["status"], "native_executed");
        let values = &result["execution"]["values"];
        assert_ne!(values[5]["identity"], values[6]["identity"]);
        assert_eq!(values[6]["byte_length"], 0);
        assert_eq!(
            result["execution"]["buffers"][0]["bytes"],
            json!([255, 2, 3])
        );
        assert!(!run().status.success());
        let folder = dir.path().join(format!("{dialect:?}-folder"));
        fs::create_dir(&folder).unwrap();
        let mut metadata = serde_json::to_value(support::module(dialect)).unwrap();
        let source = metadata.as_object_mut().unwrap().remove("source").unwrap();
        let filename = if dialect == Dialect::Cuda {
            "source.cu"
        } else {
            "source.hip"
        };
        metadata["source_file"] = filename.into();
        fs::write(folder.join(filename), source.as_str().unwrap()).unwrap();
        fs::write(
            folder.join("meta.json"),
            serde_json::to_vec(&metadata).unwrap(),
        )
        .unwrap();
        let executed = Command::new(env!("CARGO_BIN_EXE_catena"))
            .args(["runtime", "run", "--entry", "example"])
            .arg(&folder)
            .arg("--inputs")
            .arg(&input)
            .arg("--compiler")
            .arg(&compiler)
            .arg("--compiler-arg")
            .arg(&gpu)
            .arg("--gpu-library")
            .arg(&gpu)
            .arg("--cache-dir")
            .arg(dir.path().join("cache"))
            .output()
            .unwrap();
        assert!(
            executed.status.success(),
            "{}",
            String::from_utf8_lossy(&executed.stderr)
        );
        let folder_result: Value = serde_json::from_slice(&executed.stdout).unwrap();
        assert_eq!(folder_result, result);
    }
    assert_eq!(
        fs::read_to_string(dir.path().join("test compiler.count"))
            .unwrap()
            .lines()
            .count(),
        2,
        "each dialect should compile once; the folder invocation must hit the cache"
    );
}

#[test]
fn native_cli_reports_compiler_failure_without_publishing() {
    let dir = tempfile::tempdir().unwrap();
    let module = dir.path().join("module.json");
    let inputs = dir.path().join("inputs.json");
    let output = dir.path().join("result.json");
    fs::write(
        &module,
        serde_json::to_vec(&support::module(Dialect::Cuda)).unwrap(),
    )
    .unwrap();
    fs::write(&inputs, serde_json::to_vec(&support::inputs()).unwrap()).unwrap();
    let gpu = support::gpu_library(dir.path(), Dialect::Cuda);
    let result = Command::new(env!("CARGO_BIN_EXE_catena"))
        .args(["runtime", "run", "--entry", "example"])
        .arg(module)
        .arg("--inputs")
        .arg(inputs)
        .arg("--gpu-library")
        .arg(&gpu)
        .arg("--no-cache")
        .args(["--compiler", "/bin/false", "--output"])
        .arg(&output)
        .output()
        .unwrap();
    assert!(!result.status.success());
    assert!(!output.exists());
    assert!(result.stdout.is_empty());
    assert!(String::from_utf8_lossy(&result.stderr).contains("Compile"));
}
