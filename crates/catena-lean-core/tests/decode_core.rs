//! Export decoding regression through the compiled Lean core.
use catena_core::CoreBackend;
use catena_lean_core::LeanCore;
use serde_json::{Value, json};
use std::{path::PathBuf, process::Command};
#[test]
#[ignore = "requires CATENA_TEST_TOOLCHAIN"]
fn decodes_constructors_helpers_and_rejects_bad_exports() {
    let tc = PathBuf::from(std::env::var("CATENA_TEST_TOOLCHAIN").unwrap());
    let repo = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("lean");
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(dir.path().join("lakefile.toml"),format!("name = \"decoder_test\"\n[[require]]\nname = \"catena_lean\"\npath = {:?}\n[[lean_lib]]\nname = \"Decode\"\n",repo)).unwrap();
    std::fs::write(
        dir.path().join("Decode.lean"),
        include_str!("fixtures/Decode.lean"),
    )
    .unwrap();
    let out = Command::new(tc.join("bin/lake"))
        .current_dir(dir.path())
        .args(["--keep-toolchain", "build", "Decode"])
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stdout)
    );
    let out = Command::new(tc.join("bin/lake"))
        .current_dir(dir.path())
        .args(["--keep-toolchain", "env"])
        .arg(tc.join("bin/leanexport"))
        .args([
            "Decode",
            "--",
            "Decode.direct",
            "Decode.indirect",
            "Decode.tooDeep",
            "Decode.unsupported",
            "Decode.unknownCall",
            "Decode.wrongCallArity",
            "Decode.wrongCallType",
        ])
        .args(
            catena_lean_core::LeanCore::bundled()
                .unwrap()
                .describe()
                .unwrap()
                .always_exported_declarations,
        )
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let path = dir.path().join("decode.ndjson");
    std::fs::write(&path, out.stdout).unwrap();
    let content = std::fs::read(&path).unwrap();
    let core = LeanCore::bundled().unwrap();
    let direct_program = core.load_program(&content, "Decode.direct").unwrap();
    let direct = core.inspect_test_program(&direct_program).unwrap();
    let kinds: Vec<_> = direct["ast"]["parameters"]
        .as_array()
        .unwrap()
        .iter()
        .map(|p| p["value_type"]["kind"].as_str().unwrap())
        .collect();
    assert_eq!(
        kinds,
        ["bool", "u16", "u32", "u64", "f32", "mem", "u8", "bf16"]
    );
    let indirect = core.load_program(&content, "Decode.indirect").unwrap();
    assert_eq!(
        direct["ast"],
        core.inspect_test_program(&indirect).unwrap()["ast"]
    );
    for name in [
        "Decode.missing",
        "Decode.tooDeep",
        "Decode.unsupported",
        "Decode.unknownCall",
        "Decode.wrongCallArity",
        "Decode.wrongCallType",
    ] {
        assert!(
            core.load_program(&content, name).is_err(),
            "accepted {name}"
        );
    }
    let mut statements = Vec::new();
    let mut body = &direct["ast"]["body"];
    while body["kind"] == "seq" {
        statements.push(&body["args"][0]);
        body = &body["args"][1];
    }
    assert_eq!(statements.len(), 11);
    assert_eq!(statements[2]["args"][0], "λ");
    let expressions = statements[10]["args"].as_array().unwrap();
    assert_eq!(expressions.len(), 24);
    assert_eq!(statements[0]["args"][0]["kind"], "sameMemory");
    assert_eq!(
        expressions[6]["args"],
        json!({"kind":"mem","args":{"memory":"mem","byte_length":"17"}})
    );
    assert_eq!(expressions[13]["kind"], "memSize");
    assert_eq!(expressions[8]["args"], json!({"kind":"bool","args":true}));
    assert_eq!(expressions[9]["args"], json!({"kind":"u16","args":"65535"}));
    assert_eq!(
        expressions[10]["args"],
        json!({"kind":"u32","args":"4294967295"})
    );
    let values: Vec<&Value> = expressions[..5]
        .iter()
        .map(|e| &e["args"]["args"])
        .collect();
    assert_eq!(
        json!(values),
        json!(["255", "18446744073709551615", "42", "2147483648", "32705"])
    );
}
