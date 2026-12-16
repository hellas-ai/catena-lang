use std::{
    path::Path,
    process::{Command, Output},
};

fn catena(args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_catena"))
        .args(args)
        .output()
        .unwrap()
}
fn success(output: Output) -> Vec<u8> {
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    output.stdout
}

#[test]
fn help_and_invalid_arguments_do_not_require_lean() {
    let output = Command::new(env!("CARGO_BIN_EXE_catena"))
        .env("PATH", "")
        .arg("--help")
        .output()
        .unwrap();
    let help = String::from_utf8(success(output)).unwrap();
    for command in ["lean", "verify", "codegen"] {
        assert!(help.contains(command));
    }
    let output = catena(&[
        "codegen",
        "missing.ndjson",
        "--program",
        "P.program",
        "--target",
        "cuda",
    ]);
    assert_eq!(output.status.code(), Some(2));
}

#[test]
#[ignore = "requires the pinned Lean toolchain and leanexport"]
fn export_verify_and_codegen() {
    let project = tempfile::tempdir().unwrap();
    let core = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../catena-lean-core/lean")
        .canonicalize()
        .unwrap();
    std::fs::write(project.path().join("lakefile.toml"), format!(
        "name = \"cli_test\"\n[[require]]\nname = \"catena_lean\"\npath = {:?}\n[[lean_lib]]\nname = \"Example\"\n", core)).unwrap();
    std::fs::write(
        project.path().join("lean-toolchain"),
        include_str!("../../catena-lean-core/lean/lean-toolchain"),
    )
    .unwrap();
    std::fs::write(
        project.path().join("Example.lean"),
        r#"import CatenaLean.Certification
namespace Example
open CatenaLean CatenaLean.Certification
def program : Stdlib.Program where
  parameters := []
  body := .ret []
  validABI := ⟨⟨.nil⟩, by decide⟩
def certificate : ProgramCertificate program.toProgram
    (ABI.precondition program.parameters) (fun _ _ _ => True) where
  derivation := by
    rintro args initial ⟨_, bytes, rfl⟩
    exact ProgramValidity.abi_return args bytes rfl (fun _ _ => trivial)
end Example
"#,
    )
    .unwrap();
    let artifact = project.path().join("example.ndjson");
    let export_args = [
        "lean",
        "export",
        "Example",
        "--project",
        project.path().to_str().unwrap(),
        "--program",
        "Example.program",
        "--certificate",
        "Example.certificate",
        "-o",
        artifact.to_str().unwrap(),
    ];
    assert!(success(catena(&export_args)).is_empty());
    let original = std::fs::read(&artifact).unwrap();
    assert!(!original.is_empty());
    assert!(!catena(&export_args).status.success());
    assert_eq!(std::fs::read(&artifact).unwrap(), original);

    // Consumers work with no external Lean executables on PATH.
    let consume = |args: &[&str]| {
        Command::new(env!("CARGO_BIN_EXE_catena"))
            .env("PATH", "")
            .args(args)
            .output()
            .unwrap()
    };
    let input = artifact.to_str().unwrap();
    let receipt: serde_json::Value = serde_json::from_slice(&success(consume(&[
        "verify",
        input,
        "--program",
        "Example.program",
        "--certificate",
        "Example.certificate",
    ])))
    .unwrap();
    assert_eq!(receipt["status"], "verified_program");
    let module: serde_json::Value = serde_json::from_slice(&success(consume(&[
        "codegen",
        input,
        "--program",
        "Example.program",
        "--certificate",
        "Example.certificate",
        "--target",
        "cuda",
        "--json",
    ])))
    .unwrap();
    assert_eq!(module["dialect"], "cuda");
    assert!(!module["source"].as_str().unwrap().is_empty());
    assert!(
        !success(consume(&[
            "codegen",
            input,
            "--program",
            "Example.program",
            "--allow-unverified",
            "--target",
            "hip",
        ]))
        .is_empty()
    );
    let directory = project.path().join("generated");
    let folder_args = [
        "codegen",
        input,
        "--program",
        "Example.program",
        "--certificate",
        "Example.certificate",
        "--target",
        "cuda",
        "--output-dir",
        directory.to_str().unwrap(),
    ];
    assert!(success(consume(&folder_args)).is_empty());
    let meta: serde_json::Value =
        serde_json::from_slice(&std::fs::read(directory.join("meta.json")).unwrap()).unwrap();
    assert_eq!(meta["source_file"], "source.cu");
    assert!(meta.get("source").is_none());
    assert_eq!(
        std::fs::read_to_string(directory.join("source.cu")).unwrap(),
        module["source"].as_str().unwrap()
    );
    assert!(!consume(&folder_args).status.success());
    let rejected = consume(&[
        "codegen",
        input,
        "--program",
        "Example.program",
        "--certificate",
        "Example.missing",
        "--target",
        "cuda",
    ]);
    assert!(!rejected.status.success());
    assert!(rejected.stdout.is_empty());
}
