//! Exercise real certificate admission before constructing a dispute job.
use catena_core::{CoreBackend, Heap, OutputData, VerifyRequest};
use catena_dispute::{AgreedLimits, Digest, Inputs, LocalLimits, Program, arbiter::Judge};
use catena_lean_core::LeanCore;
use std::{path::PathBuf, process::Command};

fn run(command: &mut Command) -> Vec<u8> {
    let output = command.output().unwrap();
    assert!(
        output.status.success(),
        "{}\n{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    output.stdout
}
#[test]
#[ignore = "requires the Lean producer toolchain and leanexport; run explicitly"]
fn verified_program_enters_the_dispute_api() {
    let toolchain = std::env::var_os("CATENA_LEAN_TOOLCHAIN")
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            PathBuf::from(
                String::from_utf8(run(Command::new("lean").arg("--print-prefix")))
                    .unwrap()
                    .trim(),
            )
        });
    let directory = tempfile::tempdir().unwrap();
    let core_source = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../catena-lean-core/lean")
        .canonicalize()
        .unwrap();
    std::fs::write(directory.path().join("lakefile.toml"), format!(
        "name = \"dispute_fixture\"\n[[require]]\nname = \"catena_lean\"\npath = {:?}\n[[lean_lib]]\nname = \"Fixture\"\n", core_source)).unwrap();
    std::fs::write(
        directory.path().join("Fixture.lean"),
        r#"
import CatenaLean.Certification
open CatenaLean CatenaLean.Certification
namespace Fixture
def program : Stdlib.Program where
  parameters := []
  body := .ret []
  validABI := ⟨⟨.nil⟩, by decide⟩
def certificate : ProgramCertificate program.toProgram
    (ABI.precondition program.parameters) (fun _ _ _ => True) where
  derivation := by
    rintro args initial ⟨_, bytes, rfl⟩
    exact ProgramValidity.abi_return args bytes rfl (fun _ _ => trivial)
end Fixture
"#,
    )
    .unwrap();
    run(Command::new(toolchain.join("bin/lake"))
        .current_dir(directory.path())
        .args(["--keep-toolchain", "build", "Fixture"]));
    let core = LeanCore::bundled().unwrap();
    let export = run(Command::new(toolchain.join("bin/lake"))
        .current_dir(directory.path())
        .args(["--keep-toolchain", "env"])
        .arg(toolchain.join("bin/leanexport"))
        .args(["Fixture", "--", "Fixture.program", "Fixture.certificate"])
        .args(core.describe().unwrap().always_exported_declarations));
    let verified = core
        .verify(VerifyRequest {
            content_bytes: &export,
            program_name: "Fixture.program",
            certificate_name: "Fixture.certificate",
        })
        .unwrap();
    let receipt = verified.receipt();
    assert_eq!(receipt["certificate_policy"], "hoare_derivation_v2");
    assert_eq!(receipt["checks"]["proofs"]["status"], "checked");
    assert_eq!(receipt["checks"]["admissibility"]["status"], "accepted");
    assert_eq!(
        receipt["checked_declarations"],
        receipt["checks"]["proofs"]["artifact_declarations"]
    );
    assert_eq!(
        receipt["permitted_axioms"],
        serde_json::json!(core.describe().unwrap().permitted_axioms)
    );
    for field in ["program", "precondition", "postcondition"] {
        assert!(
            !receipt["claim"][field]["expression"]
                .as_str()
                .unwrap()
                .is_empty()
        );
    }
    let program = Program::prepare(&core, &verified).unwrap();
    let input = Inputs {
        values: vec![],
        heap: Heap::new(),
    };
    let job = program
        .job(
            Digest([1; 32]),
            &input,
            AgreedLimits {
                max_ticks: 2,
                max_state_bytes: 1_000_000,
            },
        )
        .unwrap();
    Judge::new(&program, &job, &input).unwrap();
    let output = program.commit_output(&job, &OutputData(vec![])).unwrap();
    let mut session = program
        .session(&job, &input, LocalLimits::default())
        .unwrap();
    let (ticks, hash, opening) = session.trace_claim(output).unwrap();
    assert_eq!(ticks, 2);
    assert!(!opening.is_empty());
    assert_eq!(session.open(ticks, hash).unwrap(), opening);
}
