use serde_json::{Value, json};
use std::{
    path::Path,
    process::{Command, Output},
};

fn run(root: &Path, args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_catena"))
        .current_dir(root)
        .args(args)
        .output()
        .unwrap()
}
fn ok(root: &Path, args: &[&str]) -> Vec<u8> {
    let output = run(root, args);
    assert!(
        output.status.success(),
        "{args:?}: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    output.stdout
}
fn save(root: &Path, name: &str, value: &Value) {
    std::fs::write(root.join(name), serde_json::to_vec(value).unwrap()).unwrap();
}
fn load(root: &Path, name: &str) -> Value {
    serde_json::from_slice(&std::fs::read(root.join(name)).unwrap()).unwrap()
}

// An external participant signs protocol bytes using the documented transport format.
fn signed_move(root: &Path, key_file: &str, action: catena_dispute::Action, output: &str) {
    use ed25519_dalek::{Signer, SigningKey};
    let seed: [u8; 32] =
        serde_json::from_value(load(root, key_file)["data"]["seed"].clone()).unwrap();
    let key = SigningKey::from_bytes(&seed);
    let agreement: catena_dispute::Agreement =
        serde_json::from_value(load(root, "agreement.json")["data"]["agreement"].clone()).unwrap();
    let digest = agreement.digest().unwrap();
    let action = action.to_bytes().unwrap();
    let sender = key.verifying_key().to_bytes();
    let mut bytes = b"catena-cli-dispute-v1\0".to_vec();
    for field in [b"move".as_slice(), &digest.0, &action, &sender] {
        bytes.extend((field.len() as u64).to_le_bytes());
        bytes.extend(field);
    }
    save(
        root,
        output,
        &json!({"version":1,"data":{"agreement":digest,"action":action,"sender":sender,"signature":key.sign(&bytes).to_bytes().to_vec()}}),
    );
}

#[test]
fn keygen_and_help_work_without_lean_tools() {
    let root = tempfile::tempdir().unwrap();
    for args in [
        vec!["dispute", "--help"],
        vec!["dispute", "keygen", "-o", "key.json"],
    ] {
        let output = Command::new(env!("CARGO_BIN_EXE_catena"))
            .current_dir(root.path())
            .env("PATH", "")
            .args(args)
            .output()
            .unwrap();
        assert!(output.status.success());
    }
    let original = std::fs::read(root.path().join("key.json")).unwrap();
    assert!(
        !run(root.path(), &["dispute", "keygen", "-o", "key.json"])
            .status
            .success()
    );
    assert_eq!(
        std::fs::read(root.path().join("key.json")).unwrap(),
        original
    );
}

#[test]
#[ignore = "requires the pinned Lean producer toolchain and leanexport"]
fn resume_authenticate_and_resolve_disputes() {
    let directory = tempfile::tempdir().unwrap();
    let root = directory.path();
    let core = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../catena-lean-core/lean")
        .canonicalize()
        .unwrap();
    std::fs::write(root.join("lakefile.toml"), format!("name = \"cli_dispute_test\"\n[[require]]\nname = \"catena_lean\"\npath = {:?}\n[[lean_lib]]\nname = \"Example\"\n",core)).unwrap();
    std::fs::write(
        root.join("lean-toolchain"),
        include_str!("../../catena-lean-core/lean/lean-toolchain"),
    )
    .unwrap();
    std::fs::write(
        root.join("Example.lean"),
        r#"import CatenaLean.Certification
namespace Example
open CatenaLean CatenaLean.Certification
def program : Stdlib.Program where
  parameters := []
  body := .ret [.lit (.u64 7)]
  outputs := [.u64]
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
    ok(
        root,
        &[
            "lean",
            "export",
            "Example",
            "--program",
            "Example.program",
            "--certificate",
            "Example.certificate",
            "-o",
            "export.ndjson",
        ],
    );
    let mut keys = Vec::new();
    for name in ["challenger.key", "provider.key", "arbiter.key"] {
        let result: Value =
            serde_json::from_slice(&ok(root, &["dispute", "keygen", "-o", name])).unwrap();
        keys.push(result["public_key"].as_str().unwrap().to_string());
    }
    save(
        root,
        "terms.json",
        &json!({"id":"01".repeat(32),"domain":"test","challenger":keys[0],"provider":keys[1],"limits":{"max_ticks":2,"max_state_bytes":1000000},"opens_at":1,"expires_at":100,"response_window":10}),
    );
    save(root, "inputs.json", &json!([]));
    ok(
        root,
        &[
            "dispute",
            "prepare",
            "export.ndjson",
            "--program",
            "Example.program",
            "--certificate",
            "Example.certificate",
            "--inputs",
            "inputs.json",
            "--terms",
            "terms.json",
            "--arbiter",
            &keys[2],
            "--output-dir",
            "case",
        ],
    );
    ok(
        root,
        &[
            "dispute",
            "sign",
            "case",
            "--agreement",
            "case/agreement.json",
            "--key",
            "challenger.key",
            "-o",
            "partial.json",
        ],
    );
    let mut tampered = load(root, "partial.json");
    tampered["data"]["challenger_signature"][0] = json!(
        tampered["data"]["challenger_signature"][0]
            .as_u64()
            .unwrap()
            ^ 1
    );
    save(root, "tampered.json", &tampered);
    assert!(
        !run(
            root,
            &[
                "dispute",
                "sign",
                "case",
                "--agreement",
                "tampered.json",
                "--key",
                "provider.key",
                "-o",
                "bad.json"
            ]
        )
        .status
        .success()
    );
    ok(
        root,
        &[
            "dispute",
            "sign",
            "case",
            "--agreement",
            "partial.json",
            "--key",
            "provider.key",
            "-o",
            "agreement.json",
        ],
    );
    save(
        root,
        "native.json",
        &json!({"status":"native_executed","entry":"Example.program","dialect":"cuda","execution":{"values":[{"kind":"u64","value":7}],"buffers":[]}}),
    );
    ok(
        root,
        &[
            "dispute",
            "claim",
            "case",
            "--agreement",
            "agreement.json",
            "--result",
            "native.json",
            "--key",
            "provider.key",
            "-o",
            "claim.json",
        ],
    );
    ok(
        root,
        &[
            "dispute",
            "move",
            "case",
            "--agreement",
            "agreement.json",
            "--action",
            "open",
            "--claim",
            "claim.json",
            "--key",
            "challenger.key",
            "-o",
            "open.json",
        ],
    );
    let apply = |history: Option<&str>, message: &str, height: &str, output: &str| {
        let mut args = vec![
            "dispute",
            "apply",
            "case",
            "--agreement",
            "agreement.json",
            "--message",
            message,
            "--height",
            height,
            "--key",
            "arbiter.key",
            "-o",
            output,
        ];
        if let Some(history) = history {
            args.extend(["--history", history]);
        }
        ok(root, &args)
    };
    apply(None, "open.json", "1", "h1.json");
    let mut altered = load(root, "open.json");
    altered["data"]["signature"][0] = json!(altered["data"]["signature"][0].as_u64().unwrap() ^ 1);
    save(root, "bad-move.json", &altered);
    assert!(
        !run(
            root,
            &[
                "dispute",
                "apply",
                "case",
                "--agreement",
                "agreement.json",
                "--message",
                "bad-move.json",
                "--key",
                "arbiter.key",
                "--height",
                "1",
                "-o",
                "bad.json"
            ]
        )
        .status
        .success()
    );
    assert!(!root.join("bad.json").exists());
    assert!(
        !run(
            root,
            &[
                "dispute",
                "apply",
                "case",
                "--agreement",
                "agreement.json",
                "--message",
                "open.json",
                "--key",
                "provider.key",
                "--height",
                "1",
                "-o",
                "bad.json"
            ]
        )
        .status
        .success()
    );
    assert!(
        !run(
            root,
            &[
                "dispute",
                "move",
                "case",
                "--agreement",
                "agreement.json",
                "--history",
                "h1.json",
                "--key",
                "provider.key",
                "--max-steps",
                "0",
                "-o",
                "budget.json"
            ]
        )
        .status
        .success()
    );
    assert!(!root.join("budget.json").exists());
    ok(
        root,
        &[
            "dispute",
            "move",
            "case",
            "--agreement",
            "agreement.json",
            "--history",
            "h1.json",
            "--key",
            "provider.key",
            "-o",
            "trace.json",
        ],
    );
    apply(Some("h1.json"), "trace.json", "2", "h2.json");
    assert!(
        !run(
            root,
            &[
                "dispute",
                "apply",
                "case",
                "--agreement",
                "agreement.json",
                "--history",
                "h2.json",
                "--message",
                "trace.json",
                "--height",
                "3",
                "--key",
                "arbiter.key",
                "-o",
                "stale.json"
            ]
        )
        .status
        .success()
    );
    ok(
        root,
        &[
            "dispute",
            "move",
            "case",
            "--agreement",
            "agreement.json",
            "--history",
            "h2.json",
            "--key",
            "provider.key",
            "-o",
            "midpoint.json",
        ],
    );
    apply(Some("h2.json"), "midpoint.json", "3", "h3.json");
    let no_disagreement: Value = serde_json::from_slice(&ok(
        root,
        &[
            "dispute",
            "move",
            "case",
            "--agreement",
            "agreement.json",
            "--history",
            "h3.json",
            "--key",
            "challenger.key",
            "-o",
            "choice.json",
        ],
    ))
    .unwrap();
    assert_eq!(no_disagreement["status"], "no_disagreement");
    assert!(!root.join("choice.json").exists());
    let position =
        serde_json::from_value(load(root, "h3.json")["data"][2]["position"].clone()).unwrap();
    signed_move(
        root,
        "challenger.key",
        catena_dispute::Action::Choose {
            previous: position,
            half: catena_dispute::Half::First,
        },
        "forced-choice.json",
    );
    apply(Some("h3.json"), "forced-choice.json", "4", "leaf.json");
    ok(
        root,
        &[
            "dispute",
            "move",
            "case",
            "--agreement",
            "agreement.json",
            "--history",
            "leaf.json",
            "--key",
            "provider.key",
            "-o",
            "step.json",
        ],
    );
    let verdict: Value =
        serde_json::from_slice(&apply(Some("leaf.json"), "step.json", "5", "verdict.json"))
            .unwrap();
    assert_eq!(verdict["outcome"], "ValidStep");
    let mut changed = load(root, "h3.json");
    changed["data"][0]["height"] = json!(2);
    save(root, "changed-history.json", &changed);
    assert!(
        !run(
            root,
            &[
                "dispute",
                "inspect",
                "case",
                "--agreement",
                "agreement.json",
                "--history",
                "changed-history.json"
            ]
        )
        .status
        .success()
    );
    let mut broken = load(root, "h3.json");
    broken["data"].as_array_mut().unwrap().remove(1);
    save(root, "broken-history.json", &broken);
    assert!(
        !run(
            root,
            &[
                "dispute",
                "inspect",
                "case",
                "--agreement",
                "agreement.json",
                "--history",
                "broken-history.json"
            ]
        )
        .status
        .success()
    );
    ok(
        root,
        &[
            "dispute",
            "move",
            "case",
            "--agreement",
            "agreement.json",
            "--history",
            "h3.json",
            "--action",
            "concede",
            "--key",
            "challenger.key",
            "-o",
            "concede.json",
        ],
    );
    let resolved: Value = serde_json::from_slice(&apply(
        Some("h3.json"),
        "concede.json",
        "4",
        "resolved.json",
    ))
    .unwrap();
    assert_eq!(resolved["outcome"], json!({"Conceded":"Challenger"}));
    ok(
        root,
        &[
            "dispute",
            "inspect",
            "case",
            "--agreement",
            "agreement.json",
            "--history",
            "resolved.json",
        ],
    );

    let mut native = load(root, "native.json");
    native["execution"]["values"][0]["value"] = json!(8);
    save(root, "false-native.json", &native);
    ok(
        root,
        &[
            "dispute",
            "claim",
            "case",
            "--agreement",
            "agreement.json",
            "--result",
            "false-native.json",
            "--key",
            "provider.key",
            "-o",
            "false-claim.json",
        ],
    );
    ok(
        root,
        &[
            "dispute",
            "move",
            "case",
            "--agreement",
            "agreement.json",
            "--action",
            "open",
            "--claim",
            "false-claim.json",
            "--key",
            "challenger.key",
            "-o",
            "false-open.json",
        ],
    );
    apply(None, "false-open.json", "1", "false-h1.json");
    assert!(
        !run(
            root,
            &[
                "dispute",
                "move",
                "case",
                "--agreement",
                "agreement.json",
                "--history",
                "false-h1.json",
                "--key",
                "provider.key",
                "-o",
                "false-trace.json"
            ]
        )
        .status
        .success()
    );
    assert!(!root.join("false-trace.json").exists());
    ok(
        root,
        &[
            "dispute",
            "move",
            "case",
            "--agreement",
            "agreement.json",
            "--history",
            "false-h1.json",
            "--action",
            "timeout",
            "--key",
            "challenger.key",
            "-o",
            "timeout.json",
        ],
    );
    assert!(
        !run(
            root,
            &[
                "dispute",
                "apply",
                "case",
                "--agreement",
                "agreement.json",
                "--history",
                "false-h1.json",
                "--message",
                "timeout.json",
                "--height",
                "10",
                "--key",
                "arbiter.key",
                "-o",
                "early.json"
            ]
        )
        .status
        .success()
    );
    let result: Value = serde_json::from_slice(&apply(
        Some("false-h1.json"),
        "timeout.json",
        "11",
        "timeout-history.json",
    ))
    .unwrap();
    assert_eq!(result["outcome"], json!({"Timeout":"Provider"}));
    let action_bytes: Vec<u8> =
        serde_json::from_value(load(root, "trace.json")["data"]["action"].clone()).unwrap();
    let mut action = catena_dispute::Action::from_bytes(&action_bytes).unwrap();
    if let catena_dispute::Action::ClaimTrace { previous, .. } = &mut action {
        *previous =
            serde_json::from_value(load(root, "false-h1.json")["data"][0]["position"].clone())
                .unwrap();
    } else {
        panic!("expected trace");
    }
    signed_move(root, "provider.key", action, "false-endpoint.json");
    let verdict: Value = serde_json::from_slice(&apply(
        Some("false-h1.json"),
        "false-endpoint.json",
        "2",
        "false-verdict.json",
    ))
    .unwrap();
    assert_eq!(verdict["outcome"], "InvalidEndpoint");
    std::fs::write(root.join("case/inputs.json"), b"[ ]").unwrap();
    assert!(
        !run(
            root,
            &[
                "dispute",
                "inspect",
                "case",
                "--agreement",
                "agreement.json",
                "--history",
                "h1.json"
            ]
        )
        .status
        .success()
    );
}
