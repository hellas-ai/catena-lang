//! Proof validity and Catena admissibility are separate obligations.
use catena_core::CoreBackend;
use catena_core::VerifyRequest;
use serde_json::{Value, json};
use std::{path::Path, process::Command};

fn export(tc: &Path, project: &Path, module: &str, roots: &[&str]) -> Vec<u8> {
    let output = Command::new(tc.join("bin/lake"))
        .current_dir(project)
        .args(["--keep-toolchain", "build", module])
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{}\n{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    let output = Command::new(tc.join("bin/lake"))
        .current_dir(project)
        .args(["--keep-toolchain", "env"])
        .arg(tc.join("bin/leanexport"))
        .args([module, "--"])
        .args(roots)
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
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    output.stdout
}

#[test]
#[ignore = "requires CATENA_TEST_TOOLCHAIN with leanexport"]
fn lifetime_certificate_is_bound_to_the_generated_program() {
    let tc = std::env::var("CATENA_TEST_TOOLCHAIN").unwrap();
    let project = tempfile::tempdir().unwrap();
    let lean = Path::new(env!("CARGO_MANIFEST_DIR")).join("lean");
    std::fs::write(project.path().join("lakefile.toml"), format!(
        "name = \"lifecycle_verification\"\n[[require]]\nname = \"catena_lean\"\npath = {:?}\n[[lean_lib]]\nname = \"Certificate\"\nroots = [\"Certificate\", \"Program\", \"Proofs.Lifecycle\"]\n", lean)).unwrap();
    std::fs::create_dir(project.path().join("Proofs")).unwrap();
    std::fs::write(
        project.path().join("Program.lean"),
        include_str!("../../catena-runtime/examples/memory-lifecycle/Program.lean"),
    )
    .unwrap();
    std::fs::write(
        project.path().join("Proofs/Lifecycle.lean"),
        include_str!("../../catena-runtime/examples/memory-lifecycle/Proofs/Lifecycle.lean"),
    )
    .unwrap();
    let certificate = format!(
        "{}\n def differentProgram : CatenaLean.Stdlib.Program := {{ MemoryLifecycle.program with body := .ret [] }}\n",
        include_str!("../../catena-runtime/examples/memory-lifecycle/Certificate.lean")
    );
    std::fs::write(project.path().join("Certificate.lean"), certificate).unwrap();
    let bytes = export(
        Path::new(&tc),
        project.path(),
        "Certificate",
        &[
            "MemoryLifecycle.program",
            "MemoryLifecycle.certificate",
            "differentProgram",
        ],
    );
    let core = catena_lean_core::LeanCore::bundled().unwrap();
    let verified = core
        .verify(VerifyRequest {
            content_bytes: &bytes,
            program_name: "MemoryLifecycle.program",
            certificate_name: "MemoryLifecycle.certificate",
        })
        .unwrap();
    assert_eq!(
        verified.receipt()["certificate_policy"],
        "lifetime_derivation_v1"
    );
    assert_eq!(
        verified.receipt()["certificate_type"],
        "CatenaLean.Lifetime.Certificate"
    );
    for dialect in ["cuda", "hip"] {
        let generated = core
            .codegen(catena_core::ProgramUse::Verified(&verified), dialect)
            .unwrap();
        assert!(generated.source.contains("catena_mem_alloc("));
        assert!(generated.source.contains("catena_mem_free("));
        assert_eq!(generated.functions[0].outputs[0].kind, "mem");
    }
    let mismatch = core
        .verify(VerifyRequest {
            content_bytes: &bytes,
            program_name: "differentProgram",
            certificate_name: "MemoryLifecycle.certificate",
        })
        .err()
        .unwrap();
    assert!(
        mismatch
            .to_string()
            .contains("program does not match lifetime certificate")
    );
    // Allocation syntax must not silently pass through the step interpreter.
    let machine = core
        .machine(catena_core::ProgramUse::Verified(&verified))
        .unwrap();
    assert!(machine.initialize(&[], &catena_core::Heap::new()).is_err());
}

// Select by the exported name, not unstable numeric IDs.
fn mutate(bytes: &[u8], name: &str, mut change: impl FnMut(&mut Value)) -> Vec<u8> {
    let mut names = vec![String::new()];
    let mut output = Vec::new();
    let mut found = false;
    for line in bytes.split(|&b| b == b'\n').filter(|l| !l.is_empty()) {
        let mut r: Value = serde_json::from_slice(line).unwrap();
        if r.get("in").is_some() {
            let v = r.get("str").or_else(|| r.get("num")).unwrap();
            let parent = &names[v["pre"].as_u64().unwrap() as usize];
            let suffix = v["str"]
                .as_str()
                .map(str::to_owned)
                .unwrap_or_else(|| v["i"].to_string());
            names.push(if parent.is_empty() {
                suffix
            } else {
                format!("{parent}.{suffix}")
            });
        } else if ["def", "thm", "opaque", "axiom"]
            .iter()
            .filter_map(|k| r.get(k))
            .any(|v| {
                v["name"]
                    .as_u64()
                    .is_some_and(|id| names[id as usize] == name)
            })
        {
            change(&mut r);
            found = true;
        }
        serde_json::to_writer(&mut output, &r).unwrap();
        output.push(b'\n');
    }
    assert!(found, "missing mutation target {name}");
    output
}

#[test]
#[ignore = "requires CATENA_TEST_TOOLCHAIN with leanexport"]
fn kernel_proofs_and_catena_admissibility_are_both_required() {
    let tc = std::env::var("CATENA_TEST_TOOLCHAIN").unwrap();
    let tc = Path::new(&tc);
    let project = tempfile::tempdir().unwrap();
    let lean = Path::new(env!("CARGO_MANIFEST_DIR")).join("lean");
    std::fs::write(project.path().join("lakefile.toml"), format!(
        "name = \"verification_test\"\n[[require]]\nname = \"catena_lean\"\npath = {:?}\n[[lean_lib]]\nname = \"Verification\"\n", lean)).unwrap();
    std::fs::write(
        project.path().join("Verification.lean"),
        include_str!("fixtures/Verification.lean"),
    )
    .unwrap();
    let bytes = export(
        tc,
        project.path(),
        "Verification",
        &[
            "Verification.program",
            "Verification.certificate",
            "Verification.raw",
            "Verification.other",
            "Verification.differentOutputs",
            "Verification.falsePreCertificate",
            "Verification.foreignCertificate",
            "Verification.notCertificate",
        ],
    );
    // The consumer API returns proof admission and the program as one value.
    use catena_core::ProgramUse;
    let backend = catena_lean_core::LeanCore::bundled().unwrap();
    let verified = backend
        .verify(VerifyRequest {
            content_bytes: &bytes,
            program_name: "Verification.program",
            certificate_name: "Verification.certificate",
        })
        .unwrap();
    assert_eq!(verified.receipt()["status"], "verified_program");
    use sha2::{Digest, Sha256};
    assert_eq!(
        verified.receipt()["content_sha256"],
        format!("{:x}", Sha256::digest(&bytes))
    );
    let machine = backend.machine(ProgramUse::Verified(&verified)).unwrap();
    let state = machine.initialize(&[], &catena_core::Heap::new()).unwrap();
    assert_eq!(
        machine
            .advance(&state, 10)
            .unwrap()
            .configuration
            .execution_status()
            .unwrap(),
        catena_core::ExecutionStatus::Halted
    );
    assert!(
        backend
            .codegen(ProgramUse::Verified(&verified), "cuda")
            .is_ok()
    );
    let saved = verified.program().export().unwrap();
    assert_eq!(saved, bytes);
    assert_eq!(verified.program().name(), "Verification.program");
    assert!(
        backend
            .load_program(
                br#"{"status":"decoded_program","ast":{}}"#,
                "Verification.program"
            )
            .is_err()
    );
    let reloaded: catena_core::Program = backend
        .load_program(&saved, verified.program().name())
        .unwrap();
    assert!(
        backend
            .machine(ProgramUse::AllowUnverified(&reloaded))
            .is_ok()
    );

    let core = &backend;
    assert_eq!(verified.receipt()["checks"]["proofs"]["status"], "checked");
    assert_eq!(
        verified.receipt()["checks"]["admissibility"]["status"],
        "accepted"
    );
    // Repeated verification still checks new input against the fixed trusted environment.
    assert!(
        core.verify(VerifyRequest {
            content_bytes: &bytes,
            program_name: "Verification.program",
            certificate_name: "Verification.certificate"
        })
        .is_ok()
    );
    for (program, certificate, diagnostic) in [
        (
            "Verification.differentOutputs",
            "Verification.certificate",
            "program or execution environments do not match",
        ),
        (
            "Verification.raw",
            "Verification.certificate",
            "program must have type Stdlib.Program",
        ),
        (
            "Verification.other",
            "Verification.certificate",
            "program or execution environments do not match",
        ),
        (
            "Verification.program",
            "Verification.falsePreCertificate",
            "certificate precondition",
        ),
        (
            "Verification.program",
            "Verification.foreignCertificate",
            "program or execution environments do not match",
        ),
        (
            "Verification.program",
            "Verification.notCertificate",
            "expected a direct application",
        ),
    ] {
        let error = core
            .verify(VerifyRequest {
                content_bytes: &bytes,
                program_name: program,
                certificate_name: certificate,
            })
            .err()
            .unwrap()
            .to_string();
        assert!(
            error.contains("admissibility check failed") && error.contains(diagnostic),
            "{error}"
        );
    }
    let bad_proof = mutate(&bytes, "Verification.certificate", |r| {
        r["def"]["value"] = r["def"]["type"].clone()
    });
    let error = core
        .verify(VerifyRequest {
            content_bytes: &bad_proof,
            program_name: "Verification.program",
            certificate_name: "Verification.certificate",
        })
        .err()
        .unwrap()
        .to_string();
    assert!(error.contains("proof checking failed"), "{error}");
    assert!(
        core.load_program(&bad_proof, "Verification.program")
            .is_err()
    );

    // Both verification and loading enforce the bundled trusted meanings.
    let shadowed = mutate(&bytes, "CatenaLean.Stdlib.Program.toProgram", |r| {
        r["def"]["hints"] = json!("opaque");
    });
    let error = core
        .verify(VerifyRequest {
            content_bytes: &shadowed,
            program_name: "Verification.program",
            certificate_name: "Verification.certificate",
        })
        .err()
        .unwrap()
        .to_string();
    assert!(error.contains("trusted environment mismatch"), "{error}");
    let error = core
        .load_program(&shadowed, "Verification.program")
        .err()
        .unwrap()
        .to_string();
    assert!(error.contains("trusted environment mismatch"), "{error}");
    assert!(core.load_program(&bytes, "Verification.raw").is_err());
    for safety in ["unsafe", "partial"] {
        let bad = mutate(&bytes, "Verification.notCertificate", |r| {
            r["def"]["safety"] = json!(safety)
        });
        let error = core
            .verify(VerifyRequest {
                content_bytes: &bad,
                program_name: "Verification.program",
                certificate_name: "Verification.certificate",
            })
            .err()
            .unwrap()
            .to_string();
        assert!(
            error.contains("unsupported unsafe or partial declaration"),
            "{error}"
        );
    }
    let axiom = mutate(&bytes, "Verification.certificate", |r| {
        let mut declaration = r["def"].take();
        for field in ["value", "hints", "safety", "all"] {
            declaration.as_object_mut().unwrap().remove(field);
        }
        declaration["isUnsafe"] = json!(false);
        *r = json!({"axiom":declaration});
    });
    let error = core
        .verify(VerifyRequest {
            content_bytes: &axiom,
            program_name: "Verification.program",
            certificate_name: "Verification.certificate",
        })
        .err()
        .unwrap()
        .to_string();
    assert!(error.contains("unpermitted axiom"), "{error}");
}
