//! Verify that an application can use the native backend without linking the CLI.
use catena_core::CoreBackend;
use catena_lean_core::LeanCore;

#[test]
fn backend_links_and_initializes_without_cli() {
    let backend = LeanCore::bundled().unwrap();
    let description = backend.describe().unwrap();
    assert_eq!(description.implementation, "lean");
    assert_eq!(
        description.trusted_environment_sha256,
        digest(catena_lean_core::TRUSTED_ENVIRONMENT)
    );
    assert!(!description.build_sha256.is_empty());

    let manifest: serde_json::Value = serde_json::from_slice(catena_lean_core::MANIFEST).unwrap();
    assert_eq!(
        manifest["identity"]["source_files"]["lean/CatenaLean/Api/FFI.lean"],
        digest(include_bytes!("../lean/CatenaLean/Api/FFI.lean"))
    );
}

#[test]
fn producer_always_exported_declarations_match_the_bundled_configuration() {
    let config: serde_json::Value =
        serde_json::from_str(include_str!("../lean/trusted-environment.json")).unwrap();
    assert_eq!(
        serde_json::to_value(
            catena_lean_core::LeanCore::bundled()
                .unwrap()
                .describe()
                .unwrap()
                .always_exported_declarations
        )
        .unwrap(),
        config["always_exported_declarations"]
    );
    let manifest: serde_json::Value = serde_json::from_slice(catena_lean_core::MANIFEST).unwrap();
    assert_eq!(
        manifest["identity"]["source_files"]["lean/trusted-environment.json"],
        digest(include_bytes!("../lean/trusted-environment.json"))
    );
}

fn digest(bytes: &[u8]) -> String {
    use sha2::{Digest, Sha256};
    format!("{:x}", Sha256::digest(bytes))
}

#[test]
fn trusted_environment_exports_premises_not_semantic_consequences() {
    use serde_json::{Value, json};
    // Inspect the build output in this test only; production declaration parsing is in Lean.
    let mut names = vec![json!([])];
    let mut declarations = std::collections::BTreeSet::new();
    for line in catena_lean_core::TRUSTED_ENVIRONMENT
        .split(|&b| b == b'\n')
        .filter(|l| !l.is_empty())
    {
        let record: Value = serde_json::from_slice(line).unwrap();
        if record.get("in").is_some() {
            let part = record.get("str").or_else(|| record.get("num")).unwrap();
            let mut name = names[part["pre"].as_u64().unwrap() as usize]
                .as_array()
                .unwrap()
                .clone();
            name.push(part.get("str").unwrap_or(&part["i"]).clone());
            names.push(json!(name));
        }
        for tag in ["def", "thm", "opaque", "axiom", "quot"] {
            if let Some(declaration) = record.get(tag) {
                declarations
                    .insert(names[declaration["name"].as_u64().unwrap() as usize].to_string());
            }
        }
        if let Some(group) = record.get("inductive") {
            for field in ["types", "ctors", "recs"] {
                for declaration in group[field].as_array().unwrap() {
                    declarations
                        .insert(names[declaration["name"].as_u64().unwrap() as usize].to_string());
                }
            }
        }
    }
    let key = |n: &str| json!(n.split('.').collect::<Vec<_>>()).to_string();
    let config: Value =
        serde_json::from_str(include_str!("../lean/trusted-environment.json")).unwrap();
    for field in [
        "verification_contract_declarations",
        "always_exported_declarations",
    ] {
        for name in config[field].as_array().unwrap() {
            let name = name.as_str().unwrap();
            assert!(declarations.contains(&key(name)), "missing {name}");
        }
    }
    for name in [
        "CatenaLean.Certification.ProgramCertificate.call",
        "CatenaLean.RaceFree",
        "CatenaLean.Program.run",
        "CatenaLean.Total",
    ] {
        assert!(!declarations.contains(&key(name)), "unexpected {name}");
    }
}
