//! Malformed exports must be rejected by the Lean parser through the public API.
use catena_core::{CoreBackend, VerifyRequest};
use catena_lean_core::LeanCore;
use serde_json::{Value, json};
fn content(records: &[Value]) -> Vec<u8> {
    let mut bytes = catena_lean_core::TRUSTED_ENVIRONMENT
        .split(|&b| b == b'\n')
        .next()
        .unwrap()
        .to_vec();
    bytes.push(b'\n');
    for r in records {
        serde_json::to_writer(&mut bytes, r).unwrap();
        bytes.push(b'\n');
    }
    bytes
}
#[test]
fn lean_rejects_malformed_records_before_admission() {
    let core = LeanCore::bundled().unwrap();
    let declaration = json!({"def":{"name":1,"levelParams":[],"type":0,"value":0,"hints":"abbrev","safety":"safe","all":[1]}});
    let cases = vec![
        (
            vec![
                json!({"in":1,"str":{"pre":0,"str":"x"}}),
                json!({"ie":0,"sort":0}),
                declaration.clone(),
                declaration,
            ],
            "Duplicate declaration",
        ),
        (
            vec![json!({"ie":0,"app":{"fn":1,"arg":0}})],
            "Expr not found",
        ),
        (
            vec![json!({"in":1,"str":{"pre":1,"str":"x"}})],
            "Name not found",
        ),
        (vec![json!({"il":1,"succ":1})], "Level not found"),
        (vec![json!({"ie":0,"sort":1})], "Level not found"),
        (
            vec![json!({"ie":0,"lam":{"name":1,"binderInfo":"default","type":0,"body":0}})],
            "Name not found",
        ),
        (vec![json!({"ie":1,"sort":0})], "non-contiguous"),
        (
            vec![json!({"ie":0,"sort":0}), json!({"ie":0,"sort":0})],
            "duplicate record ID",
        ),
        (vec![json!({"mystery":0})], "Unknown export object"),
        (
            vec![json!({"ie":0,"sort":0,"extra":true})],
            "Unknown export object",
        ),
        (
            vec![json!({"ie":0,"mdata":{"expr":0,"data":{}}})],
            "unsupported metadata expression",
        ),
    ];
    for (records, diagnostic) in cases {
        let bytes = content(&records);
        for error in [
            core.load_program(&bytes, "x").err(),
            core.verify(VerifyRequest {
                content_bytes: &bytes,
                program_name: "x",
                certificate_name: "cert",
            })
            .err(),
        ] {
            let error = error.expect("malformed export accepted").to_string();
            assert!(error.contains(diagnostic), "expected {diagnostic}: {error}");
        }
    }
}
#[test]
fn export_transport_and_metadata_are_checked() {
    let core = LeanCore::bundled().unwrap();
    for bytes in [
        vec![0xff],
        b"{}\n".to_vec(),
        b"\n".to_vec(),
        Vec::new(),
        b"{\"meta\":{\"lean\":{\"version\":\"wrong\"},\"format\":{\"version\":\"3.1.0\"}}}\n"
            .to_vec(),
        b"{\"meta\":{\"lean\":{\"version\":\"4.36.0\"},\"format\":{\"version\":\"wrong\"}}}\n"
            .to_vec(),
        vec![b' '; 4 * 1024 * 1024 + 1],
    ] {
        assert!(core.load_program(&bytes, "x").is_err());
    }
    let mut bytes = content(&[]);
    bytes.push(b'\n');
    assert!(core.load_program(&bytes, "x").is_err());
}

#[test]
fn lean_names_preserve_component_and_numeric_identity() {
    let core = LeanCore::bundled().unwrap();
    for (mut records, second) in [
        (
            vec![
                json!({"in":1,"str":{"pre":0,"str":"A.B"}}),
                json!({"in":2,"str":{"pre":0,"str":"A"}}),
                json!({"in":3,"str":{"pre":2,"str":"B"}}),
            ],
            3,
        ),
        (
            vec![
                json!({"in":1,"num":{"pre":0,"i":1}}),
                json!({"in":2,"str":{"pre":0,"str":"1"}}),
            ],
            2,
        ),
    ] {
        records.extend([
            json!({"il":1,"succ":0}),
            json!({"ie":0,"sort":0}),
            json!({"ie":1,"sort":1}),
        ]);
        for name in [1, second] {
            records.push(json!({"def":{"name":name,"levelParams":[],"type":1,"value":0,"hints":"abbrev","safety":"safe","all":[name]}}));
        }
        // Both distinct declarations must survive parsing and kernel checking.
        // Flattening their names would instead produce a duplicate declaration error.
        let error = core
            .load_program(&content(&records), "Missing")
            .err()
            .unwrap()
            .to_string();
        assert!(error.contains("program declaration not found"), "{error}");
    }
}
