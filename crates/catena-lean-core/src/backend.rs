//! Core adapter backed by Lean-owned handles.
use crate::ffi::{self, Handle, json_call};
use catena_core::{
    Configuration, ConfigurationData, CoreBackend, CoreDescription, ExecutionOutcome, Machine,
    Program, ProgramData, ProgramUse, Result, VerifiedProgram, VerifyRequest, parse_json,
};
use serde::Deserialize;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::sync::OnceLock;

/// Core and trusted environment built and linked together by this crate.
pub struct LeanCore;
impl LeanCore {
    pub fn bundled() -> Result<Self> {
        ffi::initialize()?;
        Ok(Self)
    }
}
#[cfg(feature = "test-support")]
impl LeanCore {
    /// Test fixtures only; unavailable in production builds.
    #[doc(hidden)]
    pub fn load_test_program(&self, bytes: &[u8]) -> Result<Program> {
        let fixture = parse_json(bytes)?;
        let name = fixture["declaration"]
            .as_str()
            .ok_or("missing fixture declaration")?;
        let (handle, _) = ffi::call("test_load_program", bytes.to_vec(), None, None)?;
        self.wrap_program(handle, bytes, name)
    }
    /// Inspect fixture syntax for decoder/codegen regression tests only.
    #[doc(hidden)]
    pub fn inspect_test_program(&self, program: &Program) -> Result<Value> {
        Ok(json_call(
            "test_export_program",
            json!({}),
            Some(&self.program(program)?.handle),
            None,
        )?
        .1)
    }
}
struct Metadata {
    description: CoreDescription,
    binding: Value,
}
fn metadata() -> Result<&'static Metadata> {
    static METADATA: OnceLock<std::result::Result<Metadata, String>> = OnceLock::new();
    METADATA
        .get_or_init(|| load_metadata().map_err(|e| e.to_string()))
        .as_ref()
        .map_err(|e| e.clone().into())
}
fn load_metadata() -> Result<Metadata> {
    let (_, mut d) = json_call("abi", json!({}), None, None)?;
    let manifest: Value = serde_json::from_slice(crate::MANIFEST)?;
    d["implementation"] = json!("lean");
    d["build_sha256"] = manifest["build_sha256"].clone();
    d["trusted_environment_sha256"] = manifest["identity"]["trusted_environment_sha256"].clone();
    d["proof_checkers"] = json!(["lean"]);
    d["execution_profile"]["target"] = json!(std::env::consts::ARCH);
    d["execution_profile"]["os"] = json!(std::env::consts::OS);
    use catena_core::Capability::*;
    d["capabilities"] = json!([
        Verify,
        LoadProgram,
        Codegen,
        Initialize,
        Step,
        Advance,
        CheckTransition,
        ExecutionStatus,
        CanonicalStructure,
        ReturnedOutput,
        ValidateOutputShape
    ]);
    let description: CoreDescription = serde_json::from_value(d)?;
    let binding = json!({"core_build":description.build_sha256,"execution_profile":description.execution_profile});
    Ok(Metadata {
        description,
        binding,
    })
}

#[derive(Deserialize)]
struct VerificationFacts {
    checked_declarations: u64,
    trusted_environment_declarations: u64,
    matched_trusted_environment_declarations: u64,
    certificate_policy: String,
    certificate_type: String,
    claim: [String; 3],
}

#[derive(Deserialize)]
struct GeneratedCode {
    dialect: catena_core::codegen::Dialect,
    source: String,
    compiler_flags: Vec<String>,
    memory_identities: std::collections::BTreeMap<String, u64>,
    function: catena_core::codegen::GeneratedFunction,
}

struct LeanProgram {
    handle: Handle,
    binding: Value,
    content_bytes: Vec<u8>,
    program_name: String,
}
impl ProgramData for LeanProgram {
    fn name(&self) -> &str {
        &self.program_name
    }
    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
    fn export(&self) -> Result<Vec<u8>> {
        Ok(self.content_bytes.clone())
    }
    fn validate_output_shape(&self, output: &catena_core::OutputData) -> Result<()> {
        let shapes = output
            .0
            .iter()
            .map(|value| {
                Ok(match value {
                    catena_core::OutputValue::Scalar(v) => json!({
                        "kind":"scalar", "value":map_value(serde_json::to_value(v)?, true)?
                    }),
                    catena_core::OutputValue::Buffer(bytes) => {
                        json!({"kind":"buffer", "value":bytes.len()})
                    }
                })
            })
            .collect::<Result<Vec<_>>>()?;
        json_call(
            "validate_output_shape",
            json!(shapes),
            Some(&self.handle),
            None,
        )?;
        Ok(())
    }
}
struct LeanConfiguration {
    handle: Handle,
    binding: Value,
    status: OnceLock<catena_core::ExecutionStatus>,
}
impl ConfigurationData for LeanConfiguration {
    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
    fn export(&self) -> Result<Vec<u8>> {
        Ok(serde_json::to_vec(&self.snapshot()?)?)
    }
    fn execution_status(&self) -> Result<catena_core::ExecutionStatus> {
        if let Some(status) = self.status.get() {
            return Ok(*status);
        }
        let (_, reply) = json_call("execution_status", json!({}), Some(&self.handle), None)?;
        let status = serde_json::from_value(reply)?;
        let _ = self.status.set(status);
        Ok(status)
    }
    fn canonical_structure(&self) -> Result<catena_core::Structure> {
        SnapshotStructure::from_json(self.snapshot()?, 0)
    }
    fn returned_output(&self) -> Result<Option<catena_core::OutputData>> {
        let (_, mut reply) = json_call(
            "returned_output",
            json!({"max_bytes":catena_core::MAX_EXPORT}),
            Some(&self.handle),
            None,
        )?;
        if reply.is_null() {
            return Ok(None);
        }
        for item in reply.as_array_mut().ok_or("expected output array")? {
            if item["kind"] == "scalar" {
                item["value"] = map_value(item["value"].clone(), false)?;
            }
        }
        Ok(Some(serde_json::from_value(reply)?))
    }
}
impl LeanConfiguration {
    fn snapshot(&self) -> Result<Value> {
        let (_, machine) = json_call("snapshot", json!({}), Some(&self.handle), None)?;
        Ok(json!({"snapshot_version":1,
            "core_build":self.binding["core_build"],
            "execution_profile":self.binding["execution_profile"], "machine":machine}))
    }
}

impl LeanCore {
    fn wrap_program(
        &self,
        handle: Handle,
        content_bytes: &[u8],
        program_name: &str,
    ) -> Result<Program> {
        Ok(Program::new(LeanProgram {
            handle,
            content_bytes: content_bytes.to_vec(),
            program_name: program_name.into(),
            binding: self.binding()?.clone(),
        }))
    }
    fn binding(&self) -> Result<&'static Value> {
        Ok(&metadata()?.binding)
    }
    fn program<'a>(&self, p: &'a Program) -> Result<&'a LeanProgram> {
        let p = p.backend::<LeanProgram>()?;
        if p.binding != *self.binding()? {
            return Err("program core build or execution profile mismatch".into());
        }
        Ok(p)
    }
    fn configuration<'a>(&self, c: &'a Configuration) -> Result<&'a LeanConfiguration> {
        let c = c.backend::<LeanConfiguration>()?;
        if c.binding != *self.binding()? {
            return Err("configuration core build or execution profile mismatch".into());
        }
        Ok(c)
    }
    fn wrap(&self, handle: Handle) -> Result<Configuration> {
        Ok(Configuration::new(LeanConfiguration {
            handle,
            binding: self.binding()?.clone(),
            status: OnceLock::new(),
        }))
    }
    fn outcome(&self, handle: Handle, reply: Value) -> Result<ExecutionOutcome> {
        let configuration = self.wrap(handle)?;
        // Cache known status; leave unknown status lazy rather than assuming Running.
        if !reply["execution_status"].is_null() {
            let status = serde_json::from_value(reply["execution_status"].clone())?;
            let _ = configuration
                .backend::<LeanConfiguration>()?
                .status
                .set(status);
        }
        Ok(ExecutionOutcome {
            configuration,
            steps: reply["steps"].as_u64().ok_or("missing step count")?,
        })
    }
}
impl CoreBackend for LeanCore {
    fn load_program(&self, content_bytes: &[u8], program_name: &str) -> Result<Program> {
        let (handle, _) = json_call(
            "load_program",
            json!({"content":export_text(content_bytes)?, "program_name":program_name}),
            None,
            None,
        )?;
        self.wrap_program(handle, content_bytes, program_name)
    }
    fn machine(&self, program: ProgramUse<'_>) -> Result<Box<dyn Machine + '_>> {
        let program = program.program();
        self.program(program)?;
        Ok(Box::new(LeanMachine {
            core: self,
            program: program.clone(),
        }))
    }
    fn describe(&self) -> Result<CoreDescription> {
        Ok(metadata()?.description.clone())
    }
    fn verify(&self, r: VerifyRequest<'_>) -> Result<VerifiedProgram> {
        let (handle, facts) = json_call(
            "verify",
            json!({"content":export_text(r.content_bytes)?, "program_name":r.program_name,
                "certificate_name":r.certificate_name}),
            None,
            None,
        )?;
        let description = self.describe()?;
        let facts: VerificationFacts = serde_json::from_value(facts)?;
        let mut receipt = json!({
            "checked_declarations": facts.checked_declarations,
            "checks": {
                "proofs": {"status":"checked", "artifact_declarations":facts.checked_declarations,
                    "trusted_environment_declarations":facts.trusted_environment_declarations},
                "admissibility": {"status":"accepted", "trusted_environment":true, "program":true, "certificate":true}
            },
            "certificate_policy": facts.certificate_policy,
            "certificate_type": facts.certificate_type,
            "matched_trusted_environment_declarations": facts.matched_trusted_environment_declarations,
            "permitted_axioms": description.permitted_axioms,
            "claim": {
                "program":{"expression":facts.claim[0]},
                "precondition":{"expression":facts.claim[1]},
                "postcondition":{"expression":facts.claim[2]}
            }
        });
        receipt["status"] = json!("verified_program");
        receipt["content_sha256"] = json!(format!("{:x}", Sha256::digest(r.content_bytes)));
        receipt["trusted_environment_sha256"] = json!(description.trusted_environment_sha256);
        receipt["certificate"] = json!(r.certificate_name);
        receipt["program"] = json!({"declaration":r.program_name});
        receipt["checker"] = json!({"name":"lean-kernel", "version":crate::LEAN_VERSION});
        receipt["scope"] = json!(
            "Checked DSL certificate and acceptance policy. Native code generation and the executable canonical machine are outside the certificate soundness guarantee."
        );
        receipt["core"] = serde_json::to_value(description)?;
        let program = self.wrap_program(handle, r.content_bytes, r.program_name)?;
        Ok(VerifiedProgram::from_backend_verification(program, receipt))
    }
    fn codegen(
        &self,
        program: ProgramUse<'_>,
        target: &str,
    ) -> Result<catena_core::GeneratedModule> {
        let (_, module) = json_call(
            "codegen",
            json!({"target":target}),
            Some(&self.program(program.program())?.handle),
            None,
        )?;
        let generated: GeneratedCode = serde_json::from_value(module)?;
        Ok(catena_core::GeneratedModule {
            schema_version: 7,
            dialect: generated.dialect,
            source: generated.source,
            compiler_flags: generated.compiler_flags,
            memory_identities: generated.memory_identities,
            functions: vec![generated.function],
        })
    }
}
struct LeanMachine<'a> {
    core: &'a LeanCore,
    program: Program,
}
impl Machine for LeanMachine<'_> {
    fn program(&self) -> &Program {
        &self.program
    }
    fn restore(&self, bytes: &[u8]) -> Result<Configuration> {
        let envelope = parse_json(bytes)?;
        let descriptor = self.core.describe()?;
        if envelope["snapshot_version"] != 1
            || envelope["core_build"] != descriptor.build_sha256
            || envelope["execution_profile"] != serde_json::to_value(descriptor.execution_profile)?
        {
            return Err("snapshot core build or execution profile mismatch".into());
        }
        let (handle, _) = json_call(
            "restore",
            envelope["machine"].clone(),
            Some(&self.core.program(&self.program)?.handle),
            None,
        )?;
        self.core.wrap(handle)
    }
    fn initialize(
        &self,
        inputs: &[catena_core::Value],
        heap: &catena_core::Heap,
    ) -> Result<Configuration> {
        let (handle, _) = json_call(
            "initialize",
            json!({"inputs":inputs_to_lean(inputs)?, "heap":heap_to_lean(heap)?}),
            Some(&self.core.program(&self.program)?.handle),
            None,
        )?;
        self.core.wrap(handle)
    }
    fn step(&self, before: &Configuration) -> Result<ExecutionOutcome> {
        self.advance(before, 1)
    }
    fn advance(&self, before: &Configuration, max_steps: u64) -> Result<ExecutionOutcome> {
        let (handle, reply) = json_call(
            "advance",
            json!({"max_steps":max_steps}),
            Some(&self.core.program(&self.program)?.handle),
            Some(&self.core.configuration(before)?.handle),
        )?;
        self.core.outcome(handle, reply)
    }
    fn check_transition(&self, before: &Configuration, after: &Configuration) -> Result<bool> {
        let before = self.core.configuration(before)?;
        let after = self.core.configuration(after)?;
        let (_, snapshot) = json_call("snapshot", json!({}), Some(&after.handle), None)?;
        let (_, reply) = json_call(
            "check_transition",
            snapshot,
            Some(&self.core.program(&self.program)?.handle),
            Some(&before.handle),
        )?;
        reply["valid"]
            .as_bool()
            .ok_or_else(|| "missing transition result".into())
    }
}

// Traverse snapshots locally after FFI decoding.
struct SnapshotStructure(catena_core::Node);
impl SnapshotStructure {
    fn from_json(value: Value, depth: usize) -> Result<catena_core::Structure> {
        if depth > 1024 {
            return Err("structure nesting limit exceeded".into());
        }
        use catena_core::{Node, Structure};
        let node = match value {
            Value::Object(fields) => Node::Object(
                fields
                    .into_iter()
                    .map(|(key, value)| Ok((key, Self::from_json(value, depth + 1)?)))
                    .collect::<Result<_>>()?,
            ),
            Value::Array(children) => {
                if children.len() > 2_000_000 {
                    return Err("structural sequence limit exceeded".into());
                }
                Node::Sequence(
                    children
                        .into_iter()
                        .map(|value| Self::from_json(value, depth + 1))
                        .collect::<Result<_>>()?,
                )
            }
            scalar => Node::Scalar(serde_json::from_value(scalar)?),
        };
        Ok(Structure::new(Self(node)))
    }
}
impl catena_core::StructuralView for SnapshotStructure {
    fn node(&self) -> Result<catena_core::Node> {
        Ok(self.0.clone())
    }
}

// Convert shared values to and from Lean's decimal-string encoding.
fn map_value(mut value: Value, to_lean: bool) -> Result<Value> {
    match value["kind"].as_str().ok_or("missing value kind")? {
        "u8" | "u16" | "u32" | "u64" | "f32" | "bf16" => {
            let arg = value.get_mut("args").ok_or("missing value payload")?;
            *arg = if to_lean {
                json!(arg.as_u64().ok_or("expected unsigned integer")?.to_string())
            } else {
                json!(
                    arg.as_str()
                        .ok_or("expected decimal string")?
                        .parse::<u64>()?
                )
            };
        }
        "bool" | "mem" | "shared" | "grid" => (),
        _ => return Err("unknown machine value".into()),
    }
    Ok(value)
}
fn inputs_to_lean(inputs: &[catena_core::Value]) -> Result<Value> {
    Ok(Value::Array(
        inputs
            .iter()
            .map(|v| map_value(serde_json::to_value(v)?, true))
            .collect::<Result<_>>()?,
    ))
}
fn heap_to_lean(heap: &catena_core::Heap) -> Result<Value> {
    Ok(Value::Array(heap.iter().map(|(a,v)| json!([
        {"space":a.space,"memory":a.memory,"index":a.index.to_string(),"block":a.block.to_string()},
        v.to_string()
    ])).collect()))
}

/// Bound transport before forwarding the original export to Lean's parser.
fn export_text(bytes: &[u8]) -> Result<&str> {
    if bytes.len() as u64 > catena_core::MAX_EXPORT {
        return Err("export size limit exceeded".into());
    }
    for line in bytes.split_inclusive(|&b| b == b'\n') {
        if line.len() > 4 * 1024 * 1024 {
            return Err("export line size limit exceeded".into());
        }
    }
    catena_core::validate_json_depth(bytes)?;
    Ok(std::str::from_utf8(bytes)?)
}

#[cfg(all(test, feature = "test-support"))]
mod output_tests {
    use super::*;
    use catena_core::{Address, Heap, Mem, MemorySpace, OutputData, OutputValue, Value as V};

    #[test]
    fn lean_enforces_output_shapes_ownership_and_the_callers_limit() {
        let core = LeanCore::bundled().unwrap();
        let program = core.load_test_program(&serde_json::to_vec(&json!({
            "schema_version":1,"semantics_version":"catena-canonical-v1",
            "status":"decoded_program","declaration":"buffers",
            "ast":{
                "parameters":[{"name":"a","value_type":{"kind":"mem"}},{"name":"b","value_type":{"kind":"mem"}}],
                "outputs":[{"kind":"mem"},{"kind":"mem"}],
                "body":{"kind":"ret","args":[{"kind":"var","args":"a"},{"kind":"var","args":"b"}]}
            }
        })).unwrap()).unwrap();
        let machine = core.machine(ProgramUse::AllowUnverified(&program)).unwrap();
        let inputs = [
            V::Mem(Mem {
                memory: "a".into(),
                byte_length: 2.into(),
            }),
            V::Mem(Mem {
                memory: "b".into(),
                byte_length: 1.into(),
            }),
        ];
        let heap: Heap = [("a", 0, 7), ("a", 1, 255), ("b", 0, 9)]
            .into_iter()
            .map(|(memory, index, byte)| {
                (
                    Address {
                        space: MemorySpace::Global,
                        memory: memory.into(),
                        index,
                        block: 0.into(),
                    },
                    byte,
                )
            })
            .collect();
        let initial = machine.initialize(&inputs, &heap).unwrap();
        let end = machine.step(&initial).unwrap().configuration;
        let extract = |state: &Configuration, limit| {
            json_call(
                "returned_output",
                json!({"max_bytes":limit}),
                Some(&state.backend::<LeanConfiguration>().unwrap().handle),
                None,
            )
        };
        assert_eq!(extract(&initial, 0).unwrap().1, Value::Null);
        assert!(
            extract(&end, 2)
                .err()
                .unwrap()
                .to_string()
                .contains("output size limit")
        );
        assert_eq!(
            extract(&end, 3).unwrap().1,
            json!([
                {"kind":"buffer","value":[7,255]}, {"kind":"buffer","value":[9]}
            ])
        );
        program
            .validate_output_shape(&OutputData(vec![
                OutputValue::Buffer(vec![7, 255]),
                OutputValue::Buffer(vec![9]),
            ]))
            .unwrap();
        for invalid in [
            inputs[0].clone(),
            V::Shared("tile".into()),
            V::Grid(catena_core::Grid {
                block_count: 1.into(),
                threads_per_block: 1.into(),
            }),
        ] {
            let error = program
                .validate_output_shape(&OutputData(vec![
                    OutputValue::Scalar(invalid),
                    OutputValue::Buffer(vec![]),
                ]))
                .unwrap_err();
            assert!(error.to_string().contains("expected an ABI scalar"));
        }
        let mut snapshot: Value = serde_json::from_slice(&end.export().unwrap()).unwrap();
        snapshot["machine"]["configuration"]["control"]["args"][1] =
            snapshot["machine"]["configuration"]["control"]["args"][0].clone();
        let aliased = machine
            .restore(&serde_json::to_vec(&snapshot).unwrap())
            .unwrap();
        assert!(
            extract(&aliased, 10)
                .err()
                .unwrap()
                .to_string()
                .contains("aliased owned outputs")
        );
        let mut snapshot: Value = serde_json::from_slice(&end.export().unwrap()).unwrap();
        snapshot["machine"]["configuration"]["control"]["args"][1]["args"]["memory"] =
            json!("missing");
        let missing = machine
            .restore(&serde_json::to_vec(&snapshot).unwrap())
            .unwrap();
        assert!(
            extract(&missing, 3)
                .err()
                .unwrap()
                .to_string()
                .contains("missing output byte")
        );
    }
}
