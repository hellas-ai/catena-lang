//! Implements the shared core interface with private Lean-owned handles.
use crate::ffi::{self, Handle, json_call};
use catena_core::{
    Configuration, ConfigurationData, CoreBackend, CoreDescription, Machine, Program, ProgramData,
    ProgramUse, Result, StepOutcome, VerifiedProgram, VerifyRequest, parse_json,
};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};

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
}
struct LeanConfiguration {
    handle: Handle,
    binding: Value,
}
impl ConfigurationData for LeanConfiguration {
    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
    fn export(&self) -> Result<Vec<u8>> {
        Ok(serde_json::to_vec(&self.snapshot()?)?)
    }
    fn structure(&self) -> Result<catena_core::Structure> {
        SnapshotStructure::from_json(self.snapshot()?, 0)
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
            binding: self.binding()?,
        }))
    }
    fn binding(&self) -> Result<Value> {
        let d = self.describe()?;
        Ok(json!({"core_build":d.build_sha256,"execution_profile":d.execution_profile}))
    }
    fn program<'a>(&self, p: &'a Program) -> Result<&'a LeanProgram> {
        let p = p.backend::<LeanProgram>()?;
        if p.binding != self.binding()? {
            return Err("program core build or execution profile mismatch".into());
        }
        Ok(p)
    }
    fn configuration<'a>(&self, c: &'a Configuration) -> Result<&'a LeanConfiguration> {
        let c = c.backend::<LeanConfiguration>()?;
        if c.binding != self.binding()? {
            return Err("configuration core build or execution profile mismatch".into());
        }
        Ok(c)
    }
    fn wrap(&self, handle: Handle) -> Result<Configuration> {
        Ok(Configuration::new(LeanConfiguration {
            handle,
            binding: self.binding()?,
        }))
    }
    fn outcome(&self, handle: Handle, reply: Value) -> Result<StepOutcome> {
        Ok(StepOutcome {
            configuration: self.wrap(handle)?,
            status: serde_json::from_value(reply["status"].clone())?,
            steps: reply["steps"].as_u64().ok_or("missing step count")?,
            result: if reply["result"].is_null() {
                None
            } else {
                Some(inputs_from_lean(reply["result"].clone())?)
            },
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
        let (_, mut d) = json_call("abi", json!({}), None, None)?;
        let m: Value = serde_json::from_slice(crate::MANIFEST)?;
        d["implementation"] = json!("lean");
        d["build_sha256"] = m["build_sha256"].clone();
        d["trusted_environment_sha256"] = m["identity"]["trusted_environment_sha256"].clone();
        d["proof_checkers"] = json!(["lean"]);
        d["execution_profile"] = json!({"scheduler":"first-runnable", "floating_point":"host-runtime", "target": std::env::consts::ARCH, "os": std::env::consts::OS});
        Ok(serde_json::from_value(d)?)
    }
    fn verify(&self, r: VerifyRequest<'_>) -> Result<VerifiedProgram> {
        let (handle, mut receipt) = json_call(
            "verify",
            json!({"content":export_text(r.content_bytes)?, "program_name":r.program_name,
                "certificate_name":r.certificate_name}),
            None,
            None,
        )?;
        let description = self.describe()?;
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
        Ok(serde_json::from_value(module)?)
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
    fn step(&self, before: &Configuration) -> Result<StepOutcome> {
        let (handle, reply) = json_call(
            "step",
            json!({}),
            Some(&self.core.program(&self.program)?.handle),
            Some(&self.core.configuration(before)?.handle),
        )?;
        self.core.outcome(handle, reply)
    }
    fn advance(&self, before: &Configuration, max_steps: u64) -> Result<StepOutcome> {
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

// The exported snapshot is parsed once by the FFI transport and traversed locally.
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
fn inputs_from_lean(values: Value) -> Result<Vec<catena_core::Value>> {
    values
        .as_array()
        .ok_or("expected result values")?
        .iter()
        .map(|v| Ok(serde_json::from_value(map_value(v.clone(), false)?)?))
        .collect()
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
