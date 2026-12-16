use catena_core::codegen::{Dialect, GeneratedModule};
use catena_core::{CoreBackend, ProgramUse, Result};
use catena_lean_core::LeanCore;
use serde::Serialize;
use serde_json::json;
pub fn codegen(program: &impl Serialize, name: &str, dialect: Dialect) -> Result<GeneratedModule> {
    let core = LeanCore::bundled()?;
    let p = core.load_test_program(&serde_json::to_vec(&json!({
        "schema_version":1, "status":"decoded_program", "semantics_version":"catena-canonical-v1",
        "declaration":name, "ast":program
    }))?)?;
    core.codegen(ProgramUse::AllowUnverified(&p), dialect.as_str())
}
