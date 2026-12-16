//! Application operations; language semantics remain in the core.
use crate::{
    cli::{CodegenArgs, ExportArgs, VerifyArgs},
    files,
    lean::Lean,
};
use catena_core::{CoreBackend, ProgramUse, Result, VerifyRequest};
use catena_lean_core::LeanCore;

pub fn export(args: ExportArgs) -> Result<()> {
    let lean = Lean::open(&args.project, args.toolchain.as_deref())?;
    let mut roots = vec![args.program];
    roots.extend(args.certificate);
    roots.extend(
        LeanCore::bundled()?
            .describe()?
            .always_exported_declarations,
    );
    let bytes = lean.export(&args.module, &roots)?;
    files::write(args.output.output.as_deref(), &bytes)
}

pub fn verify(args: VerifyArgs) -> Result<()> {
    let bytes = files::read_export(&args.input.input)?;
    let core = LeanCore::bundled()?;
    let verified = core.verify(VerifyRequest {
        content_bytes: &bytes,
        program_name: &args.input.program,
        certificate_name: &args.certificate,
    })?;
    let mut output = serde_json::to_vec_pretty(verified.receipt())?;
    output.push(b'\n');
    files::write(args.output.output.as_deref(), &output)
}

pub fn codegen(args: CodegenArgs) -> Result<()> {
    let bytes = files::read_export(&args.input.input)?;
    let core = LeanCore::bundled()?;
    let module = if let Some(certificate) = &args.certificate {
        let verified = core.verify(VerifyRequest {
            content_bytes: &bytes,
            program_name: &args.input.program,
            certificate_name: certificate,
        })?;
        core.codegen(ProgramUse::Verified(&verified), args.target.as_str())?
    } else if args.allow_unverified {
        let program = core.load_program(&bytes, &args.input.program)?;
        core.codegen(ProgramUse::AllowUnverified(&program), args.target.as_str())?
    } else {
        return Err("codegen requires a certificate or --allow-unverified".into());
    };
    let output = if args.json {
        let mut bytes = serde_json::to_vec_pretty(&module)?;
        bytes.push(b'\n');
        bytes
    } else {
        module.source.into_bytes()
    };
    files::write(args.output.output.as_deref(), &output)
}
