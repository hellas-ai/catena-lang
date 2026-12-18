use crate::{cli::CodegenArgs, files, module_artifact};
use catena_core::{CoreBackend, ProgramUse, Result, VerifyRequest};
use catena_lean_core::LeanCore;

pub fn run(args: CodegenArgs) -> Result<()> {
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
    if let Some(path) = args.output_dir {
        return module_artifact::write(&path, &module);
    }
    let output = if args.json {
        let mut bytes = serde_json::to_vec_pretty(&module)?;
        bytes.push(b'\n');
        bytes
    } else {
        module.source.into_bytes()
    };
    files::write(args.output.output.as_deref(), &output)
}
