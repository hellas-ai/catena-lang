use crate::{cli::VerifyArgs, files};
use catena_core::{CoreBackend, Result, VerifyRequest};
use catena_lean_core::LeanCore;

pub fn run(args: VerifyArgs) -> Result<()> {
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
