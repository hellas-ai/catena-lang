use crate::{cli::ExportArgs, files, lean::Lean};
use catena_core::{CoreBackend, Result};
use catena_lean_core::LeanCore;

pub fn run(args: ExportArgs) -> Result<()> {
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
