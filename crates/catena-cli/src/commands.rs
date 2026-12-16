//! Dispatch parsed commands to their handlers.
use crate::{
    cli::{Command, LeanCommand},
    handlers,
};

pub fn run(command: Command) -> catena_core::Result<()> {
    match command {
        Command::Lean {
            command: LeanCommand::Export(args),
        } => handlers::export(args),
        Command::Verify(args) => handlers::verify(args),
        Command::Codegen(args) => handlers::codegen(args),
    }
}
