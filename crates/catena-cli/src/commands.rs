//! Dispatch parsed commands to their handlers.
use crate::{
    cli::{Command, LeanCommand, RuntimeCommand},
    handlers,
};

pub fn run(command: Command) -> catena_core::Result<()> {
    match command {
        Command::Dispute { command } => handlers::dispute::run(command),
        Command::Lean {
            command: LeanCommand::Export(args),
        } => handlers::export::run(args),
        Command::Verify(args) => handlers::verify::run(args),
        Command::Codegen(args) => handlers::codegen::run(args),
        Command::Runtime {
            command: RuntimeCommand::Run(args),
        } => handlers::runtime::run(args),
        Command::Runtime {
            command: RuntimeCommand::Session(args),
        } => handlers::session::run(args),
    }
}
