mod cli;
mod commands;
mod files;
mod handlers;
mod lean;
mod module_artifact;
mod native_values;

use clap::Parser;

fn main() -> std::process::ExitCode {
    match commands::run(cli::Cli::parse().command) {
        Ok(()) => std::process::ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("error: {error}");
            std::process::ExitCode::FAILURE
        }
    }
}
