use clap::{Args, Parser, Subcommand, ValueEnum};
use std::path::PathBuf;

#[derive(Debug, Parser)]
#[command(
    name = "catena",
    version,
    about = "Export, verify, execute, and dispute Catena programs"
)]
pub struct Cli {
    #[command(subcommand)]
    pub command: Command,
}

#[derive(Debug, Subcommand)]
pub enum Command {
    /// Sign claims and exchange dispute moves through files
    Dispute {
        #[command(subcommand)]
        command: crate::handlers::dispute::Command,
    },
    /// Operations requiring an installed Lean toolchain
    Lean {
        #[command(subcommand)]
        command: LeanCommand,
    },
    /// Verify a program and certificate using the bundled core
    Verify(VerifyArgs),
    /// Generate CUDA/HIP source or module JSON using the bundled core
    Codegen(CodegenArgs),
    /// Compile and execute a generated CUDA/HIP module
    Runtime {
        #[command(subcommand)]
        command: RuntimeCommand,
    },
}

#[derive(Debug, Subcommand)]
pub enum LeanCommand {
    /// Build a Lean module and export its program and optional certificate
    Export(ExportArgs),
}

#[derive(Debug, Args)]
pub struct ExportArgs {
    pub module: String,
    #[arg(long)]
    pub program: String,
    #[arg(long)]
    pub certificate: Option<String>,
    #[arg(long, default_value = ".")]
    pub project: PathBuf,
    /// Toolchain directory; defaults to the selected project's Lean toolchain
    #[arg(long)]
    pub toolchain: Option<PathBuf>,
    #[command(flatten)]
    pub output: OutputArgs,
}

#[derive(Debug, Args)]
pub struct InputArgs {
    /// Lean NDJSON export
    pub input: PathBuf,
    #[arg(long)]
    pub program: String,
}

#[derive(Debug, Args)]
pub struct OutputArgs {
    /// Write to a new file instead of stdout
    #[arg(short, long)]
    pub output: Option<PathBuf>,
}

#[derive(Debug, Args)]
pub struct VerifyArgs {
    #[command(flatten)]
    pub input: InputArgs,
    #[arg(long)]
    pub certificate: String,
    #[command(flatten)]
    pub output: OutputArgs,
}

#[derive(Debug, Clone, Copy, ValueEnum)]
pub enum Target {
    Cuda,
    Hip,
}
impl Target {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Cuda => "cuda",
            Self::Hip => "hip",
        }
    }
}

#[derive(Debug, Args)]
pub struct CodegenArgs {
    #[command(flatten)]
    pub input: InputArgs,
    /// Verify this certificate before generating code
    #[arg(
        long,
        required_unless_present = "allow_unverified",
        conflicts_with = "allow_unverified"
    )]
    pub certificate: Option<String>,
    /// Generate code without certificate admission
    #[arg(long)]
    pub allow_unverified: bool,
    #[arg(long, value_enum)]
    pub target: Target,
    /// Emit the complete generated module, including source and ABI metadata
    #[arg(long)]
    pub json: bool,
    /// Write meta.json and a separate source file to a new directory
    #[arg(long, conflicts_with_all = ["output", "json"])]
    pub output_dir: Option<PathBuf>,
    #[command(flatten)]
    pub output: OutputArgs,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn codegen_requires_exactly_one_verification_choice() {
        let base = [
            "catena",
            "codegen",
            "p.ndjson",
            "--program",
            "P.program",
            "--target",
            "cuda",
        ];
        assert!(Cli::try_parse_from(base).is_err());
        assert!(Cli::try_parse_from(base.into_iter().chain(["--allow-unverified"])).is_ok());
        assert!(
            Cli::try_parse_from(base.into_iter().chain(["--certificate", "P.certificate"])).is_ok()
        );
        assert!(
            Cli::try_parse_from(base.into_iter().chain([
                "--certificate",
                "P.certificate",
                "--allow-unverified"
            ]))
            .is_err()
        );
    }

    #[test]
    fn folder_output_conflicts_with_file_output_and_json() {
        let base = [
            "catena",
            "codegen",
            "p.ndjson",
            "--program",
            "P.program",
            "--target",
            "cuda",
            "--allow-unverified",
            "--output-dir",
            "generated",
        ];
        assert!(Cli::try_parse_from(base).is_ok());
        assert!(Cli::try_parse_from(base.into_iter().chain(["--json"])).is_err());
        assert!(Cli::try_parse_from(base.into_iter().chain(["-o", "source.cu"])).is_err());
    }

    #[test]
    fn lean_export_accepts_project_defaults_and_optional_certificate() {
        let cli = Cli::try_parse_from([
            "catena",
            "lean",
            "export",
            "Example",
            "--program",
            "Example.program",
        ])
        .unwrap();
        let Command::Lean {
            command: LeanCommand::Export(args),
        } = cli.command
        else {
            panic!()
        };
        assert_eq!(args.project, PathBuf::from("."));
        assert!(args.toolchain.is_none());
        assert!(args.certificate.is_none());
        assert!(Cli::try_parse_from(["catena", "export"]).is_err());
    }
}

#[derive(Debug, Subcommand)]
pub enum RuntimeCommand {
    /// Compile a trusted module and run it on a GPU
    Run(RuntimeRunArgs),
    /// Keep a module and device buffers alive across JSON-line requests
    Session(RuntimeSessionArgs),
}

#[derive(Debug, Args)]
pub struct RuntimeRunArgs {
    /// Module directory produced by codegen --output-dir, or module JSON
    pub input: PathBuf,
    /// Source entry name; optional for a module with one entry
    #[arg(long)]
    pub entry: Option<String>,
    /// JSON array of native inputs in parameter order; defaults to []
    #[arg(long)]
    pub inputs: Option<PathBuf>,
    /// Override nvcc or hipcc
    #[arg(long)]
    pub compiler: Option<PathBuf>,
    /// Additional compiler argument (repeatable; use --compiler-arg=VALUE)
    #[arg(long)]
    pub compiler_arg: Vec<std::ffi::OsString>,
    #[arg(long, default_value_t = 0)]
    pub device: u32,
    /// Override the CUDA/HIP runtime library
    #[arg(long)]
    pub gpu_library: Option<PathBuf>,
    /// Persistent native compilation cache directory
    #[arg(long, conflicts_with = "no_cache")]
    pub cache_dir: Option<PathBuf>,
    /// Disable persistent native compilation caching
    #[arg(long)]
    pub no_cache: bool,
    #[command(flatten)]
    pub output: OutputArgs,
}

#[derive(Debug, Args)]
pub struct RuntimeSessionArgs {
    pub input: PathBuf,
    #[arg(long, default_value_t = 0)]
    pub device: u32,
    #[arg(long)]
    pub compiler: Option<PathBuf>,
    #[arg(long)]
    pub gpu_library: Option<PathBuf>,
    #[arg(long, conflicts_with = "no_cache")]
    pub cache_dir: Option<PathBuf>,
    #[arg(long)]
    pub no_cache: bool,
}
