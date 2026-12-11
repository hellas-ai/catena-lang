mod corpus;
mod reference;

use std::{
    collections::BTreeMap,
    fs,
    path::{Path, PathBuf},
    process::Command,
};

use anyhow::{Context, Result, ensure};
use catena_lang::{
    codegen::CodegenKind,
    compile::compile,
    report::CompileReport,
    runtime::{Artifact, GpuDialect, Runtime, RuntimeModule, Value, ValueKind},
    stdlib,
};
use clap::{Parser, Subcommand, ValueEnum};
use metacat::theory::RawTheorySet;
use serde::Serialize;

use corpus::{Corpus, Layout, PAD, SENTINEL};
use reference::{Difference, Provenance};

const HEX: &str = include_str!("../../../tests/fixtures/conformance/model_ops.hex");
const REPEATS: usize = 3;

#[derive(Clone, Copy, ValueEnum)]
enum Backend {
    Hip,
    Cuda,
}

impl Backend {
    fn dialect(self) -> GpuDialect {
        match self {
            Self::Hip => GpuDialect::Hip,
            Self::Cuda => GpuDialect::Cuda,
        }
    }

    fn name(self) -> &'static str {
        match self {
            Self::Hip => "hip",
            Self::Cuda => "cuda",
        }
    }

    fn provenance(self, source: &str) -> Provenance {
        let (compiler, flags, device_report) = match self {
            Self::Hip => {
                let info = probe("rocminfo", &[]);
                let relevant = [
                    "Name:",
                    "Marketing Name:",
                    "Device Type:",
                    "Runtime Version:",
                    "Feature:",
                ];
                let info: Vec<_> = info
                    .lines()
                    .filter(|line| {
                        relevant
                            .iter()
                            .any(|key| line.trim_start().starts_with(key))
                    })
                    .collect();
                let device = if info.is_empty() {
                    "rocminfo device report unavailable".into()
                } else {
                    info.join("\n")
                };
                (
                    "hipcc",
                    vec![
                        "-shared",
                        "-O2",
                        "-fPIC",
                        "--std=c++17",
                        "-ffp-contract=off",
                        "-fno-fast-math",
                    ],
                    device,
                )
            }
            Self::Cuda => (
                "nvcc",
                vec![
                    "-shared",
                    "-O2",
                    "-Xcompiler",
                    "-fPIC",
                    "--std=c++17",
                    "-arch=sm_80",
                    "--fmad=false",
                ],
                probe(
                    "nvidia-smi",
                    &[
                        "--query-gpu=name,compute_cap,driver_version",
                        "--format=csv,noheader",
                    ],
                ),
            ),
        };
        let catena_revision = Command::new("git")
            .args(["-C", env!("CARGO_MANIFEST_DIR"), "rev-parse", "HEAD"])
            .output()
            .ok()
            .filter(|o| o.status.success())
            .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_owned());
        Provenance {
            backend: self.name().into(),
            compiler: compiler.into(),
            compiler_version: probe(compiler, &["--version"]),
            build_flags: flags.into_iter().map(str::to_owned).collect(),
            device_report,
            catena_revision,
            module_sha256: reference::digest(source.as_bytes()),
        }
    }
}

fn probe(program: &str, args: &[&str]) -> String {
    Command::new(program)
        .args(args)
        .output()
        .ok()
        .filter(|o| o.status.success())
        .map_or_else(
            || format!("{program} unavailable"),
            |o| String::from_utf8_lossy(&o.stdout).trim().to_owned(),
        )
}

#[derive(Parser)]
#[command(about = "Record HIP model primitive bits and verify them on HIP or CUDA")]
struct Cli {
    #[command(subcommand)]
    command: Mode,
}

#[derive(Subcommand)]
enum Mode {
    /// Record a reference from repeatable HIP hardware results.
    Record {
        #[arg(long, value_enum)]
        backend: Backend,
        #[arg(long)]
        reference: PathBuf,
    },
    /// Compare real device results against a saved HIP reference.
    Verify {
        #[arg(long, value_enum)]
        backend: Backend,
        #[arg(long)]
        reference: PathBuf,
        #[arg(long)]
        case: Option<String>,
        #[arg(long)]
        report: Option<PathBuf>,
    },
    /// Lower the whole fixture without opening a device.
    Compile {
        #[arg(long, value_enum)]
        backend: Backend,
        #[arg(long)]
        emit_source: Option<PathBuf>,
    },
}

fn sources() -> impl Iterator<Item = &'static str> {
    stdlib::core_sources().chain([HEX])
}

fn source_hash() -> String {
    let inputs: Vec<_> = sources()
        .flat_map(|source| {
            (source.len() as u64)
                .to_le_bytes()
                .into_iter()
                .chain(source.bytes())
        })
        .collect();
    reference::digest(&inputs)
}

fn module(backend: Backend, corpus: &Corpus) -> Result<RuntimeModule> {
    let raw = RawTheorySet::from_texts(sources()).context("reading the conformance Hex fixture")?;
    let module = compile(
        &mut CompileReport::new(raw),
        CodegenKind::Default,
        backend.dialect(),
    )
    .with_context(|| format!("lowering the fixture for {}", backend.name()))?;
    let expected: BTreeMap<_, _> = corpus
        .cases
        .iter()
        .map(|case| {
            (
                case.entry.as_str(),
                (
                    [ValueKind::MemRef, ValueKind::MemOwn, ValueKind::U64].as_slice(),
                    [ValueKind::MemOwn].as_slice(),
                ),
            )
        })
        .collect();
    let actual: BTreeMap<_, _> = module
        .functions
        .iter()
        .map(|f| {
            (
                f.source_name.as_str(),
                (f.inputs.as_slice(), f.outputs.as_slice()),
            )
        })
        .collect();
    ensure!(
        actual == expected,
        "conformance Hex export ABI changed: {actual:?}"
    );
    Ok(module)
}

fn load(backend: Backend, corpus: &Corpus) -> Result<(Runtime, Artifact, Provenance)> {
    let mut runtime = Runtime::new(backend.dialect())
        .with_context(|| format!("opening {} runtime", backend.name()))?;
    let module = module(backend, corpus)?;
    let provenance = backend.provenance(&module.source);
    let artifact = runtime
        .load(module)
        .context("compiling and loading native GPU code")?;
    Ok((runtime, artifact, provenance))
}

fn run_case(
    runtime: &Runtime,
    artifact: &Artifact,
    case: &Layout,
    input: &[u64],
) -> Result<Vec<u64>> {
    let device_input = runtime.mem_u64(input).context("uploading operand bits")?;
    let output = runtime
        .mem_u64(&vec![SENTINEL; case.output_words()])
        .context("allocating output")?;
    let [Value::MemOwn(output)] = artifact.exec(
        &case.entry,
        [
            device_input.as_ref().into(),
            output.into(),
            (case.launch_count as u64).into(),
        ],
    )?
    else {
        anyhow::bail!("{} did not return its output buffer", case.entry);
    };
    let output = output.try_to_u64_vec().context("downloading output bits")?;
    ensure!(
        output.len() == case.output_words(),
        "unexpected output length {}",
        output.len()
    );
    Ok(output)
}

fn inputs<'a>(input: &'a [u64], case: &Layout) -> &'a [u64] {
    &input[case.input_offset..case.input_offset + case.input_words()]
}

fn independent_checks(case: &Layout, input: &[u64], output: &[u64]) -> Result<()> {
    let active = output.len() - PAD;
    if let Some(i) = output[..active].iter().position(|&w| w == SENTINEL) {
        anyhow::bail!("{} did not write active output word {i}", case.name);
    }
    ensure!(
        output[active..].iter().all(|&w| w == SENTINEL),
        "{} wrote to output padding",
        case.name
    );
    match case.name.as_str() {
        "memory" => ensure!(
            output[..input.len()] == *input,
            "owned buffer copy changed its input bits"
        ),
        "integer" => ensure!(
            output[..14]
                == [
                    1,
                    u64::MAX,
                    0,
                    0,
                    0,
                    1,
                    u32::MAX.into(),
                    0,
                    0,
                    0,
                    0,
                    0,
                    0,
                    1
                ],
            "integer identities in the first row failed"
        ),
        "bf16-widen" => ensure!(
            output[..5] == [0, 0x10000, 0x20000, 0x30000, 0x10000],
            "BF16 widening/packing check failed"
        ),
        "select" => ensure!(
            output[..8] == [0, 1, 0x80000000, 0, 0, 1, 0x40000000, 0x40000000],
            "first-index selection or signed zero changed"
        ),
        _ if case.entry == "conformance.reduce" => {
            let width = case.launch_count;
            let stages = width.ilog2() as usize;
            for lane in 0..width {
                for stage in 0..=8usize {
                    // In the all-ones block, only its lower half is written at each stage.
                    let adds = (1..=stage.min(stages))
                        .take_while(|&s| lane < (width >> s))
                        .count();
                    let expected = ((1u32 << adds) as f32).to_bits();
                    ensure!(
                        output[lane * 18 + stage] == u64::from(expected)
                            && output[lane * 18 + 9 + stage] == u64::from(1f32.to_bits()),
                        "{} all-ones reduction failed at lane {lane}, stage {stage}",
                        case.name
                    );
                }
            }
        }
        _ => {}
    }
    Ok(())
}

#[derive(Serialize)]
struct CaseReport {
    name: String,
    rows: usize,
    words_per_repeat: usize,
    failed_repeats: usize,
    first_difference: Option<Difference>,
}

#[derive(Serialize)]
struct Report {
    target: Provenance,
    repeats: usize,
    cases: Vec<CaseReport>,
}

fn record(backend: Backend, path: &Path, corpus: &Corpus) -> Result<()> {
    ensure!(
        matches!(backend, Backend::Hip),
        "only HIP can record a reference"
    );
    ensure!(
        !path.try_exists()?,
        "reference already exists at {}",
        path.display()
    );
    let (runtime, artifact, provenance) = load(backend, corpus)?;
    let mut output = Vec::with_capacity(corpus.output_words);
    for case in &corpus.cases {
        let input = inputs(&corpus.input, case);
        let first = run_case(&runtime, &artifact, case, input)
            .with_context(|| format!("running {}", case.name))?;
        independent_checks(case, input, &first)?;
        for attempt in 2..=REPEATS {
            let actual = run_case(&runtime, &artifact, case, input)
                .with_context(|| format!("running {} repeat {attempt}", case.name))?;
            if let Some(diff) = reference::first_difference(case, &actual, &first, input) {
                anyhow::bail!(
                    "unstable HIP reference for {} on repeat {attempt}: {}",
                    case.name,
                    serde_json::to_string(&diff)?
                );
            }
        }
        println!(
            "{}: {} words across {REPEATS} identical runs",
            case.name,
            first.len()
        );
        output.extend(first);
    }
    reference::write(path, corpus, &output, source_hash(), provenance)?;
    println!("Recorded {}", path.display());
    Ok(())
}

fn verify(
    backend: Backend,
    path: &Path,
    selected: Option<&str>,
    report: Option<&Path>,
    corpus: &Corpus,
) -> Result<()> {
    let reference = reference::read(path, corpus, &source_hash())?;
    let cases: Vec<_> = corpus
        .cases
        .iter()
        .filter(|case| selected.is_none_or(|name| case.name == name))
        .collect();
    ensure!(
        !cases.is_empty(),
        "unknown case {}; available: {}",
        selected.unwrap_or_default(),
        corpus
            .cases
            .iter()
            .map(|case| case.name.as_str())
            .collect::<Vec<_>>()
            .join(", ")
    );
    let (runtime, artifact, target) = load(backend, corpus)?;
    let mut summary = Report {
        target,
        repeats: REPEATS,
        cases: Vec::new(),
    };
    for case in cases {
        let input = inputs(&reference.input, case);
        let expected =
            &reference.output[case.output_offset..case.output_offset + case.output_words()];
        let mut result = CaseReport {
            name: case.name.clone(),
            rows: case.rows,
            words_per_repeat: expected.len(),
            failed_repeats: 0,
            first_difference: None,
        };
        for attempt in 1..=REPEATS {
            let actual = run_case(&runtime, &artifact, case, input)
                .with_context(|| format!("running {} repeat {attempt}", case.name))?;
            if let Some(difference) = reference::first_difference(case, &actual, expected, input) {
                result.failed_repeats += 1;
                if result.first_difference.is_none() {
                    result.first_difference = Some(difference);
                }
            }
        }
        if let Some(diff) = &result.first_difference {
            println!(
                "{}: {} of {REPEATS} runs differ: {}",
                case.name,
                result.failed_repeats,
                serde_json::to_string(diff)?
            );
        } else {
            println!(
                "{}: {} words match across {REPEATS} runs",
                case.name,
                expected.len()
            );
        }
        summary.cases.push(result);
    }
    if let Some(path) = report {
        let file =
            fs::File::create_new(path).with_context(|| format!("creating {}", path.display()))?;
        serde_json::to_writer_pretty(file, &summary)?;
    }
    let failing = summary
        .cases
        .iter()
        .filter(|case| case.failed_repeats != 0)
        .count();
    ensure!(
        failing == 0,
        "{failing} {} cases differ from the HIP reference",
        backend.name()
    );
    println!(
        "Verified {} cases on {}",
        summary.cases.len(),
        backend.name()
    );
    Ok(())
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    ensure!(
        cfg!(target_endian = "little"),
        "the conformance fixture uses little-endian packed operands"
    );
    // SAFETY: this standalone process sets the environment before opening a runtime
    // or starting any worker threads. Native compilation must use this toolchain.
    unsafe { std::env::set_var("CATENA_NATIVE_CACHE", "0") };
    let corpus = corpus::generate();
    match cli.command {
        Mode::Record { backend, reference } => record(backend, &reference, &corpus),
        Mode::Verify {
            backend,
            reference,
            case,
            report,
        } => verify(
            backend,
            &reference,
            case.as_deref(),
            report.as_deref(),
            &corpus,
        ),
        Mode::Compile {
            backend,
            emit_source,
        } => {
            let module = module(backend, &corpus)?;
            if let Some(path) = emit_source {
                let mut file = fs::File::create_new(&path)
                    .with_context(|| format!("creating {}", path.display()))?;
                std::io::Write::write_all(&mut file, module.source.as_bytes())?;
            }
            println!(
                "Lowered {} Hex entries for {}",
                module.functions.len(),
                backend.name()
            );
            Ok(())
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fixture_lowers_for_both_backends() -> Result<()> {
        let corpus = corpus::generate();
        for backend in [Backend::Hip, Backend::Cuda] {
            let module = module(backend, &corpus)?;
            assert!(module.source.contains("__global__"));
            assert!(module.source.contains("__syncthreads"));
            assert!(!module.source.contains("catena_bf16_dot"));
            assert!(!module.source.contains("mma.sync"));
        }
        Ok(())
    }
}
