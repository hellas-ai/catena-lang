//! Differential tests execute the production fragment gather and generated host dispatch.
use super::super::{gpu, ir::*, lower_types::CType};
use crate::runtime::GpuDialect;
use sha2::{Digest, Sha256};
use std::{fs, path::PathBuf, process::Command};

fn variable(name: &str, ty: CType) -> Variable {
    Variable {
        name: name.into(),
        ty,
    }
}
fn local(name: &str, ty: CType, expression: &str) -> Instruction {
    Instruction::Let(variable(name, ty), expression.into())
}
fn assign(name: &str, expression: &str) -> Instruction {
    Instruction::Assign(name.into(), expression.into())
}

fn generated_module(dialect: GpuDialect) -> String {
    let inputs = || {
        vec![
            variable("a", CType::MemRef),
            variable("b", CType::MemRef),
            variable("c", CType::MemRef),
            variable("d", CType::MemRef),
            variable("count", CType::U64),
            variable("repetitions", CType::U64),
            variable("shape", CType::U64),
        ]
    };
    let a = (0..4).map(|i| format!(
        "catena_bf16_load_pair(static_cast<const uint16_t*>(a.data)+tile*256+(group+{})*16+thread*2+{}).bits",
        i%2*8, i/2*8,
    )).collect::<Vec<_>>();
    let b = (0..2).map(|i| format!(
        "catena_bf16_load_pair(static_cast<const uint16_t*>(b.data)+tile*128+group*16+thread*2+{}).bits", i*8,
    )).collect::<Vec<_>>();
    let c = (0..4).map(|i| format!(
        "catena_u32_bitcast_f32(static_cast<const uint32_t*>(c.data)[tile*128+(group+{})*8+thread*2+{}])", i/2*8, i%2,
    )).collect::<Vec<_>>();
    let initializer = |fields: Vec<String>| format!("{{{{{}}}}}", fields.join(","));
    let work = vec![
        local("group", CType::U32, "(linear & 31u)/4"),
        local("thread", CType::U32, "linear % 4"),
        local("af", CType::MmaBf16A, &initializer(a)),
        local("bf", CType::MmaBf16B, &initializer(b)),
        local("acc", CType::MmaF32Acc, &initializer(c)),
        Instruction::For {
            index: "step".into(),
            index_type: CType::U64,
            end: "repetitions".into(),
            body: vec![
                Instruction::NvidiaMma {
                    result: variable("next", CType::MmaF32Acc),
                    a: variable("af", CType::MmaBf16A),
                    b: variable("bf", CType::MmaBf16B),
                    accumulator: variable("acc", CType::MmaF32Acc),
                },
                assign("acc", "next"),
            ],
        },
        Instruction::For {
            index: "i".into(),
            index_type: CType::U32,
            end: "4".into(),
            body: vec![assign(
                "static_cast<uint32_t*>(d.data)[tile*128+(group+8*(i/2))*8+thread*2+i%2]",
                "catena_f32_bitcast_u32(catena_mma_acc_get(acc,i))",
            )],
        },
    ];
    let kernel = Function {
        symbol: "catena_mma_stress_kernel".into(),
        inputs: inputs(),
        outputs: vec![],
        body: vec![
            local(
                "linear",
                CType::U32,
                "threadIdx.x + blockDim.x*(threadIdx.y + blockDim.y*threadIdx.z)",
            ),
            local("tile", CType::U64, "uint64_t(blockIdx.x)*4 + linear/32"),
            Instruction::If {
                condition: "tile < count".into(),
                yes: work,
                no: vec![],
            },
        ],
    };
    let host = Function {
        symbol: "catena_mma_stress_launch".into(),
        inputs: inputs(),
        outputs: vec![],
        body: vec![
            local(
                "grid",
                CType::Grid,
                "{dim3((count+3)/4), shape == 0 ? dim3(128) : shape == 1 ? dim3(16,8) : dim3(8,4,4)}",
            ),
            Instruction::Launch {
                kernel: kernel.symbol.clone(),
                grid: "grid".into(),
                shared_bytes: "0".into(),
                arguments: inputs().iter().map(|v| v.name.clone()).collect(),
            },
        ],
    };
    let mut modules = Modules {
        bf16: true,
        nvidia_mma: true,
        ..Default::default()
    };
    modules.kernels.insert(kernel.symbol.clone(), kernel);
    modules.functions.insert(host.symbol.clone(), host);
    super::super::render_runtime_module(&modules, dialect).unwrap();
    gpu::render(&modules, dialect)
}

fn harness(dialect: Option<GpuDialect>) -> String {
    let production = match dialect {
        Some(dialect) => generated_module(dialect),
        None => include_str!("arithmetic.h").to_owned(),
    };
    let source = include_str!("stress.cpp").replace("// CATENA_MMA_PRODUCTION_SOURCE", &production);
    let hash = format!("{:x}", Sha256::digest(source.as_bytes()));
    format!(
        "{}#define MMA_SOURCE_SHA256 \"{hash}\"\n{source}",
        if dialect.is_none() {
            "#define MMA_CPU_ONLY\n"
        } else {
            ""
        }
    )
}

fn run_stress(dialect: Option<GpuDialect>) {
    let temporary = tempfile::tempdir().unwrap();
    let directory = std::env::var_os("CATENA_MMA_TEST_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| temporary.path().to_owned());
    fs::create_dir_all(&directory).unwrap();
    let directory = fs::canonicalize(directory).unwrap();
    let backend = match dialect {
        None => "cpu",
        Some(GpuDialect::Cuda) => "cuda",
        Some(GpuDialect::Hip) => "hip",
    };
    let source = directory.join(format!("mma-stress-{backend}.cpp"));
    let binary = directory.join(format!("mma-stress-{backend}"));
    fs::write(&source, harness(dialect)).unwrap();
    let compiler_var = match dialect {
        None => "CXX",
        Some(GpuDialect::Cuda) => "NVCC",
        Some(GpuDialect::Hip) => "HIPCC",
    };
    let default = match dialect {
        None => "c++",
        Some(GpuDialect::Cuda) => "nvcc",
        Some(GpuDialect::Hip) => "hipcc",
    };
    let mut build = Command::new(std::env::var_os(compiler_var).unwrap_or_else(|| default.into()));
    build.args(["-O2", "-std=c++17"]);
    match dialect {
        Some(GpuDialect::Cuda) => {
            let arch = std::env::var("CATENA_MMA_TEST_ARCH").unwrap_or_else(|_| "sm_80".into());
            build
                .args([
                    "-x",
                    "cu",
                    "--fmad=false",
                    "-Xcompiler=-pthread,-fno-fast-math,-ffp-contract=off",
                ])
                .arg(format!("-arch={arch}"))
                .arg(format!("-DMMA_CUDA_TARGET=\"{arch}\""));
        }
        Some(GpuDialect::Hip) => {
            let arch = std::env::var("CATENA_MMA_TEST_ARCH").unwrap_or_else(|_| "gfx1151".into());
            build
                .args([
                    "-x",
                    "hip",
                    "-pthread",
                    "-fno-fast-math",
                    "-ffp-contract=off",
                ])
                .arg(format!("--offload-arch={arch}"));
        }
        None => {
            build.args(["-pthread", "-fno-fast-math", "-ffp-contract=off"]);
        }
    }
    let built = build
        .arg(&source)
        .arg("-o")
        .arg(&binary)
        .output()
        .expect("start MMA harness compiler");
    if !built.status.success() {
        let _ = temporary.keep();
        panic!(
            "MMA compilation failed in {}:\n{}",
            directory.display(),
            String::from_utf8_lossy(&built.stderr)
        );
    }
    if dialect.is_some() && std::env::var_os("CATENA_MMA_TEST_BUILD_ONLY").is_some() {
        eprintln!("Compiled {}; GPU execution NOT checked", binary.display());
        return;
    }
    let models = if let Some(replay) = std::env::var_os("CATENA_MMA_TEST_REPLAY") {
        vec![
            fs::read_to_string(replay)
                .unwrap()
                .split_whitespace()
                .nth(1)
                .unwrap()
                .to_owned(),
        ]
    } else {
        vec!["ampere-ada".to_owned(), "hopper-blackwell".to_owned()]
    };
    for model in models {
        let mut run = Command::new(&binary);
        run.current_dir(&directory)
            .args(["--model", model.as_str()]);
        for (variable, argument) in [
            ("CATENA_MMA_TEST_TRIALS", "--trials"),
            ("CATENA_MMA_TEST_SEED", "--seed"),
            ("CATENA_MMA_TEST_BATCH", "--batch"),
            ("CATENA_MMA_TEST_REPLAY", "--replay"),
        ] {
            if let Some(value) = std::env::var_os(variable) {
                run.arg(argument).arg(value);
            }
        }
        run.arg("--report")
            .arg(directory.join(format!("mma-{backend}-{model}.json")))
            .arg("--failure")
            .arg(directory.join(format!("mma-{backend}-{model}-failure.txt")));
        let output = run.output().expect("run MMA stress harness");
        eprintln!("{}", String::from_utf8_lossy(&output.stdout));
        if !output.status.success() {
            let _ = temporary.keep();
            panic!(
                "MMA validation failed in {}:\n{}",
                directory.display(),
                String::from_utf8_lossy(&output.stderr)
            );
        }
        let report: serde_json::Value = serde_json::from_slice(
            &fs::read(directory.join(format!("mma-{backend}-{model}.json"))).unwrap(),
        )
        .unwrap();
        assert_eq!(report["passed"], true);
        assert_eq!(report["strict_nan"], true);
        let outputs = report["cpu_outputs"].as_u64().unwrap();
        assert!(outputs > 0);
        assert_eq!(report["reference_outputs"].as_u64(), Some(outputs));
        if dialect.is_some() {
            assert_eq!(report["gpu_outputs"].as_u64(), Some(outputs));
        }
        let native = dialect == Some(GpuDialect::Cuda) && {
            let major = report["architecture"]
                .as_str()
                .unwrap()
                .strip_prefix("sm_")
                .unwrap()
                .parse::<u32>()
                .unwrap()
                / 10;
            (major == 8 && model == "ampere-ada") || (major >= 9 && model == "hopper-blackwell")
        };
        assert_eq!(report["hardware_verified"], native);
        assert_eq!(
            report["hardware_outputs"].as_u64(),
            Some(if native { outputs } else { 0 })
        );
    }
}

#[test]
fn cpu_stress() {
    run_stress(None);
}

#[test]
#[ignore = "requires CUDA toolkit and an NVIDIA sm_80+ GPU; see docs/nvidia-mma.md"]
fn cuda_stress() {
    run_stress(Some(GpuDialect::Cuda));
}

#[test]
#[ignore = "requires HIP SDK and an AMD GPU; see docs/nvidia-mma.md"]
fn hip_stress() {
    run_stress(Some(GpuDialect::Hip));
}
