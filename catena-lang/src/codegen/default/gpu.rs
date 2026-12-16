//! Rendering is deliberately mechanical: arrow semantics live in `ops`.
use super::{ir::*, lower_types::CType};
use crate::runtime::GpuDialect;
use std::{collections::BTreeSet, fmt::Write};

pub(super) fn render(modules: &Modules, dialect: GpuDialect) -> String {
    let wmma_kernels = modules
        .kernels
        .values()
        .filter(|f| f.uses_wmma_mma())
        .map(|f| f.symbol.as_str())
        .collect::<BTreeSet<_>>();
    let mma_kernels = modules
        .kernels
        .values()
        .filter(|f| f.uses_emulatable_nvidia_mma())
        .map(|f| f.symbol.as_str())
        .collect::<BTreeSet<_>>();
    let mut out = super::prelude::render(dialect);
    if modules.bf16 {
        out.push_str(&super::bf16_support::render(
            dialect,
            modules.bf16_dot,
            modules.wmma,
        ));
    }
    if modules.fp8 {
        out.push_str(&super::fp8_support::render(dialect, modules.bf16));
    }
    if modules.nvidia_mma {
        out.push_str(super::nvidia_mma::SUPPORT);
        if modules.nvidia_fp8_mma {
            out.push_str(super::nvidia_mma::FP8_SUPPORT);
        }
        if modules.nvidia_nvfp4 {
            out.push_str(include_str!("nvidia_nvfp4.h"));
        }
    }
    for (kernel, functions) in [(true, &modules.kernels), (false, &modules.functions)] {
        for f in functions.values() {
            let mut parameters = f
                .inputs
                .iter()
                .map(|v| format!("{} {}", v.ty.c_name(), v.name))
                .collect::<Vec<_>>();
            parameters.extend(
                f.outputs
                    .iter()
                    .map(|v| format!("{}* {}", v.ty.c_name(), v.name)),
            );
            if kernel {
                let mut modes = Vec::new();
                if wmma_kernels.contains(f.symbol.as_str()) {
                    modes.push("bool CatenaWmmaEmulate");
                }
                if mma_kernels.contains(f.symbol.as_str()) {
                    modes.push("int CatenaMmaEmulate");
                }
                if !modes.is_empty() {
                    writeln!(out, "template<{}>", modes.join(", ")).unwrap();
                }
            }
            writeln!(
                out,
                "{} void {}({}) {{",
                if kernel {
                    "__global__"
                } else {
                    "extern \"C\" __host__"
                },
                f.symbol,
                parameters.join(", ")
            )
            .unwrap();
            if kernel {
                out.push_str(
                    "    extern __shared__ __align__(16) unsigned char catena_shared[];\n",
                );
            }
            render_body(&mut out, &f.body, 1, dialect, &wmma_kernels, &mma_kernels);
            out.push_str("}\n");
        }
    }
    out
}

fn render_body(
    out: &mut String,
    body: &[Instruction],
    depth: usize,
    dialect: GpuDialect,
    wmma_kernels: &BTreeSet<&str>,
    mma_kernels: &BTreeSet<&str>,
) {
    let indent = "    ".repeat(depth);
    for instruction in body {
        match instruction {
            Instruction::Let(v, e) => {
                writeln!(out, "{indent}{} {} = {e};", v.ty.c_name(), v.name).unwrap()
            }
            Instruction::NvidiaMma {
                result,
                a,
                b,
                accumulator,
            } => {
                writeln!(
                    out,
                    "{indent}{} {} = {}({},{},{});",
                    result.ty.c_name(),
                    result.name,
                    match a.ty {
                        CType::MmaFp8A => "catena_mma_fp8_f32<CatenaMmaEmulate>",
                        CType::MmaNvfp4A => "catena_mma_nvfp4_f32",
                        _ => "catena_mma_bf16_f32<CatenaMmaEmulate>",
                    },
                    a.name,
                    b.name,
                    accumulator.name
                )
                .unwrap();
            }
            Instruction::WmmaMma {
                result,
                a,
                b,
                accumulator,
            } => {
                writeln!(
                    out,
                    "{indent}{} {} = catena_wmma_mma<CatenaWmmaEmulate>({},{},{});",
                    result.ty.c_name(),
                    result.name,
                    a.name,
                    b.name,
                    accumulator.name
                )
                .unwrap();
            }
            Instruction::Assign(v, e) => writeln!(out, "{indent}{v} = {e};").unwrap(),
            Instruction::Sync => writeln!(out, "{indent}__syncthreads();").unwrap(),
            Instruction::Assert { condition } => {
                writeln!(out, "{indent}catena_assert({condition});").unwrap();
            }
            Instruction::Load {
                result,
                buffer,
                index,
            } => {
                if result.ty == CType::Bf16x2 {
                    writeln!(
                        out,
                        "{indent}catena_bf16x2_t {} = catena_bf16_load_pair(&{}.data[{}]);",
                        result.name, buffer.name, index.name
                    )
                    .unwrap();
                    continue;
                }
                writeln!(
                    out,
                    "{indent}{} {} = {}.data[{}];",
                    result.ty.c_name(),
                    result.name,
                    buffer.name,
                    index.name
                )
                .unwrap();
            }
            Instruction::Store {
                buffer,
                index,
                value,
            } => {
                if value.ty == CType::Bf16x2 {
                    writeln!(
                        out,
                        "{indent}catena_bf16_store_pair(&{}.data[{}], {});",
                        buffer.name, index.name, value.name
                    )
                    .unwrap();
                    continue;
                }
                writeln!(
                    out,
                    "{indent}{}.data[{}] = {};",
                    buffer.name, index.name, value.name
                )
                .unwrap();
            }
            Instruction::Free { buffer } => {
                writeln!(
                    out,
                    "{indent}catena_gpu_check({}({}.data));",
                    dialect.device_free_fn(),
                    buffer.name
                )
                .unwrap();
            }
            Instruction::If { condition, yes, no } => {
                writeln!(out, "{indent}if ({condition}) {{").unwrap();
                render_body(out, yes, depth + 1, dialect, wmma_kernels, mma_kernels);
                writeln!(out, "{indent}}} else {{").unwrap();
                render_body(out, no, depth + 1, dialect, wmma_kernels, mma_kernels);
                writeln!(out, "{indent}}}").unwrap();
            }
            Instruction::For {
                index,
                index_type,
                end,
                body,
            } => {
                writeln!(
                    out,
                    "{indent}for ({} {index}=0; {index}<{end}; ++{index}) {{",
                    index_type.c_name()
                )
                .unwrap();
                render_body(out, body, depth + 1, dialect, wmma_kernels, mma_kernels);
                writeln!(out, "{indent}}}").unwrap();
            }
            Instruction::Launch {
                kernel,
                grid,
                shared_bytes,
                arguments,
            } => {
                let arguments = arguments.join(", ");
                let mut modes = Vec::new();
                if wmma_kernels.contains(kernel.as_str()) {
                    writeln!(out, "{indent}if (catena_wmma_emulation_enabled()) {{").unwrap();
                    modes.push("true");
                    render_mma_launch(
                        out,
                        depth + 1,
                        kernel,
                        grid,
                        shared_bytes,
                        &arguments,
                        &modes,
                        mma_kernels,
                    );
                    writeln!(out, "{indent}}} else {{").unwrap();
                    modes[0] = "false";
                    render_mma_launch(
                        out,
                        depth + 1,
                        kernel,
                        grid,
                        shared_bytes,
                        &arguments,
                        &modes,
                        mma_kernels,
                    );
                    writeln!(out, "{indent}}}").unwrap();
                } else {
                    render_mma_launch(
                        out,
                        depth,
                        kernel,
                        grid,
                        shared_bytes,
                        &arguments,
                        &modes,
                        mma_kernels,
                    );
                }
                let last_error = match dialect {
                    GpuDialect::Hip => "hipGetLastError",
                    GpuDialect::Cuda => "cudaGetLastError",
                };
                writeln!(out, "{indent}catena_gpu_check({last_error}());").unwrap();
                writeln!(
                    out,
                    "{indent}catena_gpu_check({}());",
                    dialect.synchronize_fn()
                )
                .unwrap();
            }
        }
    }
}

fn render_mma_launch(
    out: &mut String,
    depth: usize,
    kernel: &str,
    grid: &str,
    shared_bytes: &str,
    arguments: &str,
    modes: &[&str],
    mma_kernels: &BTreeSet<&str>,
) {
    let indent = "    ".repeat(depth);
    let launch = |out: &mut String, indent: &str, modes: &[&str]| {
        let specialization = if modes.is_empty() {
            String::new()
        } else {
            format!("<{}>", modes.join(", "))
        };
        writeln!(out, "{indent}{kernel}{specialization}<<<{grid}.blocks,{grid}.threads,{shared_bytes}>>>({arguments});").unwrap();
    };
    if mma_kernels.contains(kernel) {
        writeln!(out, "{indent}switch (catena_mma_emulation_mode()) {{").unwrap();
        for (case, mode) in [("case 1", "1"), ("case 2", "2"), ("default", "0")] {
            writeln!(out, "{indent}    {case}:").unwrap();
            let mut selected = modes.to_vec();
            selected.push(mode);
            launch(out, &format!("{indent}        "), &selected);
            writeln!(out, "{indent}        break;").unwrap();
        }
        writeln!(out, "{indent}}}").unwrap();
    } else {
        launch(out, &indent, modes);
    }
}
