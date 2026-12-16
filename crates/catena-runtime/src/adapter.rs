use crate::{Result, Value};
use catena_core::codegen::{GeneratedFunction, GeneratedModule};
use std::{collections::BTreeMap, fmt::Write};

pub(crate) fn generate(
    module: &GeneratedModule,
    function: &GeneratedFunction,
    inputs: &[Value],
    device: u32,
) -> Result<String> {
    if inputs.len() != function.inputs.len() {
        return Err("runtime input arity mismatch".into());
    }
    let mut buffers = BTreeMap::new();
    for (i, (value, parameter)) in inputs.iter().zip(&function.inputs).enumerate() {
        if value.kind() != parameter.value_type.kind {
            return Err(format!(
                "argument {i} ({}) expects {}, got {}",
                parameter.name,
                parameter.value_type.kind,
                value.kind()
            )
            .into());
        }
        match value {
            Value::Buffer { identity, .. } => {
                if buffers.insert(*identity, i).is_some() {
                    return Err("buffer identities must be distinct".into());
                }
            }
            Value::Grid { blocks, threads }
                if *blocks == 0 || *threads == 0 || blocks.checked_mul(*threads).is_none() =>
            {
                return Err("invalid native grid dimensions".into());
            }
            _ => {}
        }
    }
    let mut out = include_str!("adapter.cpp").replace("@GPU@", module.dialect.as_str());
    writeln!(
        out,
        "int main(int argc, char** argv) {{\nif(argc!=2) return 2;\ncrt_check({}SetDevice({device}));",
        module.dialect.as_str()
    )?;
    // Allocate all buffers first so memory aliases can precede their owners.
    for (identity, i) in &buffers {
        let Value::Buffer { bytes, .. } = &inputs[*i] else {
            unreachable!()
        };
        writeln!(
            out,
            "static uint8_t host{i}[] = {{{}}};\ncatena_memory arg{i}{{nullptr, UINT64_C({}), UINT64_C({identity})}};",
            numbers(bytes),
            bytes.len()
        )?;
        writeln!(
            out,
            "if(arg{i}.bytes) {{ crt_check({0}Malloc(reinterpret_cast<void**>(&arg{i}.data), arg{i}.bytes)); crt_check({0}Memcpy(arg{i}.data, host{i}, arg{i}.bytes, {0}MemcpyHostToDevice)); }}",
            module.dialect.as_str()
        )?;
    }
    for (i, value) in inputs.iter().enumerate() {
        match value {
            Value::U8 { value } => writeln!(out, "uint8_t arg{i} = {value};")?,
            Value::U64 { value } => writeln!(out, "uint64_t arg{i} = UINT64_C({value});")?,
            Value::F32 { bits } => writeln!(
                out,
                "uint32_t bits{i} = {bits}U; float arg{i}; memcpy(&arg{i}, &bits{i}, sizeof(arg{i}));"
            )?,
            Value::Bf16 { bits } => writeln!(out, "uint16_t arg{i} = {bits};")?,
            Value::Nat { limbs } => writeln!(
                out,
                "static uint32_t limbs{i}[] = {{{}}}; catena_nat_view arg{i}{{limbs{i}, UINT64_C({})}};",
                numbers(limbs),
                limbs.len()
            )?,
            Value::Grid { blocks, threads } => writeln!(
                out,
                "catena_grid arg{i}{{UINT64_C({blocks}), UINT64_C({threads})}};"
            )?,
            Value::Mem { identity } => {
                let owner = buffers
                    .get(identity)
                    .ok_or("memory input must alias an input buffer identity")?;
                writeln!(out, "catena_memory arg{i} = arg{owner};")?;
            }
            Value::Buffer { .. } => {}
        }
    }
    let args = (0..inputs.len())
        .map(|i| format!("arg{i}, "))
        .collect::<String>();
    writeln!(
        out,
        "catena_result result{{}};\n{}({args}&result);\ncrt_check({}DeviceSynchronize());\nFILE* output = fopen(argv[1], \"wb\"); if(!output) return 3;\ncrt_result(output, result);",
        function.symbol,
        module.dialect.as_str()
    )?;
    writeln!(out, "fputs(\",\\\"buffers\\\":[\", output);")?;
    for (n, i) in buffers.values().enumerate() {
        if n > 0 {
            writeln!(out, "fputc(',', output);")?;
        }
        writeln!(
            out,
            "if(arg{i}.bytes) crt_check({0}Memcpy(host{i}, arg{i}.data, arg{i}.bytes, {0}MemcpyDeviceToHost));\nfputs(\"{{\\\"identity\\\":\", output); crt_u64(output, arg{i}.identity); fputs(\",\\\"bytes\\\":[\", output);\nfor(uint64_t j=0; j<arg{i}.bytes; ++j) {{ if(j) fputc(',', output); crt_u64(output, host{i}[j]); }}\nfputs(\"]}}\", output);\nif(arg{i}.data) crt_check({0}Free(arg{i}.data));",
            module.dialect.as_str()
        )?;
    }
    out.push_str("fputs(\"]}\", output); catena_result_free(&result); return fclose(output)==0 ? 0 : 4;\n}\n");
    Ok(out)
}

fn numbers<T: std::fmt::Display>(values: &[T]) -> String {
    if values.is_empty() {
        "0".into()
    } else {
        values
            .iter()
            .map(|n| format!("{n}U"))
            .collect::<Vec<_>>()
            .join(",")
    }
}
