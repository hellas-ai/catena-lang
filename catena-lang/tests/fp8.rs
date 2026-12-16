//! E4M3 storage/conversion codegen. CUDA toolkit and GPU checks are explicit.
use catena_lang::{
    codegen::CodegenKind,
    compile::compile,
    report::CompileReport,
    runtime::{GpuDialect, RuntimeModule},
    stdlib,
};
use metacat::theory::RawTheorySet;

fn build(source: &str, dialect: GpuDialect) -> anyhow::Result<RuntimeModule> {
    let mut sources = stdlib::core_sources().collect::<Vec<_>>();
    sources.push(include_str!("runtime/fixtures/bf16_numeric.hex"));
    sources.push(source);
    Ok(compile(
        &mut CompileReport::new(RawTheorySet::from_texts(sources)?),
        CodegenKind::Default,
        dialect,
    )?)
}

const CONVERSIONS: &str = r#"
(def program roundtrip : (f32 val) -> (f32 val) =
 (f32.to-fp8.e4m3 fp8.e4m3.to-f32))
(def program bf16_roundtrip : (f32 val) -> (f32 val) =
 (f32.to-bf16 bf16.to-fp8.e4m3 fp8.e4m3.to-bf16 bf16.to-f32))
"#;
const MEMORY: &str = include_str!("runtime/fixtures/fp8.hex");

#[test]
fn conversions_emit_native_cuda_types_and_keep_the_public_abi() -> anyhow::Result<()> {
    let module = build(CONVERSIONS, GpuDialect::Cuda)?;
    for expected in [
        "#include <cuda_fp8.h>",
        "typedef __nv_fp8_e4m3 catena_fp8_e4m3_t;",
        "catena_fp8_e4m3_from_f32(",
        "catena_fp8_e4m3_to_f32(",
        "catena_fp8_e4m3_from_bf16(",
        "catena_fp8_e4m3_to_bf16(",
        "#include <cuda_bf16.h>",
    ] {
        assert!(module.source.contains(expected), "missing {expected}");
    }
    for function in &module.functions {
        assert_eq!(function.inputs, [catena_lang::runtime::ValueKind::F32]);
        assert_eq!(function.outputs, [catena_lang::runtime::ValueKind::F32]);
    }
    assert!(!module.source.contains("mma.sync"));
    let f32_only = build(
        "(def program roundtrip : (f32 val) -> (f32 val) = (f32.to-fp8.e4m3 fp8.e4m3.to-f32))",
        GpuDialect::Cuda,
    )?;
    assert!(!f32_only.source.contains("catena_bf16"));
    Ok(())
}

#[test]
fn ordinary_modules_omit_fp8_and_hip_supports_fp8_storage() -> anyhow::Result<()> {
    for dialect in [GpuDialect::Cuda, GpuDialect::Hip] {
        let plain = build("(def program main : (f32 val) -> (f32 val) = [a])", dialect)?;
        assert!(!plain.source.contains("cuda_fp8.h"));
        assert!(!plain.source.contains("catena_fp8"));
    }
    for source in [CONVERSIONS, MEMORY] {
        let module = build(source, GpuDialect::Hip)?;
        assert!(
            module
                .source
                .contains("struct catena_fp8_e4m3_t { uint8_t bits; }")
        );
        assert!(module.source.contains("catena_fp8_portable::from_f32_bits"));
        assert!(!module.source.contains("cuda_fp8.h"));
    }
    Ok(())
}

#[test]
fn memory_and_bf16_arithmetic_kernel_compile_to_typed_accesses() -> anyhow::Result<()> {
    let module = build(MEMORY, GpuDialect::Cuda)?;
    for expected in [
        "catena_global<catena_fp8_e4m3_t>",
        "catena_mem_count<catena_fp8_e4m3_t>",
        "catena_global_from_mem<catena_fp8_e4m3_t>",
        " + catena_bf16_to_f32(",
        "__global__ void",
    ] {
        assert!(module.source.contains(expected), "missing {expected}");
    }
    assert!(!module.source.contains("mma.sync"));
    Ok(())
}

#[test]
fn size_evidence_and_borrowed_views_work_without_numeric_traits() -> anyhow::Result<()> {
    let module = build(
        r#"
(def program size : [] -> (u32 val) = (unit.intro fp8.e4m3.size :.forget))
(def program allocate : (u64 val) -> ((cap.own mem) val) =
 ([bytes.] ([.] stdlib.gpu.memory.memoryelement.fp8.e4m3 [element.])
  ([.bytes element] stdlib.gpu.memory.allocate)))
(def program own_roundtrip : ((cap.own mem) val) -> ((cap.own mem) val) =
 ([memory.] ([.memory] stdlib.gpu.memory.mem_cast_own_fp8.e4m3 *.elim [n rest.])
  ([.rest] *.elim [view proofs.]) ([.proofs] *.elim [allocation readable.])
  ([.readable] unsafe.discard unit.elim)
  ([.view allocation] stdlib.gpu.memory.global_fp8.e4m3_to_mem)))
(def program count : ((cap.ref mem) val) -> (u64 val) =
 ([memory.] ([.memory] stdlib.gpu.memory.mem_cast_ref_fp8.e4m3 *.elim [n rest.])
  ([.rest] *.elim [view proof.]) ([.proof] unsafe.discard unit.elim) [.n] :.forget))
"#,
        GpuDialect::Cuda,
    )?;
    assert!(module.source.contains("sizeof(catena_fp8_e4m3_t)"));
    assert!(module.source.contains("catena_allocate("));
    assert!(
        module
            .source
            .contains("catena_mem_count<catena_fp8_e4m3_t>")
    );
    let library = stdlib::core_sources().collect::<Vec<_>>().join("\n");
    assert!(!library.contains("(arr stdlib.numeric.numeric.fp8"));
    assert!(!library.contains("(arr fp8.e4m3.add"));
    Ok(())
}

fn nvcc(file: &std::path::Path, output: &std::path::Path, object: bool) -> anyhow::Result<()> {
    let mut command = std::process::Command::new("nvcc");
    command.args(["-std=c++17", "-arch=sm_80", "--fmad=false", "-O2"]);
    if object {
        command.arg("-c");
    }
    let result = command.arg(file).arg("-o").arg(output).output()?;
    anyhow::ensure!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
    Ok(())
}

#[test]
#[ignore = "requires the CUDA toolkit and nvcc, without a GPU"]
fn cuda_toolkit_compiles_emitted_memory_kernels_for_sm80() -> anyhow::Result<()> {
    let module = build(MEMORY, GpuDialect::Cuda)?;
    let dir = tempfile::tempdir()?;
    let file = dir.path().join("memory.cu");
    std::fs::write(&file, module.source)?;
    nvcc(&file, &dir.path().join("memory.o"), true)
}

#[test]
#[ignore = "requires the CUDA toolkit and nvcc; executes host code without a GPU"]
fn cuda_host_conversions_match_independent_e4m3_reference() -> anyhow::Result<()> {
    let module = build(CONVERSIONS, GpuDialect::Cuda)?;
    let symbol = |name| {
        &module
            .functions
            .iter()
            .find(|f| f.source_name == name)
            .unwrap()
            .symbol
    };
    let mut source = module.source.clone();
    source.push_str(include_str!("runtime/fixtures/fp8_reference.cpp"));
    source.push_str(&format!(
        r#"
int main() {{
    for (int byte=0; byte<256; ++byte) {{
        catena_fp8_e4m3_t value; value.__x=uint8_t(byte);
        same(catena_fp8_e4m3_to_f32(value), decode(byte));
        same(catena_bf16_to_f32(catena_fp8_e4m3_to_bf16(value)), decode(byte));
        catena_fp8_e4m3_t copy=value;
        assert(copy.__x==byte);
    }}
    auto check=[](float input) {{
        float result;
        {}(input,&result);
        same(result,decode(encode(input)));
        auto encoded=catena_fp8_e4m3_from_f32(input);
        if (std::isnan(input)) assert((encoded.__x&127)==127);
        else assert(encoded.__x==encode(input));
    }};
    for (float value : {{0.0f,-0.0f,INFINITY,-INFINITY,NAN,FLT_MAX,-FLT_MAX}}) check(value);
    for (int byte=0; byte<127; ++byte) {{
        check(decode(byte)); check(-decode(byte));
        if (byte<126) {{
            float midpoint=(decode(byte)+decode(byte+1))*0.5f;
            for(float value : {{std::nextafter(midpoint,0.0f),midpoint,std::nextafter(midpoint,INFINITY)}}) {{
                check(value); check(-value);
            }}
        }}
    }}
    // Every BF16 encoding exercises both BF16 conversion helpers, including
    // values outside E4M3's range and BF16 NaNs/infinities/subnormals.
    for (uint32_t word=0; word<65536; ++word) {{
        float input=from_bits(word<<16),result;
        {}(input,&result);
        same(result,decode(encode(input)));
    }}
}}
"#,
        symbol("roundtrip"), symbol("bf16_roundtrip"),
    ));
    let dir = tempfile::tempdir()?;
    let file = dir.path().join("conversions.cu");
    let executable = dir.path().join("conversions");
    std::fs::write(&file, source)?;
    nvcc(&file, &executable, false)?;
    anyhow::ensure!(
        std::process::Command::new(executable).status()?.success(),
        "E4M3 host conversion checks failed"
    );
    Ok(())
}

#[test]
#[ignore = "requires nvcc and a working NVIDIA GPU/driver"]
fn cuda_byte_buffers_and_emitted_kernels_execute() -> anyhow::Result<()> {
    use catena_lang::runtime::{MemOwn, Runtime, Value};
    let mut runtime = Runtime::new(GpuDialect::Cuda)?;
    for len in [0, 1, 7, 256, 257] {
        let bytes = (0..len).map(|i| i as u8).collect::<Vec<_>>();
        let buffer = runtime.mem_u8(&bytes)?;
        assert_eq!(buffer.byte_len(), len as u64);
        assert_eq!(buffer.try_to_u8_vec()?, bytes);
        assert_eq!(buffer.to_u8_vec(), bytes);
        let buffer = MemOwn::from_u8_slice(&bytes, GpuDialect::Cuda)?;
        assert_eq!(buffer.try_to_u8_vec()?, bytes);
    }
    let artifact = runtime.load(build(MEMORY, GpuDialect::Cuda)?)?;
    for entry in ["copy", "main"] {
        let bytes = if entry == "copy" {
            (0..=255).collect::<Vec<u8>>()
        } else {
            // Exactly representable doubling in BF16 and E4M3.
            (0..256).map(|i| [0x00, 0x80, 0x38, 0xb8][i % 4]).collect()
        };
        let input = runtime.mem_u8(&bytes)?;
        let output = runtime.mem_u8(&vec![0x55; 256])?;
        let [input, output] = artifact.exec(entry, [input.into(), output.into()])?;
        let (Value::MemOwn(input), Value::MemOwn(output)) = (input, output) else {
            anyhow::bail!("kernel did not return its memory owners");
        };
        assert_eq!(input.try_to_u8_vec()?, bytes);
        let expected = if entry == "copy" {
            bytes
        } else {
            bytes
                .into_iter()
                .map(|b| if b & 0x7f == 0 { b } else { b + 8 })
                .collect()
        };
        assert_eq!(output.try_to_u8_vec()?, expected);
    }
    Ok(())
}
