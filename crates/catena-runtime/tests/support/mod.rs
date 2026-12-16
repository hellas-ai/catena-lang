use catena_core::codegen::{Dialect, GeneratedModule};
use serde_json::json;

pub fn module(dialect: Dialect) -> GeneratedModule {
    let source = format!(
        "{}\n{}\n{}\n{}\n{}",
        CPU_HEADER,
        include_str!("../../../catena-lean-core/lean/CatenaLean/Codegen/types.hpp"),
        include_str!("../../../catena-lean-core/lean/CatenaLean/Codegen/memory.hpp"),
        include_str!("../../../catena-lean-core/lean/CatenaLean/Codegen/allocation.hpp"),
        r#"
extern "C" void entry(uint8_t a, uint16_t b, uint32_t c, uint64_t d,
    float f, catena_memory buffer, catena_memory empty, uint8_t byte, uint16_t bf,
    uint8_t* oa, uint16_t* ob, uint32_t* oc, uint64_t* od,
    float* of, catena_memory* om, catena_memory* oe, uint8_t* obyte, uint16_t* obf) noexcept {
    if(buffer.bytes) buffer.data[0] = uint8_t(b);
    catena_gpu_check(@GPU@DeviceSynchronize());
    *oa=a; *ob=b; *oc=c; *od=d; *of=f; *om=buffer; *oe=empty; *obyte=byte; *obf=bf;
    // Deliberately malformed outputs exercise the Rust adoption boundary.
    if(d==15) *oe=buffer;
    if(d==17) *oa=2;
}
extern "C" void consume(catena_memory buffer) noexcept {
    catena_gpu_check(@GPU@DeviceSynchronize());
    catena_mem_free(buffer);
}
extern "C" void allocate_with_input(catena_memory input,uint64_t fail,catena_memory* output,uint64_t* status) noexcept {
    auto memory=catena_mem_alloc(4);
    catena_gpu_check(@GPU@DeviceSynchronize());
    if(fail) { catena_mem_free(memory); *output=input; *status=1; }
    else { catena_mem_free(input); *output=memory; *status=0; }
}
extern "C" void lifecycle(uint64_t bytes, uint64_t mode, catena_memory* output) noexcept {
    auto first=catena_mem_alloc(bytes);
    if(mode==3) { catena_mem_free(first); first=catena_mem_alloc(bytes); }
    *output=first;
}
extern "C" void fresh(uint64_t identity, catena_memory* output) noexcept {
    void* data=nullptr;
    catena_gpu_check(@GPU@Malloc(&data,4));
    catena_gpu_check(@GPU@Memset(data,42,4));
    catena_gpu_check(@GPU@DeviceSynchronize());
    *output={static_cast<uint8_t*>(data),4,identity};
}
extern "C" void freshinvalid(uint64_t identity, catena_memory* output,uint8_t* flag) noexcept {
    fresh(identity,output);
    *flag=2;
}
extern "C" void replace(catena_memory input, catena_memory* output) noexcept {
    auto identity=input.identity;
    catena_mem_free(input);
    fresh(identity,output);
}
"#
    )
    .replace("@GPU@", dialect.as_str());
    let kinds = [
        "bool", "u16", "u32", "u64", "f32", "mem", "mem", "u8", "bf16",
    ];
    let mut module: GeneratedModule = serde_json::from_value(json!({"schema_version":7,"dialect":dialect,"source":source,
        "compiler_flags":["-std=c++17"], "memory_identities":{},
        "functions":[
        {"source_name":"allocate_with_input","symbol":"allocate_with_input","inputs":[{"name":"input","value_type":{"kind":"mem"}},{"name":"fail","value_type":{"kind":"u64"}}],"outputs":[{"kind":"mem"},{"kind":"u64"}]},
        {"source_name":"lifecycle","symbol":"lifecycle","inputs":[{"name":"bytes","value_type":{"kind":"u64"}},{"name":"mode","value_type":{"kind":"u64"}}],"outputs":[{"kind":"mem"}]},
        {"source_name":"example","symbol":"entry",
            "outputs": kinds.iter().map(|k|json!({"kind":k})).collect::<Vec<_>>(),
            "inputs": kinds.iter().enumerate().map(|(i,k)|json!({"name":format!("p{i}"),"value_type":{"kind":k}})).collect::<Vec<_>>()}, {"source_name":"consume","symbol":"consume","inputs":[{"name":"buffer","value_type":{"kind":"mem"}}],"outputs":[]},
        {"source_name":"fresh","symbol":"fresh","inputs":[{"name":"identity","value_type":{"kind":"u64"}}],"outputs":[{"kind":"mem"}]},
        {"source_name":"freshinvalid","symbol":"freshinvalid","inputs":[{"name":"identity","value_type":{"kind":"u64"}}],"outputs":[{"kind":"mem"},{"kind":"bool"}]},
        {"source_name":"replace","symbol":"replace","inputs":[{"name":"input","value_type":{"kind":"mem"}}],"outputs":[{"kind":"mem"}]}]})).unwrap();
    module.functions.rotate_left(2);
    module
}
#[allow(dead_code)] // Shared with the CLI integration tests.
pub fn inputs() -> Vec<serde_json::Value> {
    vec![
        json!({"kind":"bool","value":true}),
        json!({"kind":"u16","value":65535}),
        json!({"kind":"u32","value":4294967295u32}),
        json!({"kind":"u64","value":u64::MAX}),
        json!({"kind":"f32","bits":0x80000000u32}),
        json!({"kind":"mem","bytes":[0,2,3]}),
        json!({"kind":"mem","bytes":[]}),
        json!({"kind":"u8","value":255}),
        json!({"kind":"bf16","bits":32705}),
    ]
}

pub const CPU_HEADER: &str = "#include <stdint.h>\n#include <stddef.h>\n#include <string.h>\n#include <stdlib.h>\n#include <stdio.h>\n#include <math.h>\n#define __host__\n#define __device__\nconstexpr int @GPU@Success=0;\nconstexpr int @GPU@MemcpyHostToDevice=1,@GPU@MemcpyDeviceToHost=2;\nextern \"C\" int @GPU@Memcpy(void*,const void*,size_t,int);\nextern \"C\" const char* @GPU@GetErrorString(int);\nextern \"C\" int @GPU@Free(void*);\nextern \"C\" int @GPU@Malloc(void**,size_t);\nextern \"C\" int @GPU@Memset(void*,int,size_t);\nextern \"C\" int @GPU@DeviceSynchronize();\ninline void catena_gpu_check(int status) { if(status) { fprintf(stderr,\"Catena @GPU@ error: %s\\n\",@GPU@GetErrorString(status)); abort(); } }\n";

pub fn gpu_library(directory: &std::path::Path, dialect: Dialect) -> std::path::PathBuf {
    let source = directory.join(format!("{}-stub.cpp", dialect.as_str()));
    let library = directory.join(format!("{}-stub.so", dialect.as_str()));
    std::fs::write(
        &source,
        include_str!("stub.cpp").replace("GPU", dialect.as_str()),
    )
    .unwrap();
    let result = std::process::Command::new("g++")
        .args(["-shared", "-fPIC"])
        .arg(&source)
        .arg("-o")
        .arg(&library)
        .output()
        .unwrap();
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
    library
}
