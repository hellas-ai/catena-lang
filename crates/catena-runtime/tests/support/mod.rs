use catena_core::codegen::{Dialect, GeneratedModule};
use catena_runtime::Value;
use serde_json::json;

pub fn module(dialect: Dialect) -> GeneratedModule {
    let prefix = match dialect {
        Dialect::Cuda => "cuda",
        Dialect::Hip => "hip",
    };
    let source = format!(
        "{}\n{}\n{}",
        include_str!("stub.cpp").replace("GPU", prefix),
        include_str!("../../../catena-lean-core/lean/CatenaLean/Codegen/support.hpp"),
        r#"
extern "C" void entry(uint8_t a, uint16_t b, uint32_t c, uint64_t d,
    float f, catena_memory buffer, catena_memory empty, catena_result* r) {
    buffer.data[0] = uint8_t(b);
    catena_begin_result(r, true, 7);
    r->values[0] = catena_pack_bool(a);
    r->values[1] = catena_pack_u16(b);
    r->values[2] = catena_pack_u32(c);
    r->values[3] = catena_pack_u64(d);
    r->values[4] = catena_pack_f32(f);
    r->values[5] = catena_pack_mem(buffer);
    r->values[6] = catena_pack_mem(empty);
}

"#
    );
    serde_json::from_value(json!({"schema_version":2,"dialect":dialect,"source":source,
        "compiler_flags":["-std=c++17"], "memory_identities":{"arena":7},
        "functions":[{"source_name":"example","symbol":"entry",
            "result_abi":"catena_result* (release with catena_result_free)",
            "inputs":(["bool","u16","u32","u64","f32","mem","mem"].iter().enumerate().map(|(i,k)| json!({"name":format!("p{i}"),"value_type":{"kind":k}})).collect::<Vec<_>>())}]})).unwrap()
}
pub fn inputs() -> Vec<Value> {
    vec![
        Value::Bool { value: true },
        Value::U16 { value: u16::MAX },
        Value::U32 { value: u32::MAX },
        Value::U64 { value: u64::MAX },
        Value::F32 { bits: 0x80000000 },
        Value::Mem {
            identity: 7,
            bytes: vec![0, 2, 3],
        },
        Value::Mem {
            identity: 8,
            bytes: vec![],
        },
    ]
}
