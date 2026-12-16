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
extern "C" void entry(catena_memory alias, uint8_t a, uint64_t b, float c, uint16_t d,
    catena_nat_view n, catena_grid g, catena_memory buffer, catena_memory empty, catena_result* r) {
    catena_assert(alias.data == buffer.data && alias.identity == buffer.identity);
    alias.data[0] = a;
    catena_begin_result(r, true, 9);
    r->values[0] = catena_pack_u8(a);
    r->values[1] = catena_pack_u64(b);
    r->values[2] = catena_pack_f32(c);
    r->values[3] = catena_pack_bf16(d);
    r->values[4] = catena_pack_nat(catena_nat(n));
    r->values[5] = catena_pack_grid(g);
    r->values[6] = catena_pack_memory(6, alias);
    r->values[7] = catena_pack_memory(8, buffer);
    r->values[8] = catena_pack_memory(8, empty);
}
"#
    );
    serde_json::from_value(json!({"schema_version":1,"dialect":dialect,"source":source,
        "compiler_flags":["-std=c++17"], "memory_identities":{"arena":7},
        "functions":[{"source_name":"example","symbol":"entry",
            "result_abi":"catena_result* (release with catena_result_free)",
            "inputs":(["mem","u8","u64","f32","bf16","nat","grid","buffer","buffer"].iter().enumerate().map(|(i,k)| json!({"name":format!("p{i}"),"value_type":{"kind":k}})).collect::<Vec<_>>())}]})).unwrap()
}
pub fn inputs() -> Vec<Value> {
    vec![
        Value::Mem { identity: 7 },
        Value::U8 { value: 255 },
        Value::U64 { value: u64::MAX },
        Value::F32 { bits: 0x80000000 },
        Value::Bf16 { bits: 0x7fc1 },
        Value::Nat {
            limbs: vec![0, 0, 17],
        },
        Value::Grid {
            blocks: 2,
            threads: 32,
        },
        Value::Buffer {
            identity: 7,
            bytes: vec![0, 2, 3],
        },
        Value::Buffer {
            identity: 8,
            bytes: vec![],
        },
    ]
}
