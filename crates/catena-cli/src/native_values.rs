//! JSON values shared by native execution and dispute artifacts.
use catena_core::{Address, Heap, Mem, MemorySpace, OutputData, OutputValue, Result, Value};
use serde::Deserialize;
use std::collections::BTreeMap;

#[derive(Deserialize)]
#[serde(tag = "kind", rename_all = "lowercase", deny_unknown_fields)]
pub enum Input {
    Bool { value: bool },
    U8 { value: u8 },
    Bf16 { bits: u16 },
    U16 { value: u16 },
    U32 { value: u32 },
    U64 { value: u64 },
    F32 { bits: u32 },
    Mem { bytes: Vec<u8> },
}
impl Input {
    fn portable(self) -> OutputValue {
        OutputValue::Scalar(match self {
            Self::Bool { value } => Value::Bool(value),
            Self::U8 { value } => Value::U8(value),
            Self::Bf16 { bits } => Value::Bf16(bits),
            Self::U16 { value } => Value::U16(value),
            Self::U32 { value } => Value::U32(value),
            Self::U64 { value } => Value::U64(value),
            Self::F32 { bits } => Value::F32(bits),
            Self::Mem { bytes } => return OutputValue::Buffer(bytes),
        })
    }
}

pub fn reference(inputs: Vec<Input>) -> catena_dispute::Inputs {
    let mut heap = Heap::new();
    let values = inputs
        .into_iter()
        .enumerate()
        .map(|(i, input)| match input.portable() {
            OutputValue::Scalar(value) => value,
            OutputValue::Buffer(bytes) => {
                let memory = format!("input:{i}");
                let byte_length = (bytes.len() as u64).into();
                for (index, byte) in bytes.into_iter().enumerate() {
                    heap.insert(
                        Address {
                            space: MemorySpace::Global,
                            memory: memory.clone(),
                            index: index as u64,
                            block: 0.into(),
                        },
                        byte,
                    );
                }
                Value::Mem(Mem {
                    memory,
                    byte_length,
                })
            }
        })
        .collect();
    catena_dispute::Inputs { values, heap }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Report {
    status: String,
    entry: String,
    dialect: catena_core::codegen::Dialect,
    execution: Execution,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Execution {
    values: Vec<Returned>,
    buffers: Vec<Buffer>,
}
#[derive(Deserialize)]
#[serde(untagged)]
enum Returned {
    Memory(Memory),
    Scalar(Input),
}
#[derive(Deserialize)]
#[serde(tag = "kind", rename_all = "lowercase", deny_unknown_fields)]
enum Memory {
    Mem { identity: u64, byte_length: u64 },
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Buffer {
    identity: u64,
    bytes: Vec<u8>,
}

pub fn output(bytes: &[u8], entry: &str) -> Result<OutputData> {
    let report: Report = serde_json::from_slice(bytes)?;
    if report.status != "native_executed" || report.entry != entry {
        return Err("native result status or entry does not match the case".into());
    }
    let _ = report.dialect;
    let mut buffers = BTreeMap::new();
    for buffer in report.execution.buffers {
        if let Some(previous) = buffers.insert(buffer.identity, buffer.bytes.clone())
            && previous != buffer.bytes
        {
            return Err("conflicting downloaded buffer identities".into());
        }
    }
    let mut used = std::collections::BTreeSet::new();
    let mut values = Vec::new();
    for value in report.execution.values {
        values.push(match value {
            Returned::Memory(Memory::Mem {
                identity,
                byte_length,
            }) => {
                let bytes = buffers.get(&identity).ok_or("missing downloaded buffer")?;
                if bytes.len() as u64 != byte_length {
                    return Err("downloaded buffer length mismatch".into());
                }
                used.insert(identity);
                OutputValue::Buffer(bytes.clone())
            }
            Returned::Scalar(Input::Mem { .. }) => {
                return Err("native results must reference downloaded buffers".into());
            }
            Returned::Scalar(value) => value.portable(),
        });
    }
    if used.len() != buffers.len() {
        return Err("unreferenced downloaded buffer".into());
    }
    Ok(OutputData(values))
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    #[test]
    fn inputs_preserve_bits_and_use_argument_positions() {
        let inputs = reference(
            serde_json::from_value(json!([
                {"kind":"f32","bits":2147483648u32}, {"kind":"mem","bytes":[7,8]}
            ]))
            .unwrap(),
        );
        assert_eq!(inputs.values[0], Value::F32(2147483648));
        assert_eq!(
            inputs.values[1],
            Value::Mem(Mem {
                memory: "input:1".into(),
                byte_length: 2.into()
            })
        );
        assert_eq!(inputs.heap.len(), 2);
    }
    #[test]
    fn output_resolves_aliases_and_rejects_bad_downloads() {
        let mut report = json!({"status":"native_executed","entry":"P","dialect":"cuda","execution":{
            "values":[{"kind":"mem","identity":41,"byte_length":2},{"kind":"mem","identity":41,"byte_length":2}],
            "buffers":[{"identity":41,"bytes":[7,8]},{"identity":41,"bytes":[7,8]}]
        }});
        let convert = |v: &serde_json::Value| output(&serde_json::to_vec(v).unwrap(), "P");
        assert_eq!(
            convert(&report).unwrap(),
            OutputData(vec![OutputValue::Buffer(vec![7, 8]); 2])
        );
        report["execution"]["buffers"][1]["bytes"] = json!([9, 8]);
        assert!(convert(&report).is_err());
        report["execution"]["buffers"] = json!([]);
        assert!(convert(&report).is_err());
        report["execution"]["buffers"] = json!([{"identity":41,"bytes":[7]}]);
        assert!(convert(&report).is_err());
        report["execution"]["buffers"] = json!([{"identity":41,"bytes":[7,8]}]);
        report["entry"] = json!("Q");
        assert!(convert(&report).is_err());
    }
}
