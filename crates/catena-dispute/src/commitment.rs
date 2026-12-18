use crate::{Error, Result};
use catena_core::{Node, Structure};
use serde::{Deserialize, Serialize};
use sha2::{Digest as _, Sha256};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Digest(pub [u8; 32]);

// v1 signs/hashes compact serde JSON with sorted object keys, typed domain and
// length prefix. No arbitrary JSON is accepted as a signing payload.
pub(crate) fn bytes(domain: &str, value: &impl Serialize) -> Result<Vec<u8>> {
    fn sort(value: &mut serde_json::Value) {
        match value {
            serde_json::Value::Object(fields) => {
                fields.sort_keys();
                for value in fields.values_mut() {
                    sort(value);
                }
            }
            serde_json::Value::Array(values) => {
                for value in values {
                    sort(value);
                }
            }
            _ => {}
        }
    }
    let mut value = serde_json::to_value(value)?;
    sort(&mut value);
    let payload = serde_json::to_vec(&value)?;
    let mut out = b"catena-dispute-v1\0".to_vec();
    out.extend_from_slice(&(domain.len() as u64).to_le_bytes());
    out.extend_from_slice(domain.as_bytes());
    out.extend_from_slice(&(payload.len() as u64).to_le_bytes());
    out.extend_from_slice(&payload);
    Ok(out)
}
pub(crate) fn hash(domain: &str, value: &impl Serialize) -> Result<Digest> {
    Ok(Digest(Sha256::digest(bytes(domain, value)?).into()))
}
pub(crate) fn tree(tree: &Structure, budget: &mut u64, depth: usize) -> Result<serde_json::Value> {
    if depth > 256 || *budget == 0 {
        return Err(Error::ExecutionLimit);
    }
    *budget -= 1;
    Ok(match tree.node()? {
        Node::Scalar(v) => {
            let v = serde_json::to_value(v)?;
            let size = serde_json::to_vec(&v)?.len() as u64;
            *budget = budget.checked_sub(size).ok_or(Error::ExecutionLimit)?;
            v
        }
        Node::Sequence(nodes) => {
            let mut out = Vec::new();
            for n in nodes {
                out.push(self::tree(&n, budget, depth + 1)?);
            }
            serde_json::Value::Array(out)
        }
        Node::Object(fields) => {
            let mut out = serde_json::Map::new();
            for (key, node) in fields {
                *budget = budget
                    .checked_sub(key.len() as u64)
                    .ok_or(Error::ExecutionLimit)?;
                if out
                    .insert(key, self::tree(&node, budget, depth + 1)?)
                    .is_some()
                {
                    return Err(Error::InvalidOpening);
                }
            }
            serde_json::Value::Object(out)
        }
    })
}
