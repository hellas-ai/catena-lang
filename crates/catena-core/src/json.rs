//! Bounded JSON parsing for consumer and backend transport.
use crate::Result;
use serde_json::Value as JsonValue;

/// Check UTF-8 and JSON nesting depth before parsing.
/// This does not validate JSON syntax or inspect program declarations.
pub fn validate_json_depth(bytes: &[u8]) -> Result<()> {
    std::str::from_utf8(bytes)?;
    let (mut depth, mut string, mut escape) = (0usize, false, false);
    for &b in bytes {
        if string {
            if escape {
                escape = false;
            } else if b == b'\\' {
                escape = true;
            } else if b == b'"' {
                string = false;
            }
        } else {
            match b {
                b'"' => string = true,
                b'{' | b'[' => {
                    depth += 1;
                    if depth > 1024 {
                        return Err("JSON nesting exceeds 1024".into());
                    }
                }
                b'}' | b']' => depth = depth.saturating_sub(1),
                _ => {}
            }
        }
    }
    Ok(())
}
pub fn parse_json(bytes: &[u8]) -> Result<JsonValue> {
    use serde::Deserialize;
    validate_json_depth(bytes)?;
    let mut d = serde_json::Deserializer::from_slice(bytes);
    d.disable_recursion_limit();
    let value = JsonValue::deserialize(&mut d)?;
    d.end()?;
    Ok(value)
}
