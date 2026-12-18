use crate::{Digest, Error, Result};
use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Half {
    First,
    Second,
}

/// Claimed trace interval; authentication belongs to the protocol.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Cursor {
    pub job: Digest,
    pub lo: u64,
    pub hi: u64,
    pub before: Digest,
    pub after: Digest,
}
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Expansion {
    pub tick: u64,
    pub state: Digest,
}
impl Cursor {
    pub fn midpoint(&self) -> Result<u64> {
        let width = self.hi.checked_sub(self.lo).ok_or(Error::InvalidMove)?;
        if width <= 1 {
            return Err(Error::InvalidMove);
        }
        Ok(self.lo + width / 2)
    }
    pub fn is_leaf(&self) -> bool {
        self.hi.checked_sub(self.lo) == Some(1)
    }
    pub fn children(&self, midpoint: &Expansion) -> Result<[Self; 2]> {
        if midpoint.tick != self.midpoint()? {
            return Err(Error::InvalidMove);
        }
        Ok([
            Self {
                hi: midpoint.tick,
                after: midpoint.state,
                ..self.clone()
            },
            Self {
                lo: midpoint.tick,
                before: midpoint.state,
                ..self.clone()
            },
        ])
    }
}
