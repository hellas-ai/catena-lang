//! Serializable claims and public state. Decode is not authentication.
use crate::{Cursor, Digest, Error, Expansion, Half, Job, Result, commitment};
use ed25519_dalek::{Signature, VerifyingKey};
use serde::{Deserialize, Serialize};
pub type PublicKey = [u8; 32];

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Agreement {
    pub domain: String,
    pub job: Job,
    pub challenger: PublicKey,
    pub provider: PublicKey,
    pub opens_at: u64,
    pub expires_at: u64,
    pub response_window: u64,
}
impl Agreement {
    pub fn signing_bytes(&self) -> Result<Vec<u8>> {
        commitment::bytes("agreement", self)
    }
    pub fn digest(&self) -> Result<Digest> {
        commitment::hash("agreement", self)
    }
    pub(crate) fn validate(&self) -> Result<()> {
        if self.domain.is_empty()
            || self.domain.len() > 256
            || self.challenger == self.provider
            || self.opens_at >= self.expires_at
            || self.response_window == 0
        {
            return Err(Error::InvalidMove);
        }
        Ok(())
    }
}
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SignedAgreement {
    pub agreement: Agreement,
    pub challenger_signature: Vec<u8>,
    pub provider_signature: Vec<u8>,
}
fn verify(key: PublicKey, bytes: &[u8], signature: &[u8]) -> Result<()> {
    let key = VerifyingKey::from_bytes(&key).map_err(|_| Error::InvalidSignature)?;
    let sig = Signature::from_slice(signature).map_err(|_| Error::InvalidSignature)?;
    key.verify_strict(bytes, &sig)
        .map_err(|_| Error::InvalidSignature)
}
impl SignedAgreement {
    pub fn verify(&self) -> Result<()> {
        self.agreement.validate()?;
        let bytes = self.agreement.signing_bytes()?;
        verify(
            self.agreement.challenger,
            &bytes,
            &self.challenger_signature,
        )?;
        verify(self.agreement.provider, &bytes, &self.provider_signature)
    }
}
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SignedResult {
    pub output: Digest,
    pub signature: Vec<u8>,
}
impl SignedResult {
    pub fn signing_bytes(agreement: &Agreement, output: Digest) -> Result<Vec<u8>> {
        commitment::bytes("result", &(agreement.digest()?, output))
    }
    pub fn verify(&self, agreement: &Agreement) -> Result<()> {
        verify(
            agreement.provider,
            &Self::signing_bytes(agreement, self.output)?,
            &self.signature,
        )
    }
}
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", deny_unknown_fields)]
pub enum Action {
    Open {
        agreement: Box<SignedAgreement>,
        result: SignedResult,
    },
    ClaimTrace {
        previous: Digest,
        ticks: u64,
        state: Digest,
        opening: Vec<u8>,
    },
    CommitMidpoint {
        previous: Digest,
        midpoint: Expansion,
    },
    Choose {
        previous: Digest,
        half: Half,
    },
    OpenStep {
        previous: Digest,
        before: Vec<u8>,
        after: Vec<u8>,
    },
    Concede {
        previous: Digest,
    },
    Timeout {
        previous: Digest,
    },
}
impl Action {
    pub fn previous(&self) -> Option<Digest> {
        match self {
            Self::Open { .. } => None,
            Self::ClaimTrace { previous, .. }
            | Self::CommitMidpoint { previous, .. }
            | Self::Choose { previous, .. }
            | Self::OpenStep { previous, .. }
            | Self::Concede { previous }
            | Self::Timeout { previous } => Some(*previous),
        }
    }
    pub fn to_bytes(&self) -> Result<Vec<u8>> {
        encode(self)
    }
    pub fn from_bytes(bytes: &[u8]) -> Result<Self> {
        decode(bytes)
    }
}
#[derive(Clone, Debug)]
pub struct Context<'a> {
    pub domain: &'a str,
    pub sender: PublicKey,
    pub height: u64,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Party {
    Challenger,
    Provider,
}
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Outcome {
    ValidStep,
    InvalidStep,
    InvalidEndpoint,
    Conceded(Party),
    Timeout(Party),
}
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Stage {
    AwaitTrace,
    AwaitMidpoint(Cursor),
    AwaitChoice { cursor: Cursor, midpoint: Expansion },
    AwaitStep(Cursor),
    Resolved(Outcome),
}
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct State {
    pub(crate) agreement: SignedAgreement,
    pub(crate) result: SignedResult,
    pub(crate) stage: Stage,
    pub(crate) deadline: u64,
    pub(crate) height: u64,
    pub(crate) position: Digest,
}
impl State {
    pub fn agreement(&self) -> &Agreement {
        &self.agreement.agreement
    }
    pub fn result(&self) -> &SignedResult {
        &self.result
    }
    pub fn stage(&self) -> &Stage {
        &self.stage
    }
    pub fn deadline(&self) -> u64 {
        self.deadline
    }
    pub fn position(&self) -> Digest {
        self.position
    }
    pub fn outcome(&self) -> Option<&Outcome> {
        if let Stage::Resolved(o) = &self.stage {
            Some(o)
        } else {
            None
        }
    }
    pub fn expected_party(&self) -> Option<Party> {
        match self.stage {
            Stage::AwaitChoice { .. } => Some(Party::Challenger),
            Stage::Resolved(_) => None,
            _ => Some(Party::Provider),
        }
    }
    pub fn to_bytes(&self) -> Result<Vec<u8>> {
        encode(self)
    }
    /// Restore only from authenticated application storage, never from a peer.
    /// This does not re-establish the history or its verdict.
    pub fn from_trusted_bytes(bytes: &[u8]) -> Result<Self> {
        let state: Self = decode(bytes)?;
        state.agreement.verify()?;
        state.result.verify(state.agreement())?;
        Ok(state)
    }
}
const MAX_MESSAGE: usize = 2 * catena_core::MAX_EXPORT as usize + 64 * 1024;
fn encode(value: &impl Serialize) -> Result<Vec<u8>> {
    let bytes = serde_json::to_vec(&(1u32, value))?;
    if bytes.len() > MAX_MESSAGE {
        return Err(Error::ExecutionLimit);
    }
    Ok(bytes)
}
fn decode<T: serde::de::DeserializeOwned>(bytes: &[u8]) -> Result<T> {
    if bytes.len() > MAX_MESSAGE {
        return Err(Error::ExecutionLimit);
    }
    let (version, value): (u32, T) = serde_json::from_slice(bytes)?;
    if version != 1 {
        return Err(Error::InvalidMove);
    }
    Ok(value)
}
