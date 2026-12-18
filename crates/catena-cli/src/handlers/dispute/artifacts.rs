//! Versioned files and authentication for the CLI transport.
use crate::files;
use catena_core::Result;
use catena_dispute::{Action, Agreement, Digest, SignedAgreement};
use ed25519_dalek::{Signature, Signer, SigningKey, VerifyingKey};
use serde::{Deserialize, Serialize, de::DeserializeOwned};
use sha2::{Digest as _, Sha256};
use std::{io::Read, path::Path};

pub const MAX_FILE: u64 = 256 * 1024 * 1024;
pub const MAX_EVENTS: usize = 1024;
#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Artifact<T> {
    version: u32,
    data: T,
}
pub fn read_bytes(path: &Path, limit: u64) -> Result<Vec<u8>> {
    let mut bytes = Vec::new();
    std::fs::File::open(path)?
        .take(limit + 1)
        .read_to_end(&mut bytes)?;
    if bytes.len() as u64 > limit {
        return Err("artifact exceeds size limit".into());
    }
    Ok(bytes)
}
pub fn read<T: DeserializeOwned>(path: &Path, limit: u64) -> Result<T> {
    let artifact: Artifact<T> = serde_json::from_slice(&read_bytes(path, limit)?)?;
    if artifact.version != 1 {
        return Err("unsupported dispute artifact version".into());
    }
    Ok(artifact.data)
}
pub fn write<T: Serialize>(path: &Path, data: &T) -> Result<()> {
    let mut bytes = serde_json::to_vec_pretty(&Artifact { version: 1, data })?;
    bytes.push(b'\n');
    if bytes.len() as u64 > MAX_FILE {
        return Err("artifact exceeds size limit".into());
    }
    files::write(Some(path), &bytes)
}
pub fn hash(bytes: &[u8]) -> Digest {
    Digest(Sha256::digest(bytes).into())
}
pub fn hex(key: &[u8; 32]) -> String {
    key.iter().map(|b| format!("{b:02x}")).collect()
}
pub fn hex_bytes(text: &str) -> Result<[u8; 32]> {
    if text.len() != 64 || !text.is_ascii() {
        return Err("expected 64 hexadecimal characters".into());
    }
    let mut key = [0; 32];
    for (i, byte) in key.iter_mut().enumerate() {
        *byte = u8::from_str_radix(&text[i * 2..i * 2 + 2], 16)?;
    }
    Ok(key)
}
pub fn public_key(text: &str) -> Result<[u8; 32]> {
    let key = hex_bytes(text)?;
    VerifyingKey::from_bytes(&key)?;
    Ok(key)
}
#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Key {
    seed: [u8; 32],
}
pub fn keygen(path: &Path) -> Result<[u8; 32]> {
    let mut seed = [0; 32];
    getrandom::getrandom(&mut seed).map_err(|e| format!("key randomness: {e}"))?;
    // NamedTempFile creates the staged key with mode 0600.
    write(path, &Key { seed })?;
    Ok(SigningKey::from_bytes(&seed).verifying_key().to_bytes())
}
pub fn key(path: &Path) -> Result<SigningKey> {
    let key: Key = read(path, 4096)?;
    Ok(SigningKey::from_bytes(&key.seed))
}
pub fn verify(key: &[u8; 32], bytes: &[u8], signature: &[u8]) -> Result<()> {
    VerifyingKey::from_bytes(key)?.verify_strict(bytes, &Signature::from_slice(signature)?)?;
    Ok(())
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Acceptance {
    pub agreement: Agreement,
    pub challenger_signature: Option<Vec<u8>>,
    pub provider_signature: Option<Vec<u8>>,
}
impl Acceptance {
    pub fn check(&self, expected: &Agreement) -> Result<()> {
        if self.agreement != *expected {
            return Err("agreement does not match the locally prepared case".into());
        }
        let bytes = self.agreement.signing_bytes()?;
        for (key, signature) in [
            (&expected.challenger, &self.challenger_signature),
            (&expected.provider, &self.provider_signature),
        ] {
            if let Some(signature) = signature {
                verify(key, &bytes, signature)?;
            }
        }
        Ok(())
    }
    pub fn sign(&mut self, key: &SigningKey) -> Result<()> {
        self.check(&self.agreement)?;
        let public = key.verifying_key().to_bytes();
        let signature = key
            .sign(&self.agreement.signing_bytes()?)
            .to_bytes()
            .to_vec();
        if public == self.agreement.challenger {
            self.challenger_signature = Some(signature);
        } else if public == self.agreement.provider {
            self.provider_signature = Some(signature);
        } else {
            return Err("key is not a party to the agreement".into());
        }
        if self.challenger_signature.is_some() && self.provider_signature.is_some() {
            self.complete()?;
        }
        Ok(())
    }
    pub fn complete(&self) -> Result<SignedAgreement> {
        let signed = SignedAgreement {
            agreement: self.agreement.clone(),
            challenger_signature: self
                .challenger_signature
                .clone()
                .ok_or("missing challenger signature")?,
            provider_signature: self
                .provider_signature
                .clone()
                .ok_or("missing provider signature")?,
        };
        signed.verify()?;
        Ok(signed)
    }
}
fn payload(domain: &[u8], fields: &[&[u8]]) -> Vec<u8> {
    let mut bytes = b"catena-cli-dispute-v1\0".to_vec();
    for field in std::iter::once(&domain).chain(fields.iter()) {
        bytes.extend((field.len() as u64).to_le_bytes());
        bytes.extend_from_slice(field);
    }
    bytes
}
#[derive(Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Message {
    pub agreement: Digest,
    pub action: Vec<u8>,
    pub sender: [u8; 32],
    pub signature: Vec<u8>,
}
impl Message {
    fn bytes(&self) -> Vec<u8> {
        payload(b"move", &[&self.agreement.0, &self.action, &self.sender])
    }
    pub fn sign(agreement: &Agreement, action: &Action, key: &SigningKey) -> Result<Self> {
        let mut message = Self {
            agreement: agreement.digest()?,
            action: action.to_bytes()?,
            sender: key.verifying_key().to_bytes(),
            signature: vec![],
        };
        message.signature = key.sign(&message.bytes()).to_bytes().to_vec();
        Ok(message)
    }
    pub fn action(&self, agreement: &Agreement) -> Result<Action> {
        if self.agreement != agreement.digest()? {
            return Err("move belongs to another agreement".into());
        }
        if self.sender != agreement.provider && self.sender != agreement.challenger {
            return Err("move sender is not a participant".into());
        }
        verify(&self.sender, &self.bytes(), &self.signature)?;
        let action = Action::from_bytes(&self.action)?;
        if let Action::Open {
            agreement: signed, ..
        } = &action
            && signed.agreement != *agreement
        {
            return Err("opening agreement mismatch".into());
        }
        Ok(action)
    }
}
#[derive(Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Event {
    pub message: Message,
    pub height: u64,
    pub position: Digest,
    pub signature: Vec<u8>,
}
impl Event {
    fn bytes(&self) -> Vec<u8> {
        payload(
            b"receipt",
            &[
                &self.message.agreement.0,
                &self.message.bytes(),
                &self.message.signature,
                &self.height.to_le_bytes(),
                &self.position.0,
            ],
        )
    }
    pub fn sign(message: Message, height: u64, position: Digest, key: &SigningKey) -> Self {
        let mut event = Self {
            message,
            height,
            position,
            signature: vec![],
        };
        event.signature = key.sign(&event.bytes()).to_bytes().to_vec();
        event
    }
    pub fn verify(&self, arbiter: &[u8; 32]) -> Result<()> {
        verify(arbiter, &self.bytes(), &self.signature)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use catena_dispute::{AgreedLimits, Job};
    #[test]
    fn signatures_bind_transport_fields_and_domains() {
        let challenger = SigningKey::from_bytes(&[1; 32]);
        let provider = SigningKey::from_bytes(&[2; 32]);
        let arbiter = SigningKey::from_bytes(&[3; 32]);
        let agreement = Agreement {
            domain: "test".into(),
            job: Job {
                id: Digest([1; 32]),
                program: Digest([2; 32]),
                input: Digest([3; 32]),
                initial: Digest([4; 32]),
                limits: AgreedLimits::default(),
            },
            challenger: challenger.verifying_key().to_bytes(),
            provider: provider.verifying_key().to_bytes(),
            opens_at: 0,
            expires_at: 100,
            response_window: 10,
        };
        let mut acceptance = Acceptance {
            agreement: agreement.clone(),
            challenger_signature: None,
            provider_signature: None,
        };
        acceptance.sign(&challenger).unwrap();
        assert!(acceptance.complete().is_err());
        acceptance.sign(&provider).unwrap();
        acceptance.complete().unwrap();
        acceptance.challenger_signature.as_mut().unwrap()[0] ^= 1;
        assert!(acceptance.sign(&provider).is_err());
        let action = Action::Timeout {
            previous: Digest([5; 32]),
        };
        let message = Message::sign(&agreement, &action, &challenger).unwrap();
        assert_eq!(message.action(&agreement).unwrap(), action);
        let mut bad = message.clone();
        bad.action.push(b' ');
        assert!(bad.action(&agreement).is_err());
        let mut bad = message.clone();
        bad.sender = agreement.provider;
        assert!(bad.action(&agreement).is_err());
        let event = Event::sign(message, 12, Digest([6; 32]), &arbiter);
        event.verify(&arbiter.verifying_key().to_bytes()).unwrap();
        assert!(event.verify(&agreement.provider).is_err());
        let mut bad = event.clone();
        bad.height += 1;
        assert!(bad.verify(&arbiter.verifying_key().to_bytes()).is_err());
        let mut bad = event.clone();
        bad.position.0[0] ^= 1;
        assert!(bad.verify(&arbiter.verifying_key().to_bytes()).is_err());
    }
    #[test]
    fn key_files_are_private_and_never_overwritten() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("key");
        let public = keygen(&path).unwrap();
        assert_eq!(key(&path).unwrap().verifying_key().to_bytes(), public);
        assert!(keygen(&path).is_err());
        assert_eq!(key(&path).unwrap().verifying_key().to_bytes(), public);
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            assert_eq!(
                std::fs::metadata(path).unwrap().permissions().mode() & 0o777,
                0o600
            );
        }
        assert_eq!(public_key(&hex(&public)).unwrap(), public);
    }
}
