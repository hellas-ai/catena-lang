//! File-based dispute workflow. The core and dispute crate own validation.
mod artifacts;
use crate::{files, module_artifact, native_values};
use artifacts::*;
use catena_core::{CoreBackend, Result, VerifyRequest};
use catena_dispute::{
    Action, AgreedLimits, Agreement, Context, Digest, Inputs, LocalLimits, Program, SignedResult,
    State,
    arbiter::{self, Judge},
    challenger::Challenger,
    provider::Provider,
};
use catena_lean_core::LeanCore;
use clap::{Args, Subcommand, ValueEnum};
use ed25519_dalek::Signer;
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};

#[derive(Debug, Subcommand)]
pub enum Command {
    /// Generate a private key and print its public key
    Keygen {
        #[arg(short, long)]
        output: PathBuf,
    },
    /// Verify artifacts and prepare a local case with a trusted arbiter
    Prepare {
        input: PathBuf,
        #[arg(long)]
        program: String,
        #[arg(long)]
        certificate: String,
        #[arg(long)]
        inputs: PathBuf,
        #[arg(long)]
        terms: PathBuf,
        #[arg(long)]
        arbiter: String,
        #[arg(long)]
        output_dir: PathBuf,
    },
    /// Add a participant's signature to an agreement
    Sign {
        #[command(flatten)]
        case: CaseArgs,
        #[arg(long)]
        key: PathBuf,
        #[arg(short, long)]
        output: PathBuf,
    },
    /// Commit and sign a native execution result
    Claim {
        #[command(flatten)]
        case: CaseArgs,
        #[arg(long)]
        result: PathBuf,
        #[arg(long)]
        key: PathBuf,
        #[arg(short, long)]
        output: PathBuf,
    },
    /// Prepare a signed move without advancing the accepted history
    Move {
        #[command(flatten)]
        case: CaseArgs,
        #[arg(long)]
        history: Option<PathBuf>,
        #[arg(long)]
        key: PathBuf,
        #[arg(long, value_enum, default_value = "next")]
        action: MoveAction,
        #[arg(long)]
        claim: Option<PathBuf>,
        #[arg(long, default_value_t = 1_000_000)]
        max_steps: u64,
        #[arg(long, default_value_t = 8)]
        checkpoints: usize,
        #[arg(short, long)]
        output: PathBuf,
    },
    /// Accept a move and sign the extended transcript as arbiter
    Apply {
        #[command(flatten)]
        case: CaseArgs,
        #[arg(long)]
        history: Option<PathBuf>,
        #[arg(long)]
        message: PathBuf,
        #[arg(long)]
        key: PathBuf,
        #[arg(long)]
        height: u64,
        #[arg(short, long)]
        output: PathBuf,
    },
    /// Verify and replay the transcript
    Inspect {
        #[command(flatten)]
        case: CaseArgs,
        #[arg(long)]
        history: Option<PathBuf>,
    },
}
#[derive(Debug, Args)]
pub struct CaseArgs {
    pub case: PathBuf,
    #[arg(long)]
    pub agreement: PathBuf,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
pub enum MoveAction {
    Next,
    Open,
    Concede,
    Timeout,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Terms {
    id: String,
    domain: String,
    challenger: String,
    provider: String,
    limits: AgreedLimits,
    opens_at: u64,
    expires_at: u64,
    response_window: u64,
}
#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Manifest {
    program: String,
    certificate: String,
    core: serde_json::Value,
    export_digest: Digest,
    inputs_digest: Digest,
    arbiter: [u8; 32],
    agreement: Agreement,
}
struct Case {
    manifest: Manifest,
    export: Vec<u8>,
    inputs: Inputs,
}
impl Case {
    fn load(path: &Path) -> Result<Self> {
        let manifest: Manifest = read(&path.join("manifest.json"), 1024 * 1024)?;
        let export = files::read_export(&path.join("export.ndjson"))?;
        let bytes = read_bytes(&path.join("inputs.json"), MAX_FILE)?;
        if hash(&export) != manifest.export_digest || hash(&bytes) != manifest.inputs_digest {
            return Err("case artifacts have changed".into());
        }
        let inputs = native_values::reference(serde_json::from_slice(&bytes)?);
        Ok(Self {
            manifest,
            export,
            inputs,
        })
    }
    fn prepare<'a>(&self, core: &'a LeanCore) -> Result<Program<'a>> {
        if serde_json::to_value(core.describe()?)? != self.manifest.core {
            return Err("case core identity differs from the bundled core".into());
        }
        let verified = core.verify(VerifyRequest {
            content_bytes: &self.export,
            program_name: &self.manifest.program,
            certificate_name: &self.manifest.certificate,
        })?;
        let program = Program::prepare(core, &verified)?;
        let agreed = &self.manifest.agreement.job;
        if program.job(agreed.id, &self.inputs, agreed.limits)? != *agreed {
            return Err("case job does not match verified artifacts".into());
        }
        Ok(program)
    }
}
fn report(value: serde_json::Value) -> Result<()> {
    let mut bytes = serde_json::to_vec_pretty(&value)?;
    bytes.push(b'\n');
    files::write(None, &bytes)
}
fn summary(state: Option<&State>) -> serde_json::Value {
    match state {
        Some(state) => {
            serde_json::json!({"stage":state.stage(), "next_party":state.expected_party(), "deadline":state.deadline(), "outcome":state.outcome(), "position":state.position()})
        }
        None => {
            serde_json::json!({"stage":"unopened", "next_party":"Challenger", "deadline":null, "outcome":null})
        }
    }
}
fn history(path: Option<&Path>) -> Result<Vec<Event>> {
    let events: Vec<Event> = match path {
        Some(path) => read(path, MAX_FILE)?,
        None => vec![],
    };
    if events.len() > MAX_EVENTS {
        return Err("transcript event limit exceeded".into());
    }
    Ok(events)
}
fn replay(
    judge: &Judge<'_, '_>,
    agreement: &Agreement,
    arbiter: &[u8; 32],
    events: &[Event],
) -> Result<(Option<State>, Vec<Action>)> {
    let mut state = None;
    let mut actions = Vec::new();
    for event in events {
        event.verify(arbiter)?;
        let action = event.message.action(agreement)?;
        let next = arbiter::apply(
            judge,
            Context {
                domain: &agreement.domain,
                sender: event.message.sender,
                height: event.height,
            },
            state.as_ref(),
            action.clone(),
        )?;
        if next.position() != event.position {
            return Err("transcript position does not match replay".into());
        }
        state = Some(next);
        actions.push(action);
    }
    Ok((state, actions))
}

pub fn run(command: Command) -> Result<()> {
    match command {
        Command::Keygen { output } => {
            return report(serde_json::json!({"public_key":hex(&keygen(&output)?)}));
        }
        Command::Prepare {
            input,
            program,
            certificate,
            inputs,
            terms,
            arbiter,
            output_dir,
        } => {
            let arbiter = public_key(&arbiter)?;
            let terms: Terms = serde_json::from_slice(&read_bytes(&terms, 64 * 1024)?)?;
            let export = files::read_export(&input)?;
            let bytes = read_bytes(&inputs, MAX_FILE)?;
            let inputs = native_values::reference(serde_json::from_slice(&bytes)?);
            let core = LeanCore::bundled()?;
            let verified = core.verify(VerifyRequest {
                content_bytes: &export,
                program_name: &program,
                certificate_name: &certificate,
            })?;
            let reference = Program::prepare(&core, &verified)?;
            let agreement = Agreement {
                domain: terms.domain,
                job: reference.job(Digest(hex_bytes(&terms.id)?), &inputs, terms.limits)?,
                challenger: public_key(&terms.challenger)?,
                provider: public_key(&terms.provider)?,
                opens_at: terms.opens_at,
                expires_at: terms.expires_at,
                response_window: terms.response_window,
            };
            let manifest = Manifest {
                program,
                certificate,
                core: serde_json::to_value(core.describe()?)?,
                export_digest: hash(&export),
                inputs_digest: hash(&bytes),
                arbiter,
                agreement: agreement.clone(),
            };
            let parent = output_dir
                .parent()
                .filter(|p| !p.as_os_str().is_empty())
                .unwrap_or(Path::new("."));
            let staged = tempfile::tempdir_in(parent)?;
            files::write(Some(&staged.path().join("export.ndjson")), &export)?;
            files::write(Some(&staged.path().join("inputs.json")), &bytes)?;
            write(&staged.path().join("manifest.json"), &manifest)?;
            write(
                &staged.path().join("agreement.json"),
                &Acceptance {
                    agreement,
                    challenger_signature: None,
                    provider_signature: None,
                },
            )?;
            module_artifact::publish_directory(staged.path(), &output_dir)?;
            return report(serde_json::json!({"case":output_dir, "arbiter":hex(&arbiter)}));
        }
        _ => {}
    }
    let args = match &command {
        Command::Sign { case, .. }
        | Command::Claim { case, .. }
        | Command::Move { case, .. }
        | Command::Apply { case, .. }
        | Command::Inspect { case, .. } => case,
        _ => unreachable!(),
    };
    let case = Case::load(&args.case)?;
    let core = LeanCore::bundled()?;
    let program = case.prepare(&core)?;
    let agreement = &case.manifest.agreement;
    let mut acceptance: Acceptance = read(&args.agreement, 1024 * 1024)?;
    acceptance.check(agreement)?;
    if let Command::Sign {
        key: path, output, ..
    } = command
    {
        acceptance.sign(&key(&path)?)?;
        return write(&output, &acceptance);
    }
    let signed = acceptance.complete()?;
    match command {
        Command::Claim {
            result,
            key: path,
            output,
            ..
        } => {
            let key = key(&path)?;
            if key.verifying_key().to_bytes() != agreement.provider {
                return Err("only the provider can sign a result claim".into());
            }
            let data =
                native_values::output(&read_bytes(&result, MAX_FILE)?, &case.manifest.program)?;
            let digest = program.commit_output(&agreement.job, &data)?;
            let claim = SignedResult {
                output: digest,
                signature: key
                    .sign(&SignedResult::signing_bytes(agreement, digest)?)
                    .to_bytes()
                    .to_vec(),
            };
            write(&output, &claim)
        }
        Command::Inspect { history: path, .. } => {
            let events = history(path.as_deref())?;
            let judge = Judge::new(&program, &agreement.job, &case.inputs)?;
            let (state, _) = replay(&judge, agreement, &case.manifest.arbiter, &events)?;
            report(summary(state.as_ref()))
        }
        Command::Apply {
            history: path,
            message,
            key: key_path,
            height,
            output,
            ..
        } => {
            let key = key(&key_path)?;
            if key.verifying_key().to_bytes() != case.manifest.arbiter {
                return Err("key does not match the pinned arbiter".into());
            }
            let mut events = history(path.as_deref())?;
            if events.len() == MAX_EVENTS {
                return Err("transcript event limit exceeded".into());
            }
            let judge = Judge::new(&program, &agreement.job, &case.inputs)?;
            let (state, _) = replay(&judge, agreement, &case.manifest.arbiter, &events)?;
            let message: Message = read(&message, MAX_FILE)?;
            let action = message.action(agreement)?;
            let next = arbiter::apply(
                &judge,
                Context {
                    domain: &agreement.domain,
                    sender: message.sender,
                    height,
                },
                state.as_ref(),
                action,
            )?;
            events.push(Event::sign(message, height, next.position(), &key));
            write(&output, &events)?;
            report(summary(Some(&next)))
        }
        Command::Move {
            history: path,
            key: key_path,
            action,
            claim,
            max_steps,
            checkpoints,
            output,
            ..
        } => {
            if (action == MoveAction::Open) != claim.is_some() {
                return Err("--claim is required only with --action open".into());
            }
            let key = key(&key_path)?;
            let sender = key.verifying_key().to_bytes();
            if sender != agreement.provider && sender != agreement.challenger {
                return Err("key is not a participant".into());
            }
            let events = history(path.as_deref())?;
            let judge = Judge::new(&program, &agreement.job, &case.inputs)?;
            let (state, actions) = replay(&judge, agreement, &case.manifest.arbiter, &events)?;
            if state.as_ref().is_some_and(|s| s.outcome().is_some()) {
                return Err("dispute is already resolved".into());
            }
            let prepared = match action {
                MoveAction::Open => {
                    if state.is_some() || sender != agreement.challenger {
                        return Err("only the challenger can open an unopened dispute".into());
                    }
                    let result: SignedResult = read(claim.as_deref().unwrap(), 64 * 1024)?;
                    result.verify(agreement)?;
                    Action::Open {
                        agreement: Box::new(signed),
                        result,
                    }
                }
                MoveAction::Concede | MoveAction::Timeout => {
                    let state = state.as_ref().ok_or("dispute is not open")?;
                    if action == MoveAction::Concede {
                        Action::Concede {
                            previous: state.position(),
                        }
                    } else {
                        Action::Timeout {
                            previous: state.position(),
                        }
                    }
                }
                MoveAction::Next => {
                    let limits = LocalLimits {
                        max_steps,
                        checkpoints,
                    };
                    let next = if sender == agreement.provider {
                        let mut provider =
                            Provider::new(&program, agreement, &case.inputs, limits)?;
                        for (event, action) in events.iter().zip(actions) {
                            provider.observe(
                                Context {
                                    domain: &agreement.domain,
                                    sender: event.message.sender,
                                    height: event.height,
                                },
                                action,
                            )?;
                        }
                        provider.commit()
                    } else {
                        let mut challenger =
                            Challenger::new(&program, agreement, &case.inputs, limits)?;
                        for (event, action) in events.iter().zip(actions) {
                            challenger.observe(
                                Context {
                                    domain: &agreement.domain,
                                    sender: event.message.sender,
                                    height: event.height,
                                },
                                action,
                            )?;
                        }
                        challenger.next()
                    };
                    match next {
                        Ok(action) => action,
                        Err(catena_dispute::Error::NoDisagreement) => {
                            return report(
                                serde_json::json!({"status":"no_disagreement", "position":state.as_ref().map(State::position)}),
                            );
                        }
                        Err(error) => return Err(error.into()),
                    }
                }
            };
            write(&output, &Message::sign(agreement, &prepared, &key)?)
        }
        _ => unreachable!(),
    }
}
