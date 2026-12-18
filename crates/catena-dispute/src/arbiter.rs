//! Pure public game transitions. The host supplies authenticated context.
use crate::{Error, Job, Program, Result, commitment, execution::Inputs, protocol::*};

/// Checks the agreed inputs and initial state through the backend.
pub struct Judge<'p, 'a> {
    pub(crate) program: &'p Program<'a>,
    pub(crate) job: Job,
}
impl<'p, 'a> Judge<'p, 'a> {
    pub fn new(program: &'p Program<'a>, job: &Job, inputs: &Inputs) -> Result<Self> {
        if program.job(job.id, inputs, job.limits)? != *job {
            return Err(Error::BindingMismatch);
        }
        Ok(Self {
            program,
            job: job.clone(),
        })
    }
}
fn key(agreement: &Agreement, party: Party) -> PublicKey {
    match party {
        Party::Challenger => agreement.challenger,
        Party::Provider => agreement.provider,
    }
}
fn stage(cursor: crate::Cursor) -> Stage {
    if cursor.is_leaf() {
        Stage::AwaitStep(cursor)
    } else {
        Stage::AwaitMidpoint(cursor)
    }
}
pub fn apply(
    judge: &Judge<'_, '_>,
    context: Context<'_>,
    recorded: Option<&State>,
    action: Action,
) -> Result<State> {
    let mut next = if let Some(state) = recorded {
        if state.agreement().job != judge.job || state.agreement().domain != context.domain {
            return Err(Error::BindingMismatch);
        }
        if action.previous() != Some(state.position)
            || state.outcome().is_some()
            || context.height < state.height
        {
            return Err(Error::InvalidMove);
        }
        let agreement = state.agreement();
        let expected = state.expected_party().ok_or(Error::InvalidMove)?;
        let mut next = state.clone();
        match &action {
            Action::Timeout { .. } => {
                let other = if expected == Party::Provider {
                    Party::Challenger
                } else {
                    Party::Provider
                };
                if context.height < state.deadline || context.sender != key(agreement, other) {
                    return Err(Error::InvalidMove);
                }
                next.stage = Stage::Resolved(Outcome::Timeout(expected));
            }
            _ => {
                if context.height >= state.deadline {
                    return Err(Error::InvalidMove);
                }
                if let Action::Concede { .. } = &action {
                    let party = if context.sender == agreement.provider {
                        Party::Provider
                    } else if context.sender == agreement.challenger {
                        Party::Challenger
                    } else {
                        return Err(Error::InvalidMove);
                    };
                    next.stage = Stage::Resolved(Outcome::Conceded(party));
                } else {
                    if context.sender != key(agreement, expected) {
                        return Err(Error::InvalidMove);
                    }
                    next.stage = match (&state.stage, &action) {
                        (
                            Stage::AwaitTrace,
                            Action::ClaimTrace {
                                ticks,
                                state: hash,
                                opening,
                                ..
                            },
                        ) => {
                            let cursor = judge.program.cursor(&judge.job, *ticks, *hash)?;
                            let configuration =
                                judge.program.restore(&judge.job, *hash, opening)?;
                            if judge.program.endpoint(
                                &judge.job,
                                &configuration,
                                state.result.output,
                            )? {
                                stage(cursor)
                            } else {
                                Stage::Resolved(Outcome::InvalidEndpoint)
                            }
                        }
                        (Stage::AwaitMidpoint(cursor), Action::CommitMidpoint { midpoint, .. }) => {
                            cursor.children(midpoint)?;
                            Stage::AwaitChoice {
                                cursor: cursor.clone(),
                                midpoint: midpoint.clone(),
                            }
                        }
                        (Stage::AwaitChoice { cursor, midpoint }, Action::Choose { half, .. }) => {
                            let children = cursor.children(midpoint)?;
                            stage(children[if *half == crate::Half::First { 0 } else { 1 }].clone())
                        }
                        (Stage::AwaitStep(cursor), Action::OpenStep { before, after, .. }) => {
                            let before =
                                judge.program.restore(&judge.job, cursor.before, before)?;
                            let after = judge.program.restore(&judge.job, cursor.after, after)?;
                            Stage::Resolved(if judge.program.tick(&judge.job, &before, &after)? {
                                Outcome::ValidStep
                            } else {
                                Outcome::InvalidStep
                            })
                        }
                        _ => return Err(Error::InvalidMove),
                    };
                }
            }
        }
        next
    } else {
        let Action::Open { agreement, result } = &action else {
            return Err(Error::InvalidMove);
        };
        agreement.verify()?;
        result.verify(&agreement.agreement)?;
        let a = &agreement.agreement;
        if a.job != judge.job || a.domain != context.domain {
            return Err(Error::BindingMismatch);
        }
        if context.sender != a.challenger
            || context.height < a.opens_at
            || context.height >= a.expires_at
        {
            return Err(Error::InvalidMove);
        }
        State {
            agreement: (**agreement).clone(),
            result: result.clone(),
            stage: Stage::AwaitTrace,
            deadline: 0,
            height: context.height,
            position: crate::Digest::default(),
        }
    };
    next.height = context.height;
    if next.outcome().is_none() {
        next.deadline = context
            .height
            .checked_add(next.agreement().response_window)
            .ok_or(Error::InvalidMove)?;
    }
    next.position = commitment::hash(
        "position",
        &(
            recorded.map(State::position),
            context.domain,
            context.sender,
            context.height,
            &action,
            &next.stage,
            next.deadline,
        ),
    )?;
    Ok(next)
}
