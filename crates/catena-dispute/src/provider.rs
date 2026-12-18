use crate::{Error, Result, execution::*, participant::Local, protocol::*};
pub struct Provider<'p, 'a> {
    local: Local<'p, 'a>,
}
impl<'p, 'a> Provider<'p, 'a> {
    pub fn new(
        program: &'p Program<'a>,
        agreement: &Agreement,
        inputs: &Inputs,
        limits: LocalLimits,
    ) -> Result<Self> {
        Ok(Self {
            local: Local::new(program, agreement, inputs, limits)?,
        })
    }
    pub fn state(&self) -> Option<&State> {
        self.local.state.as_ref()
    }
    pub fn observe(&mut self, context: Context<'_>, action: Action) -> Result<&State> {
        self.local.observe(context, action)
    }
    pub fn commit(&mut self) -> Result<Action> {
        let state = self.local.state.as_ref().ok_or(Error::InvalidMove)?;
        let previous = state.position();
        Ok(match state.stage() {
            Stage::AwaitTrace => {
                let (ticks, hash, opening) =
                    self.local.session.trace_claim(state.result().output)?;
                Action::ClaimTrace {
                    previous,
                    ticks,
                    state: hash,
                    opening,
                }
            }
            Stage::AwaitMidpoint(cursor) => Action::CommitMidpoint {
                previous,
                midpoint: self.local.session.expand(cursor)?,
            },
            Stage::AwaitStep(cursor) => Action::OpenStep {
                previous,
                before: self.local.session.open(cursor.lo, cursor.before)?,
                after: self.local.session.open(cursor.hi, cursor.after)?,
            },
            _ => return Err(Error::InvalidMove),
        })
    }
}
