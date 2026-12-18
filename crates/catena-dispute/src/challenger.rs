use crate::{Error, Result, execution::*, participant::Local, protocol::*};
pub struct Challenger<'p, 'a> {
    local: Local<'p, 'a>,
}
impl<'p, 'a> Challenger<'p, 'a> {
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
    /// Prepare a move without advancing the game; accepted moves arrive via observe.
    #[allow(clippy::should_implement_trait)] // A protocol action, not an iterator item.
    pub fn next(&mut self) -> Result<Action> {
        let state = self.local.state.as_ref().ok_or(Error::InvalidMove)?;
        let Stage::AwaitChoice { cursor, midpoint } = state.stage() else {
            return Err(Error::InvalidMove);
        };
        let half = self.local.session.choose(&cursor.children(midpoint)?)?;
        Ok(Action::Choose {
            previous: state.position(),
            half,
        })
    }
}
