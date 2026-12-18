use crate::{
    Error, Result,
    arbiter::{self, Judge},
    execution::*,
    protocol::*,
};
pub(crate) struct Local<'p, 'a> {
    pub session: Session<'p, 'a>,
    judge: Judge<'p, 'a>,
    agreement: Agreement,
    pub state: Option<State>,
}
impl<'p, 'a> Local<'p, 'a> {
    pub fn new(
        program: &'p Program<'a>,
        agreement: &Agreement,
        inputs: &Inputs,
        limits: LocalLimits,
    ) -> Result<Self> {
        agreement.validate()?;
        Ok(Self {
            session: program.session(&agreement.job, inputs, limits)?,
            judge: Judge::new(program, &agreement.job, inputs)?,
            agreement: agreement.clone(),
            state: None,
        })
    }
    pub fn observe(&mut self, context: Context<'_>, action: Action) -> Result<&State> {
        if let Action::Open { agreement, .. } = &action
            && agreement.agreement != self.agreement
        {
            return Err(Error::BindingMismatch);
        }
        let next = arbiter::apply(&self.judge, context, self.state.as_ref(), action)?;
        self.state = Some(next);
        Ok(self.state.as_ref().unwrap())
    }
}
