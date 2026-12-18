use crate::{Cursor, Digest, Error, Expansion, Half, Result, commitment};
use catena_core::{
    Configuration, CoreBackend, ExecutionStatus, Heap, Machine, OutputData, ProgramUse, Value,
    VerifiedProgram,
};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

#[derive(Clone, Debug)]
pub struct Inputs {
    pub values: Vec<Value>,
    pub heap: Heap,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AgreedLimits {
    pub max_ticks: u64,
    pub max_state_bytes: u64,
}
impl Default for AgreedLimits {
    fn default() -> Self {
        Self {
            max_ticks: 1_000_000,
            max_state_bytes: 16 * 1024 * 1024,
        }
    }
}
#[derive(Clone, Copy, Debug)]
pub struct LocalLimits {
    pub max_steps: u64,
    pub checkpoints: usize,
}
impl Default for LocalLimits {
    fn default() -> Self {
        Self {
            max_steps: 1_000_000,
            checkpoints: 8,
        }
    }
}
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Job {
    pub id: Digest,
    pub program: Digest,
    pub input: Digest,
    pub initial: Digest,
    pub limits: AgreedLimits,
}
impl Job {
    pub fn digest(&self) -> Result<Digest> {
        commitment::hash("job", self)
    }
    fn scope(&self) -> Result<Digest> {
        commitment::hash(
            "state-scope",
            &(self.id, self.program, self.input, self.limits),
        )
    }
}
/// Verified computation executed by the supplied backend.
pub struct Program<'a> {
    machine: Box<dyn Machine + 'a>,
    identity: Digest,
}
impl<'a> Program<'a> {
    pub fn prepare(core: &'a dyn CoreBackend, verified: &VerifiedProgram) -> Result<Self> {
        let identity = commitment::hash(
            "program",
            &(
                core.describe()?,
                verified.program().name(),
                commitment::hash("export", &verified.program().export()?)?,
                verified.receipt(),
            ),
        )?;
        Ok(Self {
            machine: core.machine(ProgramUse::Verified(verified))?,
            identity,
        })
    }
    pub fn job(&self, id: Digest, inputs: &Inputs, limits: AgreedLimits) -> Result<Job> {
        if limits.max_ticks == 0
            || limits.max_state_bytes == 0
            || limits.max_state_bytes > catena_core::MAX_EXPORT / 4
        {
            return Err(Error::ExecutionLimit);
        }

        let initial = self.machine.initialize(&inputs.values, &inputs.heap)?;
        let input = commitment::hash(
            "input",
            &(&inputs.values, inputs.heap.iter().collect::<Vec<_>>()),
        )?;
        let mut job = Job {
            id,
            program: self.identity,
            input,
            initial: Digest::default(),
            limits,
        };
        job.initial = self.state_commitment(&job, &initial)?;
        Ok(job)
    }
    fn check(&self, job: &Job) -> Result<()> {
        if job.program != self.identity {
            return Err(Error::BindingMismatch);
        }
        if job.limits.max_ticks == 0
            || job.limits.max_state_bytes == 0
            || job.limits.max_state_bytes > catena_core::MAX_EXPORT / 4
        {
            return Err(Error::ExecutionLimit);
        }
        Ok(())
    }
    pub fn commit_output(&self, job: &Job, output: &OutputData) -> Result<Digest> {
        self.check(job)?;
        if serde_json::to_vec(output)?.len() as u64 > job.limits.max_state_bytes {
            return Err(Error::ExecutionLimit);
        }
        self.machine.program().validate_output_shape(output)?;
        commitment::hash("output", &(job.digest()?, output))
    }
    pub fn state_commitment(&self, job: &Job, state: &Configuration) -> Result<Digest> {
        self.check(job)?;
        let tree = state.canonical_structure()?;
        let mut budget = job.limits.max_state_bytes;
        let value = commitment::tree(&tree, &mut budget, 0)?;
        commitment::hash("configuration", &(job.scope()?, value))
    }
    pub fn session<'p>(
        &'p self,
        job: &Job,
        inputs: &Inputs,
        limits: LocalLimits,
    ) -> Result<Session<'p, 'a>> {
        if self.job(job.id, inputs, job.limits)? != *job {
            return Err(Error::BindingMismatch);
        }
        if limits.checkpoints == 0 {
            return Err(Error::ExecutionLimit);
        }
        let initial = self.machine.initialize(&inputs.values, &inputs.heap)?;
        Ok(Session {
            program: self,
            job: job.clone(),
            limits,
            used: 0,
            checkpoints: BTreeMap::from([(0, initial)]),
        })
    }
    pub fn cursor(&self, job: &Job, ticks: u64, final_state: Digest) -> Result<Cursor> {
        self.check(job)?;
        if ticks == 0 || ticks > job.limits.max_ticks {
            return Err(Error::InvalidMove);
        }
        Ok(Cursor {
            job: job.digest()?,
            lo: 0,
            hi: ticks,
            before: job.initial,
            after: final_state,
        })
    }
    pub(crate) fn restore(
        &self,
        job: &Job,
        expected: Digest,
        bytes: &[u8],
    ) -> Result<Configuration> {
        self.check(job)?;
        if bytes.len() as u64 > job.limits.max_state_bytes {
            return Err(Error::ExecutionLimit);
        }
        let state = self.machine.restore(bytes)?;
        if self.state_commitment(job, &state)? != expected {
            return Err(Error::InvalidOpening);
        }
        Ok(state)
    }
    pub(crate) fn endpoint(
        &self,
        job: &Job,
        state: &Configuration,
        output: Digest,
    ) -> Result<bool> {
        // Halting without an ABI return is not success.
        let Some(data) = state.returned_output()? else {
            return Ok(false);
        };
        Ok(self.commit_output(job, &data)? == output)
    }
    pub(crate) fn tick(
        &self,
        job: &Job,
        before: &Configuration,
        after: &Configuration,
    ) -> Result<bool> {
        // Accept the core's unchanged stopped state as dispute padding.
        let next = self.machine.step(before)?.configuration;
        Ok(self.state_commitment(job, &next)? == self.state_commitment(job, after)?)
    }
}
/// Replay with a cumulative budget and cached configurations.
pub struct Session<'p, 'a> {
    pub(crate) program: &'p Program<'a>,
    pub(crate) job: Job,
    limits: LocalLimits,
    used: u64,
    checkpoints: BTreeMap<u64, Configuration>,
}
impl Session<'_, '_> {
    pub fn at(&mut self, tick: u64) -> Result<Configuration> {
        if tick > self.job.limits.max_ticks {
            return Err(Error::InvalidMove);
        }
        let (&start, state) = self
            .checkpoints
            .range(..=tick)
            .next_back()
            .ok_or(Error::InvalidMove)?;
        let mut state = state.clone();
        let distance = tick - start;
        if distance > 0 {
            let allowance = distance.min(self.limits.max_steps - self.used);
            // Failed batches may execute a prefix; refund unused budget only on success.
            self.used += allowance;
            let result = self.program.machine.advance(&state, allowance)?;
            if result.steps > allowance {
                return Err(Error::Backend("backend exceeded replay budget".into()));
            }
            self.used -= allowance - result.steps;
            state = result.configuration;
            if result.steps < distance && state.execution_status()? == ExecutionStatus::Running {
                return Err(Error::ExecutionLimit);
            }
        }
        self.program.state_commitment(&self.job, &state)?;
        if tick > 0 && self.limits.checkpoints > 1 {
            if self.checkpoints.len() >= self.limits.checkpoints
                && let Some(key) = self.checkpoints.keys().copied().find(|k| *k != 0)
            {
                self.checkpoints.remove(&key);
            }
            self.checkpoints.insert(tick, state.clone());
        }
        Ok(state)
    }
    fn check_cursor(&self, cursor: &Cursor) -> Result<()> {
        if cursor.job != self.job.digest()?
            || cursor.lo >= cursor.hi
            || cursor.hi > self.job.limits.max_ticks
        {
            return Err(Error::BindingMismatch);
        }
        Ok(())
    }
    pub fn expand(&mut self, cursor: &Cursor) -> Result<Expansion> {
        self.check_cursor(cursor)?;
        let tick = cursor.midpoint()?;
        let state = self.at(tick)?;
        Ok(Expansion {
            tick,
            state: self.program.state_commitment(&self.job, &state)?,
        })
    }
    pub fn choose(&mut self, halves: &[Cursor; 2]) -> Result<Half> {
        for c in halves {
            self.check_cursor(c)?;
        }
        if halves[0].hi != halves[1].lo || halves[0].after != halves[1].before {
            return Err(Error::InvalidMove);
        }
        let low = self.at(halves[0].lo)?;
        if self.program.state_commitment(&self.job, &low)? != halves[0].before {
            return Err(Error::BindingMismatch);
        }
        for (c, half) in halves.iter().zip([Half::First, Half::Second]) {
            let state = self.at(c.hi)?;
            if self.program.state_commitment(&self.job, &state)? != c.after {
                return Ok(half);
            }
        }
        Err(Error::NoDisagreement)
    }
    pub fn open(&mut self, tick: u64, expected: Digest) -> Result<Vec<u8>> {
        let state = self.at(tick)?;
        if self.program.state_commitment(&self.job, &state)? != expected {
            return Err(Error::InvalidOpening);
        }
        self.export_opening(&state)
    }
    fn export_opening(&self, state: &Configuration) -> Result<Vec<u8>> {
        let bytes = state.export()?;
        if bytes.len() as u64 > self.job.limits.max_state_bytes {
            return Err(Error::ExecutionLimit);
        }
        Ok(bytes)
    }
    /// Build a trace only if its output matches the signed claim.
    pub fn trace_claim(&mut self, output: Digest) -> Result<(u64, Digest, Vec<u8>)> {
        // Pad to the agreed bound; no exact halt count is needed.
        let ticks = self.job.limits.max_ticks;
        let state = self.at(ticks)?;
        let data = state
            .returned_output()?
            .ok_or(Error::UnsuccessfulExecution)?;
        if self.program.commit_output(&self.job, &data)? != output {
            return Err(Error::OutputMismatch);
        }
        let digest = self.program.state_commitment(&self.job, &state)?;
        Ok((ticks, digest, self.export_opening(&state)?))
    }
}
