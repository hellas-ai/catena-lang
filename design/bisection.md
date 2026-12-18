# Bisection API

The `catena-dispute` crate implements the [Alice–Bob–Sue game](system.md).
This specification defines its API and responsibilities. The Lean core constructs
configurations and computes transitions.

## Who does what?

- **Provider (Bob)** runs the program on the GPU and signs his claimed output.
- **Challenger (Alice)** checks it using reference execution in Lean. If she disagrees, she
  challenges Bob.
- **Arbiter (Sue)** validates public moves, checks the final disputed step using Lean and resolves the challenge.

A configuration is the complete execution state: remaining work, local values,
memory, and scheduler state. The game compares configurations along the Lean
reference execution, not snapshots of the GPU’s execution.

## How the game works

Both parties agree on the verified program, input, and Lean core version. Lean
constructs their common starting configuration.

Bob supplies a claimed final configuration and a trace length. Sue first checks
that this configuration has finished successfully and contains Bob’s signed
output. This checks the endpoint; it does not yet prove that execution reaches it.

The parties then narrow the disputed interval:

1. Bob sends a hash of the midpoint configuration, fixing his claim.
2. Alice computes that midpoint using Lean.
3. If the hashes differ, she selects the first half. Otherwise, she selects the
   second half.
4. Repeat until only one step remains. Bob reveals its two configurations, and
   Sue checks their hashes and the transition using Lean.

For example, consider two increments starting at `3`. Bob claims the result is
`6`. If he claims the intermediate value is `4`, Alice selects the second
increment: Sue checks whether incrementing `4` produces `6`. If Bob claims the
intermediate value is `5`, Alice selects the first increment instead.

If one execution finishes earlier, its configuration stays unchanged at later
trace positions. This padding lets both parties compare the same positions.
Sue accepts an unchanged terminal configuration as padding; it is not an
ordinary machine step. Faulted or blocked states also stay unchanged, but never
qualify as a successful final result. Local resource limits are errors, not
terminal states or evidence of cheating.

## Crate

`catena-dispute` depends on `catena-core`. The application supplies the Lean
backend; the dispute crate needs no GPU runtime.

The crate separates responsibilities into these modules:

| Module | Responsibility |
| --- | --- |
| `execution` | Prepare a computation; replay through Lean and cache configurations |
| `bisection` | Hash configurations, split intervals, and select the disputed half |
| `protocol` | Agreements, signed claims, messages, turns, and deadlines |
| `challenger` | Alice’s helper for choosing and submitting challenges |
| `provider` | Bob’s helper for producing midpoint claims and revealing states |
| `arbiter` | Validate public moves and ask Lean to judge the final step |

Networking, storage, signing keys, and payments belong to the application.
The [CLI integration](cli.md#dispute-commands) defines file exchange, move
authentication, and transcript replay.

## API shape

The API uses five main types:

- `Program`: a verified program prepared for disputes.
- `Job`: the agreed program, input, initial state, core version, and limits.
- `Session`: local reference execution and cached configurations.
- `Cursor`: the interval currently being disputed and its endpoint hashes.
- `State`: the public game state, including whose turn it is and the deadline.

Local execution API:

```rust,ignore
let core = LeanCore::bundled()?;
let verified = core.verify(request)?;
let program = catena_dispute::Program::prepare(&core, &verified)?;
let job = program.job(job_id, &inputs, agreed_limits)?;

// Commit the actual GPU output, including buffer contents.
let output = program.commit_output(&job, &actual_output)?;

// Each participant keeps a separate local session.
let mut session = program.session(&job, &inputs, local_limits)?;
let midpoint = session.expand(&cursor)?;
let halves = cursor.children(&midpoint)?;
let selected = session.choose(&halves)?;
```

`commit_output` records Bob’s claim without running Lean. `expand` computes a
midpoint through Lean; `children` derives the two intervals; `choose` compares
against local execution. These methods do not authenticate messages or advance
public turns.

The role APIs wrap this local work through `challenger::Challenger`,
`provider::Provider`, and `arbiter::apply`:

```rust,ignore
let action = challenger.next()?;   // Alice prepares her next move.
let action = provider.commit()?;   // Bob prepares his response.
let next = arbiter::apply(&judge, context, state.as_ref(), action)?;
```

`context` supplies the authenticated sender and current height. `judge` uses the
agreed Lean machine. Participants update their local view with `observe` only
when a move is accepted. Public moves follow this sequence:

```text
Open challenge → Bob supplies final state → Bob commits midpoint
                                                ↓
                                         Alice chooses half
                                                ↓
                              Repeat, or reveal and judge one step
```

Each move must match the current job, turn, and previous state. Invalid moves
leave the state and deadline unchanged. A missing response can lose by timeout;
a valid final step resolves the challenge for Bob, an invalid one against Bob.

## Lean core interface

The [Machine API](../crates/catena-core/src/machine.rs) provides initialization,
stepping, replay, restoration, and transition checking for its bound program.
`step()` and `advance()` return `ExecutionOutcome { configuration, steps }`.
The Rust wrapper implements `step()` with Lean's bounded execution at budget one.
The count records actual transitions; exhausting a requested budget is not a
configuration status. A halted, faulted, or blocked state takes zero steps.
State inspection belongs to `Configuration`:

- `execution_status()` reports running, halted, faulted, or blocked.
- `canonical_structure()` gives equivalent configurations identical structural
  representations before Rust hashes them. This is the single structural view
  of the exported snapshot, including program, core build, and execution profile.
  Raw JSON bytes are not sufficient.
- `returned_output()` extracts scalar bits and buffer contents independently of
  native pointers or allocation IDs. It returns `None` when the configuration has
  no return value, including a halted state without a return. Malformed returned
  data produces an error.

`Program::validate_output_shape(&output)` checks portable output against the
program's ABI. It checks shape, not whether execution produced the claimed output.
Each configuration retains its program binding for inspection without a machine.
The backend reuses known status classifications; it does not execute extra steps
just to attach a status to each execution result.

Sessions replay with bounded `advance()` calls and charge actual transitions to
their cumulative local budget. A failed batch consumes its reserved budget since
the backend may have executed a prefix. Padding belongs to the dispute protocol:
the arbiter computes one core step and compares its resulting commitment with
the claimed next state, accepting unchanged stopped states as padded ticks.
`Machine::check_transition()` retains its stricter meaning: exactly one actual
transition, excluding stopped-state padding.

Before accepting a job, check that its program is supported by reference
execution and that its input satisfies the admitted certificate’s precondition.
The machine rejects allocation/free statements. For the admitted ABI precondition,
initialization checks argument types, distinct parameter and buffer names, buffer
extents, and an exact heap containing every input byte. Program-specific guards
remain in the executable program.

## First implementation

The first implementation uses full configuration reveals and direct Lean checking. Sue has the
verified program and agreed input context. This reveals memory contents and can
be expensive for large states; compact proofs and zero knowledge come later.

Implement core support first, then a local bisection example, then signed turns
and deadlines in the same crate. Finally connect actual GPU outputs. Test both
honest and false results, terminal padding, state hashes, replay protection, and
timeouts. Local execution failures must never be reported as proof of fraud.

The native runtime’s `download_output` converts actual results to `OutputData`.
`arbiter::Judge::new` independently checks the agreed input and initial state.
Signatures use Ed25519; hashes use SHA-256 with separate versioned domains.
Configuration openings are capped at 64 MiB by the protocol and may be further
limited by the job. A session bounds replay steps and checkpoint count.

Run the CPU-only game tests with `cargo test -p catena-dispute`. To also exercise
producer export and real certificate admission, run
`cargo test -p catena-dispute --test verified -- --ignored` with the Lean producer
toolchain available. Save public states with `State::to_bytes` and restore only
from authenticated application storage with `State::from_trusted_bytes`.
