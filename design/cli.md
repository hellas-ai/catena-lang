# Command-line interface

The CLI follows the [system workflow](system.md): Alice supplies a program and
certificate, Bob checks them before lowering and execution, and Sue judges a
reference transition if the result is disputed. Commands expose these stages
through artifacts that the parties can exchange. The core owns their semantics;
the CLI coordinates the workflow.

Commands under `catena lean` require an installed Lean toolchain to prepare
artifacts. Consumer commands use the bundled core, so Bob can check Alice's
submission without building her Lean project.

## SmolLM2 workflow

Alice prepares the [SmolLM2 program and certificate](../models/SmolLM2/README.md).
From the repository root, she exports them into one artifact under `build/`:

```sh
mkdir -p build
catena lean export SmolLM2.Certificate \
  --program CatenaLean.Models.SmolLM2.program \
  --certificate CatenaLean.Models.SmolLM2.certificate \
  -o build/smollm2.ndjson
```

Alice sends the artifact to Bob, together with the intended computation inputs.
Bob checks the named program and certificate:

```sh
catena verify build/smollm2.ndjson \
  --program CatenaLean.Models.SmolLM2.program \
  --certificate CatenaLean.Models.SmolLM2.certificate
```

Bob then generates a GPU module containing source and the metadata needed to run it. Code generation checks the certificate again in
that invocation, ensuring it uses the verified program rather than trusting a
previous command's receipt:

```sh
catena codegen build/smollm2.ndjson \
  --program CatenaLean.Models.SmolLM2.program \
  --certificate CatenaLean.Models.SmolLM2.certificate \
  --target cuda --output-dir build/smollm2
```

The generated folder contains `meta.json` and `source.cu`, so Bob can read the
GPU source directly while keeping the metadata needed to execute it.

A rejected certificate stops this path before code generation. An explicit
`--allow-unverified` path supports development outside the certified workflow.
SmolLM2's certificate establishes safety and termination under its precondition;
it does not establish numerical correctness or correctness of generated GPU code.

Bob can check native execution with a small input that exercises the program's
configuration check. Arguments are the arena bytes followed by the prompt length;
the runtime assigns memory identities automatically:

```sh
cat > build/smollm2.inputs.json <<'JSON'
[
  {"kind":"mem","bytes":[]},
  {"kind":"u64","value":0}
]
JSON

catena runtime run build/smollm2 \
  --inputs build/smollm2.inputs.json \
  -o build/smollm2.result.json
```

This requires `nvcc` and a compatible CUDA GPU. The result has
`status: "native_executed"` and `execution.values: [{"kind":"u64","value":1}]`:
the call completed, but the program rejected `n = 0` before launching kernels.

## Dispute commands

`catena dispute` exposes the [bisection protocol](bisection.md) through files.
The first version uses the bundled Lean core, full configuration openings, and
an operator-controlled arbiter. It needs no service or new crate.

### Commands

| Command | Purpose |
| --- | --- |
| `keygen -o KEY` | Create an Ed25519 key file and print its public key. |
| `prepare EXPORT --program P --certificate C --inputs INPUTS --terms TERMS --arbiter PUBKEY --output-dir CASE` | Verify the computation and create a case directory. |
| `sign CASE --agreement AGREEMENT --key KEY -o SIGNED` | Add one party's signature, preserving and checking existing signatures. |
| `claim CASE --agreement AGREEMENT --result RESULT --key KEY -o CLAIM` | Commit the native output and sign it as the provider. |
| `move CASE --agreement AGREEMENT --history HISTORY --key KEY -o MESSAGE` | Prepare and sign the next move for that party. |
| `apply CASE --agreement AGREEMENT --history HISTORY --message MESSAGE --key KEY --height N -o HISTORY` | Validate a move as arbiter and emit the extended transcript. |
| `inspect CASE --agreement AGREEMENT --history HISTORY` | Replay the transcript and report the stage, next party, deadline, and outcome. |

Every row is prefixed by `catena dispute`. `move` defaults to the next bisection
move; `--action open --claim CLAIM`, `--action concede`, and `--action timeout`
select explicit protocol actions. Omit `--history` for an empty transcript.
Preparing a move never advances public state. Only `apply` records acceptance.

`prepare` copies the export and inputs into a new directory and writes a manifest
and unsigned agreement. Terms specify the job ID, domain, party public keys,
agreed limits, opening window, and response window. `--arbiter` pins a public
key from a locally trusted source. The manifest records declaration names, core
identity, and artifact digests; paths are relative to the case directory. Private
keys are stored separately. Preparation initializes reference execution and
rejects programs unsupported by that executor.

Each participant prepares its own case from the agreed artifacts and independently
pins the arbiter key. Receiving a case directory does not establish that trust.
Signing rechecks the export, inputs, and computed job. Case commands require the
agreement to match the locally prepared job and terms. The first signature produces a partial agreement; the
second produces a complete `SignedAgreement`. Claims and moves require both.
The arbiter key is CLI transport configuration, not a new game role or field in
`catena-dispute::Agreement`.

### Files and limits

`keygen` prints `{"public_key":"<64 hexadecimal characters>"}`. Use those keys
in the plain JSON terms file:

```json
{
  "id": "0101010101010101010101010101010101010101010101010101010101010101",
  "domain": "local-example",
  "challenger": "<challenger public key>",
  "provider": "<provider public key>",
  "limits": {"max_ticks": 1000000, "max_state_bytes": 16777216},
  "opens_at": 1,
  "expires_at": 100,
  "response_window": 10
}
```

The job ID and public keys are 32-byte hexadecimal strings. Replace the example
ID for each job and the key placeholders with `keygen` output. Heights are
logical values chosen by the arbiter operator.

A case contains `export.ndjson`, `inputs.json`, `manifest.json`, and
`agreement.json`. Generated dispute files use `{"version":1,"data":...}`;
protocol fields inside them retain their native encodings. Agreement signature
fields are null until signed. Move payloads contain the exact encoded action
bytes. Histories contain accepted events, never trusted state snapshots.

Files are limited to 256 MiB, manifests and agreements to 1 MiB, claims and terms
to 64 KiB, and keys to 4 KiB. Histories allow at most 1024 events. `move` defaults
to `--max-steps 1000000 --checkpoints 8`. These are local replay limits; the terms
set the agreed execution bounds. Full configuration openings and JSON byte arrays
can reach the transport file limit before the agreed state-size limit.

All output paths must be new. A `no_disagreement` result goes to stdout and
creates no move file; the challenger can explicitly concede or take no action.
An incorrect claim remains signable if its output shape is valid, but the
provider helper refuses to construct a reference trace for it.

### One round

After preparing the case, both parties sign the same agreement:

```sh
catena dispute sign case --agreement case/agreement.json \
  --key alice.key -o alice-agreement.json
catena dispute sign case --agreement alice-agreement.json \
  --key bob.key -o agreement.json
catena dispute claim case --agreement agreement.json \
  --result native-result.json --key bob.key -o claim.json
catena dispute move case --agreement agreement.json \
  --action open --claim claim.json --key alice.key -o open.json
catena dispute apply case --agreement agreement.json \
  --message open.json --key sue.key --height 10 -o history-1.json
catena dispute move case --agreement agreement.json \
  --history history-1.json --key bob.key -o trace.json
catena dispute apply case --agreement agreement.json \
  --history history-1.json --message trace.json --key sue.key --height 11 \
  -o history-2.json
```

Continue with `move` and `apply` until `inspect` reports an outcome. Each process
loads the case and reconstructs its state; no long-running process is required.

### Inputs and native results

Reuse `runtime run`'s input JSON: scalars preserve their raw bits, and buffers
contain bytes. Reference input buffers receive deterministic names from their
argument positions (`input:0`, `input:1`, ...); the adapter builds `Inputs` and
Lean validates them. Native allocation IDs never enter the agreed input identity.

`claim` reads the existing `native_executed` result format. It resolves each
returned buffer to its downloaded bytes, checking identities and lengths, then
constructs `OutputData`. It checks the entry name and asks the verified program
to validate the output shape before calling `Program::commit_output`.
The provider signature asserts the result's association with the agreed job;
the native report alone does not establish that association or correctness.
Reference execution must never replace a provider's claimed output.

### Authentication and resumption

A move file contains the agreement digest, exact `Action::to_bytes()` payload,
sender public key, and sender signature. The signature covers the first three
fields in that order, using a versioned, domain-separated, length-prefixed encoding.
It supplies `Context.sender`; the agreement supplies `Context.domain`.
There is no user-provided `--sender` assertion.

Transport signing preimages start with `catena-cli-dispute-v1\0`. Each following
field has a little-endian `u64` byte-length prefix. Move fields are `move`,
agreement digest, action bytes, and sender key. Receipt fields are `receipt`,
agreement digest, the move preimage, sender signature, height encoded as a
little-endian `u64`, and resulting position. Digests and keys use their raw bytes.

`apply` verifies the sender signature, reconstructs the previous state, and calls
`arbiter::apply`. An accepted event contains the signed move, assigned height,
resulting state position, and arbiter signature covering the event body and
agreement digest under a separate versioned domain. The transcript is an ordered list of these events. Imported
events must verify against the pinned arbiter key and replay successfully;
recomputed positions must match their receipts. A peer's serialized `State` is
never passed to `State::from_trusted_bytes`.

Heights are monotonic logical values supplied by the arbiter operator. They are
not wall-clock timestamps or independently proven chain heights. The arbiter
must maintain one authoritative transcript; signatures alone cannot prevent it
from signing conflicting histories. A future host adapter can supply consensus
ordering and authenticated heights without changing the game rules.

Each invocation using a case verifies the certificate and recomputes its job. `Provider` and `Challenger` reconstruct their local state through
`observe`; their helpers choose moves. `NoDisagreement` produces a report and no
move. It is not a verdict or an automatic concession.

### Implementation boundaries

`catena-cli` owns the command handler, file codecs, and signing helpers, and
shares native input codecs with `runtime run`. `catena-dispute` owns game
transitions, commitments, and agreement/result signing bytes; Lean owns language
rules. The CLI authenticates transcript events and replays them through
`arbiter::apply`. Move and receipt signatures wrap protocol bytes.

The first version rebuilds local sessions on each invocation. `--max-steps` and
`--checkpoints` bound local reference replay per invocation and do not alter
agreed limits. Persisted checkpoints can follow later. Bound input files,
messages, and transcript length before decoding or replaying them.

Use versioned artifact encodings and atomic, non-overwriting file output, as for
existing CLI commands. Key files contain a versioned Ed25519 seed, are created
with owner-only permissions, and are never printed. JSON results go to stdout;
diagnostics go to stderr. Rejected moves and backend/resource failures produce
no accepted event. A validly adjudicated loss is an outcome, not a CLI failure.

Test separate-process resumption, honest and false claims, buffer identity
normalization, tampered signatures, changed case artifacts, wrong arbiter keys,
stale moves, broken transcript chains, deadlines, and exhausted local budgets. The protocol
tests use CPU reference execution; native-output conversion uses runtime fixtures.
