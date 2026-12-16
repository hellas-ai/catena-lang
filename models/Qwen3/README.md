# Qwen3

Import `Qwen3` to use `CatenaLean.Models.Qwen3.program` and
`CatenaLean.Models.Qwen3.certificate`. This is part of the `Models` Lake library.

Qwen3-0.6B forward computation with runtime prompt length `n` (a u64 ABI argument),
and a runtime-owned byte arena. One `program` and one `certificate` cover every
ABI-valid call. The host creates its grid and checks `0 < n ≤ 40960`, memory binding, and the
required arena size before launching; invalid configurations return status 1.

The host launches embedding, loops over 28 decoder layers, and launches final
normalization and the output head. Each layer has 17 ordered launches: input
RMSNorm; Q/K/V projections; Q/K normalization; Q/K RoPE; attention; output
projection; residual; RMSNorm; gate/up projections; SiLU gating; down projection;
and residual. A successful call makes 479 launches. Launch completion orders
producer and consumer stages; intermediate tensors remain in the arena.

Each stage currently uses one participant owning the arena. The launch schedule
is explicit, but work within stages is still scalar. Tensor partitioning and
parallel stage kernels remain to be implemented. Modulo addressing guarantees
arena bounds, not that an access targets the intended tensor.

Loop bounds and layout offsets are evaluated from `n` at runtime. Host size checks
use wrapping `u64` arithmetic; the checked prompt bound proves that the arena size does not wrap. Kernel byte accesses retain the arena-bounded modulo
addressing convention. Weights, token IDs, scratch, and output contents are arbitrary;
there is no per-length compilation, certificate, or Lean check before execution.

The postcondition combines `ABI.postcondition` (full buffer ownership returned,
no outstanding tokens) with success `[]` or error `[1]`. The proof establishes
safety and termination, not end-to-end numerical correctness. Loop credits are
conservative proof-only budgets, not runtime work counters.

```sh
lake build Qwen3.Certificate
```

See the [Lean backend](../../crates/catena-lean-core/README.md).
