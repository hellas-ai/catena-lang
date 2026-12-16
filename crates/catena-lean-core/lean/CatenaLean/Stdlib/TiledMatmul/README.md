# TiledMatmul

Import `CatenaLean.Stdlib.TiledMatmul` (also included by `CatenaLean.Stdlib`).
The namespace exports a reusable kernel, not a standalone host program or
`ProgramCertificate`:

- `kernelBody`: row-major u8 tiled matmul with modulo-256 arithmetic,
  partial tiles, and two shared tiles per block.
- `launch`: a host statement that launches `kernelBody` on grid local `g`,
  allocating and disposing scratch named `shared`.
- `Pre`: the caller's dimension, binding, ownership, and credit obligations.
- `Post`: matrix ownership returned, no synchronization tokens, zero loop credits.
- `contract`: `HostDerives scale fs env (Pre ...) launch (Post ...) R`,
  for any return assertion `R` because the host launch continues normally.

The caller binds global memories `a`, `b`, `c`; u64 locals `m`, `n`, `k`, `tile`;
and `g = launchGrid m n tile`. It establishes `ValidDimensions` (positive sizes
and bounded machine arithmetic), separates the output from both inputs, and
supplies `initialResource` for the matrix cells and loop credits. Inputs may
alias each other. Scratch allocation is handled by `launch`. Additional resources
can be retained using the host frame rule subject to that rule's side conditions.
The fixed local names are part of this interface; callers set them before launch.

Compose `contract` with `HostDerives.seq` and `HostDerives.consequence` in a
caller's proof. The launch leaves host locals unchanged operationally; `Post`
currently makes no assertion about their values. If a continuation needs those
facts, retain them with the host frame rule.

`Proofs/` justifies the library contract once. No new axiom or standalone stdlib
certificate is introduced, and producer exports still include dependencies that
the verifier checks. Being part of stdlib does not bypass proof checking.

The contract establishes safety and termination, **not numerical correctness**
or preservation of input values. A stronger functional postcondition relating
output cells to the initial matrices still needs a proof. Generated GPU code and
the concrete reference stepper also remain outside this contract's proof scope.

```sh
lake build CatenaLean.Stdlib.TiledMatmul
```
