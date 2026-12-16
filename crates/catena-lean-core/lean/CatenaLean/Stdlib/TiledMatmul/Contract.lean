import CatenaLean.Stdlib.TiledMatmul.Proofs.Host

namespace CatenaLean.Stdlib.TiledMatmul

/-- Caller obligations for `launch`. Inputs may alias each other, but the output
must be separate. The resource owns exactly the matrix cells and loop credits;
scratch is allocated by the launch. Other host locals are unrestricted. -/
def Pre (env : MemoryEnv) (a b c : MemRef) (m n k tile : Nat)
    (bytes : Address → BitVec 8) : Assertion := fun state resource =>
  ValidDimensions m n k tile ∧ c ≠ a ∧ c ≠ b ∧
  env "a" = some (.global, a) ∧ env "b" = some (.global, b) ∧
  env "c" = some (.global, c) ∧
  state "m" = .u64 (BitVec.ofNat 64 m) ∧
  state "n" = .u64 (BitVec.ofNat 64 n) ∧
  state "k" = .u64 (BitVec.ofNat 64 k) ∧
  state "tile" = .u64 (BitVec.ofNat 64 tile) ∧
  state "g" = .grid (launchGrid m n tile) ∧
  resource = initialResource a b c m n k tile bytes

/-- Composable safety/termination contract for the stdlib launch. The launch
returns normally, restores matrix ownership, disposes scratch and synchronization
tokens, and consumes its loop credits. `Post` does not specify output values.
No standalone `ProgramCertificate` or new axiom is needed. -/
theorem contract : HostDerives scale fs env
    (Pre env a b c m n k tile bytes) launch (Post a b c m n k) R := by
  apply HostDerives.pointwise
  rintro state resource ⟨dimensions, separateA, separateB, bindA, bindB, bindC,
    mEq, nEq, kEq, tileEq, gridEq, rfl⟩
  exact launch_derivation dimensions separateA separateB bindA bindB bindC
    mEq tileEq nEq kEq gridEq bytes

end CatenaLean.Stdlib.TiledMatmul
