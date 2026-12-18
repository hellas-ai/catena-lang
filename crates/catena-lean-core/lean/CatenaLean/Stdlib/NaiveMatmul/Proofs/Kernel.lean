import CatenaLean.Stdlib.NaiveMatmul.Proofs.Loop
import CatenaLean.Stdlib.TiledMatmul.Proofs.Launch

namespace CatenaLean.Stdlib.NaiveMatmul
open TiledMatmul
set_option linter.unusedSimpArgs false
set_option maxRecDepth 4096
set_option maxHeartbeats 1000000

/-- The kernel returns its entire permission footprint; output bytes may change. -/
def KernelFinished (key : ThreadKey) (shares : Address → Nat) : ReturnAssertion := fun vs r =>
  vs = [] ∧ OwnedMemory.HasShares shares r.memory ∧ r.sync key = some []

theorem kernel_derivation (dimensions : ValidDimensions m n k tile)
    (block : Fin (launchGrid m n tile).blockCount) (tid : Fin (tile * tile))
    (bindA : env "a" = some (.global, a)) (bindB : env "b" = some (.global, b))
    (bindC : env "c" = some (.global, c))
    (mEq : state "m" = .u64 (BitVec.ofNat 64 m))
    (tileEq : state "tile" = .u64 (BitVec.ofNat 64 tile))
    (nEq : state "n" = .u64 (BitVec.ofNat 64 n))
    (kEq : state "k" = .u64 (BitVec.ofNat 64 k))
    (valid : owned.Valid scale) (credits : owned.credits = k)
    (tokens : owned.sync ⟨block.val, tid.val⟩ = some [])
    (shape : OwnedMemory.HasShares shares owned.memory)
    (readA : ∀ i, i < m*k → ∃ cell, owned.memory ⟨.global, a, BitVec.ofNat 64 i, 0⟩ = some cell)
    (readB : ∀ i, i < k*n → ∃ cell, owned.memory ⟨.global, b, BitVec.ofNat 64 i, 0⟩ = some cell)
    (writeC : outputRow n tile block.val tid.val < m → outputCol n tile block.val tid.val < n →
      shares (outputAddress c n tile ⟨block.val, tid.val⟩) = scale.denominator) :
    Derives scale (fun _ => False) ⟨block.val, tid.val⟩ fs env
      (some ⟨launchGrid m n tile, ⟨block, tid⟩⟩)
      (fun s r => s = state ∧ r = owned) kernelBody (fun _ _ => False)
      (KernelFinished ⟨block.val, tid.val⟩ shares) := by
  let entry := initialized state n tile block.val tid.val
  let row := outputRow n tile block.val tid.val
  let col := outputCol n tile block.val tid.val
  let ctx : Option ThreadContext := some ⟨launchGrid m n tile, ⟨block, tid⟩⟩
  let done := {owned with credits := 0}
  let Q : Assertion := fun _ r => OwnedMemory.HasShares shares r.memory ∧ r.sync ⟨block.val, tid.val⟩ = some []
  have em : entry "m" = .u64 (BitVec.ofNat 64 m) := by simpa [entry, initialized] using mEq
  have en : entry "n" = .u64 (BitVec.ofNat 64 n) := by simpa [entry, initialized] using nEq
  have ek : entry "k" = .u64 (BitVec.ofNat 64 k) := by simpa [entry, initialized] using kEq
  have er : entry "row" = .u64 (BitVec.ofNat 64 row) := by simp [entry, initialized, row]
  have ec : entry "col" = .u64 (BitVec.ofNat 64 col) := by simp [entry, initialized, col]
  have kb : k < 2^64 := by have := dimensions.reductionRoundBound; omega
  have mb : m < 2^64 := by have := dimensions.rowsRoundBound; omega
  have nb : n < 2^64 := by have := dimensions.colsRoundBound; omega
  have rb : row < 2^64 := Nat.lt_trans (output_bounds dimensions block tid).1 dimensions.rowsPaddedBound
  have cb : col < 2^64 := Nat.lt_trans (output_bounds dimensions block tid).2 dimensions.colsPaddedBound
  have guardValue (s : State) (held : InnerState entry 0 s) :
      storeGuard.eval s ctx = some (decide (row < m ∧ col < n)) := by
    apply and_eval
    · apply less_eval _ _ rb mb
      · exact congrArg Value.localValue ((held.2.2 "row" (by decide)).trans er)
      · exact congrArg Value.localValue ((held.2.2 "m" (by decide)).trans em)
    · apply less_eval _ _ cb nb
      · exact congrArg Value.localValue ((held.2.2 "col" (by decide)).trans ec)
      · exact congrArg Value.localValue ((held.2.2 "n" (by decide)).trans en)
  have computeProof (active : row < m ∧ col < n) :
      Derives scale (fun _ => False) ⟨block.val, tid.val⟩ fs env ctx
        (fun s r => InnerState entry 0 s ∧ r = owned) compute Q
        (KernelFinished ⟨block.val, tid.val⟩ shares) := by
    have reads : InnerReads entry k env ctx done.memory := by
      intro s i held hi
      have sr := (held.2.2 "row" (by decide)).trans er
      have sc := (held.2.2 "col" (by decide)).trans ec
      have sk := (held.2.2 "k" (by decide)).trans ek
      have sn := (held.2.2 "n" (by decide)).trans en
      obtain ⟨av, ha⟩ := readA (row*k+i) (flatten_bound active.1 hi)
      obtain ⟨bv, hb⟩ := readB (i*n+col) (flatten_bound hi active.2)
      constructor
      · refine ⟨_, av, ?_, ha⟩
        change (Location.mk "a" (.add (.mul (.var "row") (.var "k")) (.var "i"))).eval env s ctx = _
        simp [Location.eval, bindA, AExpr.eval, sr, sk, held.1, Value.localValue,
          Value.arithmetic, ArithmeticOp.evalUInt, ← BitVec.ofNat_add, ← BitVec.ofNat_mul]
      · refine ⟨_, bv, ?_, hb⟩
        change (Location.mk "b" (.add (.mul (.var "i") (.var "n")) (.var "col"))).eval env s ctx = _
        simp [Location.eval, bindB, AExpr.eval, sc, sn, held.1, Value.localValue,
          Value.arithmetic, ArithmeticOp.evalUInt, ← BitVec.ofNat_add, ← BitVec.ofNat_mul]
    change Derives _ _ _ _ _ _ _ (.seq accumulate (.write output (.var "acc"))) _ _
    apply Derives.seq (Q := fun s r => InnerState entry k s ∧ r = done)
    · apply Derives.pre (accumulate_derivation (owned := done) (Resource.valid_credits valid 0) reads ek kb)
      rintro s r ⟨held, rfl⟩
      exact ⟨held, by simp [done, ← credits]⟩
    · apply Derives.write_preserving
      rintro s r ⟨held, rfl⟩
      have full := writeC active.1 active.2
      obtain ⟨old, found⟩ := shape.writable full
      obtain ⟨acc, accEq⟩ := held.2.1
      refine ⟨Resource.valid_credits valid 0, _, old, acc, ?_, ?_, found, shape.write full, ?_⟩
      · have sr := (held.2.2 "row" (by decide)).trans er
        have sc := (held.2.2 "col" (by decide)).trans ec
        have sn := (held.2.2 "n" (by decide)).trans en
        change (Location.mk "c" (.add (.mul (.var "row") (.var "n")) (.var "col"))).eval env s ctx = _
        simp [Location.eval, bindC, AExpr.eval, sr, sc, sn, Value.localValue,
          Value.arithmetic, ArithmeticOp.evalUInt, ← BitVec.ofNat_add, ← BitVec.ofNat_mul,
          outputAddress, row, col]
      · simp [AExpr.eval, accEq, Value.localValue]
      · exact tokens
  change Derives _ _ _ _ _ _ _ (.seq setupRegisters (.seq _ (.ret []))) _ _
  apply Derives.seq (initialize_derivation dimensions block tid tileEq nEq)
  apply Derives.seq (Q := Q)
  · apply Derives.pre (P' := fun s r => InnerState entry 0 s ∧ r = owned)
    · change Derives _ _ _ _ _ _ _ (.ifThenElse storeGuard compute .skip) _ _
      apply Derives.branch (fun s r h => ⟨_, guardValue s h.1⟩)
      · apply Derives.pointwise
        rintro s r ⟨⟨held, rfl⟩, guard⟩
        change storeGuard.eval s ctx = some true at guard
        rw [guardValue s held] at guard
        exact Derives.pre (computeProof (of_decide_eq_true (Option.some.inj guard)))
          (by rintro _ _ ⟨rfl, rfl⟩; exact ⟨held, rfl⟩)
      · apply Derives.pre Derives.skip
        rintro s r ⟨⟨_, rfl⟩, _⟩
        exact ⟨shape, tokens⟩
    · rintro s r ⟨rfl, rfl⟩
      exact ⟨by refine ⟨?_, ⟨0, ?_⟩, fun _ _ => rfl⟩ <;> simp [entry, initialized], rfl⟩
  · apply Derives.pre Derives.ret
    rintro s r ⟨shape, tokens⟩
    exact ⟨[], rfl, rfl, shape, tokens⟩

end CatenaLean.Stdlib.NaiveMatmul
