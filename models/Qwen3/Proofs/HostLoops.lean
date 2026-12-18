import Qwen3.Proofs.Kernel
import CatenaLean.Logic.Host

namespace CatenaLean.Models.Qwen3.Proofs

theorem command_pre (proof : CommandDerives scale fs env ctx P' c Q R)
    (pre : Entails P P') : CommandDerives scale fs env ctx P c Q R :=
  .consequence pre proof (fun _ _ h => h) (fun _ _ h => h)

/-- A counted loop may change its barrier protocol at each iteration. The body
must return the next invariant after incrementing the counter; one credit is
consumed for the actual `whileDo` step. -/
theorem host_counted_loop
    (countBound : count < 2^64) (I : Nat → Assertion) (P : Nat → Assertion)
    (counter : ∀ k s r, k ≤ count → I k s r → s x = .u64 (BitVec.ofNat 64 k))
    (limit : ∀ k s r, k ≤ count → I k s r → bound.eval s ctx = some (.u64 (BitVec.ofNat 64 count)))
    (valid : ∀ k s r, k < count → I k s r → r.Valid scale)
    (budget : ∀ k s r, k < count → I k s r → 0 < r.credits)
    (spend : ∀ k s r, k < count → I k s r → P k s {r with credits := r.credits-1})
    (bodyProof : ∀ k, k < count → CommandDerives scale Stdlib.functions env ctx (P k) body
      (fun s r => s x = .u64 (BitVec.ofNat 64 k) ∧
        I (k+1) (s.update x (.u64 (BitVec.ofNat 64 (k+1)))) r) R) :
    CommandDerives scale Stdlib.functions env ctx
      (fun s r => I 0 (s.update x (.u64 0)) r)
      (forLoop x bound body) (I count) R := by
  let J : Assertion := fun s r => ∃ k, k ≤ count ∧ I k s r
  let B : Assertion := fun s r => ∃ k, k < count ∧ P k s r
  have guard (k : Nat) (s : State) (r : Resource) (bounded : k ≤ count) (held : I k s r) :
      (lt (v x) bound).eval s ctx = some (decide (k < count)) := by
    have small : k < 2^64 := Nat.lt_of_le_of_lt bounded countBound
    simp only [lt, BExpr.eval, limit k s r bounded held]
    simp [v, AExpr.eval, counter k s r bounded held, Value.localValue, Value.le,
      Nat.mod_eq_of_lt small, Nat.mod_eq_of_lt countBound, ← Nat.not_le]
  apply CommandDerives.seq (Q := J)
  · apply command_pre (.sequential (c := .assign x _) trivial Derives.assign)
    intro s r held
    exact ⟨.u64 0, rfl, 0, Nat.zero_le _, held⟩
  · refine CommandDerives.consequence (fun _ _ h => h) (CommandDerives.loop (P := B) ?_ ?_ ?_) ?_ (fun _ _ h => h)
    · rintro s r ⟨k, bounded, held⟩
      exact ⟨_, guard k s r bounded held⟩
    · rintro s r ⟨⟨k, bounded, held⟩, active⟩
      change (lt (v x) bound).eval s ctx = some true at active
      rw [guard k s r bounded held] at active
      have inside := of_decide_eq_true (Option.some.inj active)
      exact supply_credit (valid k s r inside held) (budget k s r inside held)
        ⟨k, inside, spend k s r inside held⟩
    · apply CommandDerives.pointwise
      rintro s r ⟨k, inside, held⟩
      apply CommandDerives.seq ((command_pre (bodyProof k inside)) (by
        rintro s' r' ⟨rfl, rfl⟩; exact held))
      apply command_pre (.sequential (c := .assign x _) trivial Derives.assign)
      rintro s' r' ⟨index, next⟩
      refine ⟨.u64 (BitVec.ofNat 64 (k+1)), ?_, k+1, by omega, next⟩
      simp [v, lit, AExpr.eval, index, Value.localValue,
        Value.arithmetic, ArithmeticOp.evalUInt, BitVec.ofNat_add]
    · rintro s r ⟨⟨k, bounded, held⟩, stopped⟩
      change (lt (v x) bound).eval s ctx = some false at stopped
      rw [guard k s r bounded held] at stopped
      have eq : k = count := by simp at stopped; omega
      subst k
      exact held

end CatenaLean.Models.Qwen3.Proofs
