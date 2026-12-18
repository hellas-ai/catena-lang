import SmolLM2.Proofs.Scalars

namespace CatenaLean.Models.SmolLM2.Internal
open Stdlib
set_option maxRecDepth 8192
set_option maxHeartbeats 8000000

private theorem guard_eval (hx : s x = .u64 (BitVec.ofNat 64 i))
    (small : i < 2^64) (evaluated : bound.eval s ctx = some (.u64 limit)) :
    (guard x bound).eval s ctx = some (decide (i < limit.toNat)) := by
  simp [guard, BExpr.eval, AExpr.eval, hx, evaluated, Value.le, Nat.mod_eq_of_lt small]
  by_cases h : i < limit.toNat
  · have hn : ¬ limit.toNat ≤ i := by omega
    simp [h, hn]
  · have hn : limit.toNat ≤ i := by omega
    simp [h, hn]

/-- The existing loop rule with a credit invariant for an ordinary counted loop. -/
theorem for_rule (safe : x ≠ "arena") (type : localType x = .u64)
    (boundEval : Evaluates bound .u64)
    (fresh : x ∉ modified body)
    (outside : ∀ y, names y → y ∉ modified (forLoop x bound body))
    (bodyProof : ∀ budget names entry, (∀ y, names y → y ∉ modified body) →
      Derives scale table thread Stdlib.functions env ctx
        (Ready scale arena span (budget + SmolLM2.Internal.credits body) names entry) body
        (Ready scale arena span budget names entry) R) :
    Derives scale table thread Stdlib.functions env ctx
      (Ready scale arena span (budget + credits (forLoop x bound body)) names entry)
      (forLoop x bound body) (Ready scale arena span budget names entry) R := by
  let n : Nat := 2^64 - 1
  have small : n < 2^64 := by decide
  have notKeep : ¬ names x := by
    intro hx; exact outside x hx (by simp [modified, forLoop])
  have bodyOutside : ∀ y, names y ∨ y = x → y ∉ modified body := by
    intro y hy
    rcases hy with hy | rfl
    · intro m; exact outside y hy (by simp [modified, forLoop, m])
    · exact fresh
  have cost : credits (forLoop x bound body) = n * (SmolLM2.Internal.credits body + 1) := by
    simp only [forLoop, credits, guard, Nat.add_zero, Nat.zero_add]
    rfl
  rw [cost]
  let J : Assertion := fun s r => ∃ i, i ≤ n ∧
    s x = .u64 (BitVec.ofNat 64 i) ∧
    Ready scale arena span (budget + (n-i)*(SmolLM2.Internal.credits body+1)) names entry s r
  let P : Assertion := fun s r => ∃ i, i < n ∧
    s x = .u64 (BitVec.ofNat 64 i) ∧
    Ready scale arena span (budget + (n-(i+1))*(SmolLM2.Internal.credits body+1) + SmolLM2.Internal.credits body) names entry s r
  have evaluates : ∀ s r, J s r → ∃ result, (guard x bound).eval s ctx = some result := by
    rintro s r ⟨i, hi, hx, typed, _⟩
    obtain ⟨limit, evaluated⟩ := boundEval span s typed
    exact ⟨_, guard_eval hx (Nat.lt_of_le_of_lt hi small) (evaluated ctx)⟩
  have spend : Entails (and J (pure (fun s => (guard x bound).eval s ctx = some true)))
      (star scale (Assertion.owns (credit 1)) P) := by
    rintro s r ⟨⟨i, hi, hx, typed, own, credits, keep⟩, active⟩
    obtain ⟨limit, evaluated⟩ := boundEval span s typed
    have he := guard_eval hx (Nat.lt_of_le_of_lt hi small) (evaluated ctx)
    change (guard x bound).eval s ctx = some true at active
    rw [he] at active
    have ltLimit : i < limit.toNat := of_decide_eq_true (Option.some.inj active)
    have lt : i < n := by have := limit.isLt; dsimp [n]; omega
    have split : (n-i)*(SmolLM2.Internal.credits body+1) = (n-(i+1))*(SmolLM2.Internal.credits body+1) + SmolLM2.Internal.credits body + 1 := by
      have eq : n-i = (n-(i+1))+1 := by omega
      rw [eq, Nat.add_mul]; omega
    apply supply_credit own.valid (by omega)
    exact ⟨i, lt, hx, typed, own.credits _, by dsimp; omega, keep⟩
  have step : Derives scale table thread Stdlib.functions env ctx P
      (.seq body (.assign x (.add (.var x) (.lit 1)))) J R := by
    apply Derives.pointwise
    rintro s r ⟨i, hi, hx, typed, own, credits, keep⟩
    let remaining := budget + (n-(i+1))*(SmolLM2.Internal.credits body+1)
    have block := bodyProof remaining (fun y => names y ∨ y = x) s bodyOutside
    apply Derives.seq (Q := Ready scale arena span remaining (fun y => names y ∨ y = x) s)
    · apply block.pre
      rintro _ _ ⟨rfl, rfl⟩
      exact ⟨typed, own, credits, fun _ _ => rfl⟩
    · apply Derives.pre Derives.assign
      rintro s' r' ⟨typed', own', credits', kept⟩
      have hx' : s' x = .u64 (BitVec.ofNat 64 i) := (kept _ (Or.inr rfl)).trans hx
      refine ⟨.u64 (BitVec.ofNat 64 (i+1)), ?_, i+1, by omega, by simp,
        typed'.update_as safe type (BitVec.ofNat 64 (i+1)), own', credits', ?_⟩
      · simp [AExpr.eval, hx', Value.arithmetic, ArithmeticOp.evalUInt, BitVec.ofNat_add]
      · apply Keep.update (names := names) _ notKeep
        intro y hy; exact (kept y (Or.inl hy)).trans (keep y hy)
  apply Derives.seq (Q := J)
  · apply Derives.pre Derives.assign
    rintro s r ⟨typed, own, credits, keep⟩
    exact ⟨.u64 0, rfl, 0, Nat.zero_le _, by simp,
      typed.update_as safe type 0, own, credits, keep.update notKeep⟩
  · refine Derives.consequence (fun _ _ h => h) (Derives.loop evaluates spend step) ?_
      (fun _ _ h => h)
    rintro s r ⟨⟨i, hi, hx, typed, own, credits, keep⟩, inactive⟩
    exact ⟨typed, own, Nat.le_trans (Nat.le_add_right _ _) credits, keep⟩

end CatenaLean.Models.SmolLM2.Internal
