import Qwen3.Proofs.Words
import Qwen3.Proofs.ABI

namespace CatenaLean.Models.Qwen3.Proofs

/-- The four locals modified by validation. In particular, ABI bindings survive. -/
def ValidationKeep (entry s : State) : Prop :=
  ∀ x, x ∉ (["tokenIndex", "token", "byte", "temp"] : List Var) → s x = entry x

theorem ValidationKeep.update (h : ValidationKeep entry s)
    (inside : x ∈ (["tokenIndex", "token", "byte", "temp"] : List Var)) :
    ValidationKeep entry (s.update x value) := by
  intro y outside
  have different : y ≠ x := by intro eq; subst y; exact outside inside
  simpa [State.update, different] using h y outside

theorem ValidationKeep.word (h : ValidationKeep entry s) :
    ValidationKeep entry (wordPrefix s "token" bytes k) := by
  intro x outside
  have different : x ≠ "token" ∧ x ≠ "byte" ∧ x ≠ "temp" := by
    simp only [List.mem_cons, List.not_mem_nil, or_false, not_or] at outside
    exact ⟨outside.2.1, outside.2.2.1, outside.2.2.2⟩
  exact (wordPrefix_unchanged different.1 different.2.1 different.2.2).trans (h x outside)

/-- The validated prefix refers to immutable token bytes, not a local register. -/
def TokensValid (bytes : Nat → Nat → BitVec 8) (count : Nat) : Prop :=
  ∀ i, i < count → (wordValue (bytes i) 4).toNat < vocabularySize

def TokenInvariant (scale : PermissionScale) (entry : State) (memory : OwnedMemory)
    (bytes : Nat → Nat → BitVec 8) (n k reserve : Nat) : Assertion := fun s r =>
  s "tokenIndex" = .u64 (BitVec.ofNat 64 k) ∧ ValidationKeep entry s ∧
  r.memory = memory ∧ r.TokenFree ∧ r.Valid scale ∧ n-k+reserve ≤ r.credits ∧ TokensValid bytes k

/-- Validation either finishes with a proved bound on every decoded token, or
returns status 2. Both paths retain all input bytes and permission shares. -/
theorem validate_tokens (reserve : Nat)
    (entry : State) (memory : OwnedMemory) (bytes : Nat → Nat → BitVec 8)
    (nBound : n < 2^64) (length : entry "n" = .u64 (BitVec.ofNat 64 n))
    (returnEval : ∃ values, evalArgs entry [lit 2, v "weights", v "tokens", v "workspace", v "logits"] ctx = some values)
    (binding : env "tokens" = some (.global, tokens))
    (cells : ∀ i, i < n → ∀ b, b < 4 → ∃ share,
      memory ⟨.global, tokens, BitVec.ofNat 64 (i*4+b), 0⟩ = some ⟨bytes i b, share⟩) :
    Derives scale table thread Stdlib.functions env ctx
      (fun s r => s = entry ∧ r.memory = memory ∧ r.TokenFree ∧ r.Valid scale ∧ n+reserve ≤ r.credits)
      validateTokens
      (fun s r => ValidationKeep entry s ∧ r.memory = memory ∧ r.TokenFree ∧
        r.Valid scale ∧ TokensValid bytes n ∧ reserve ≤ r.credits)
      (fun values r => (∃ s, ValidationKeep entry s ∧
        evalArgs s [lit 2, v "weights", v "tokens", v "workspace", v "logits"] ctx = some values) ∧
        r.memory = memory ∧ r.TokenFree ∧ r.Valid scale) := by
  let ret : ReturnAssertion := fun values r => (∃ s, ValidationKeep entry s ∧
    evalArgs s [lit 2, v "weights", v "tokens", v "workspace", v "logits"] ctx = some values) ∧
    r.memory = memory ∧ r.TokenFree ∧ r.Valid scale
  let J : Assertion := fun s r => ∃ k, k ≤ n ∧ TokenInvariant scale entry memory bytes n k reserve s r
  let P : Assertion := fun s r => ∃ k, k < n ∧
    s "tokenIndex" = .u64 (BitVec.ofNat 64 k) ∧ ValidationKeep entry s ∧
    r.memory = memory ∧ r.TokenFree ∧ r.Valid scale ∧ n-(k+1)+reserve ≤ r.credits ∧ TokensValid bytes k
  have guard (s : State) (k : Nat) (kBound : k ≤ n)
      (index : s "tokenIndex" = .u64 (BitVec.ofNat 64 k)) (keep : ValidationKeep entry s) :
      (lt (v "tokenIndex") (v "n")).eval s ctx = some (decide (k < n)) := by
    have hn := (keep "n" (by decide)).trans length
    have hk : k < 2^64 := Nat.lt_of_le_of_lt kBound nBound
    simp [lt, v, BExpr.eval, AExpr.eval, index, hn, Value.localValue, Value.le,
      Nat.mod_eq_of_lt hk, Nat.mod_eq_of_lt nBound, ← Nat.not_le]
  apply Derives.seq (Q := J)
  · apply Derives.pre Derives.assign
    rintro s r ⟨rfl, mem, free, valid, credit⟩
    refine ⟨.u64 0, rfl, 0, Nat.zero_le _, ?_⟩
    exact ⟨by simp, (ValidationKeep.update (fun _ _ => rfl) (by simp)),
      mem, free, valid, by simpa using credit, fun i h => by omega⟩
  · apply Derives.consequence (P' := J)
      (Q' := and J (pure (fun s => (lt (v "tokenIndex") (v "n")).eval s ctx = some false)))
      (R' := fun values r => (∃ s, ValidationKeep entry s ∧
        evalArgs s [lit 2, v "weights", v "tokens", v "workspace", v "logits"] ctx = some values) ∧
        r.memory = memory ∧ r.TokenFree ∧ r.Valid scale)
    · intro _ _ h; exact h
    · apply Derives.loop (P := P)
      · rintro s r ⟨k, bound, index, keep, _⟩
        exact ⟨_, guard s k bound index keep⟩
      · rintro s r ⟨⟨k, bound, index, keep, mem, free, valid, credit, checked⟩, passed⟩
        change (lt (v "tokenIndex") (v "n")).eval s ctx = some true at passed
        rw [guard s k bound index keep] at passed
        have inside := of_decide_eq_true (Option.some.inj passed)
        apply supply_credit valid (by omega)
        exact ⟨k, inside, index, keep, mem, free, Resource.valid_credits valid _, by change n-(k+1)+reserve ≤ r.credits-1; omega, checked⟩
      · apply Derives.pointwise
        rintro s r ⟨k, inside, index, keep, mem, free, valid, credit, checked⟩
        let loaded := wordPrefix s "token" (bytes k) 4
        have loadedKeep : ValidationKeep entry loaded := keep.word
        have loadedIndex : loaded "tokenIndex" = .u64 (BitVec.ofNat 64 k) :=
          (wordPrefix_unchanged (by decide) (by decide) (by decide)).trans index
        have load : Derives scale table thread Stdlib.functions env ctx
            (fun s' r' => s' = s ∧ r' = r) (loadWord "token" (tensor "tokens") (v "tokenIndex"))
            (fun s' r' => s' = loaded ∧ r' = r) ret := by
          apply load_word valid (by decide) (by decide)
            (addresses := fun b => ⟨.global, tokens, BitVec.ofNat 64 (k*4+b), 0⟩)
          · intro b hb
            simpa [mem] using cells k inside b hb
          · intro s' agrees b _
            simpa only [Nat.zero_add] using
              (address_eval (base := 0) (i := k) (s := s') (ctx := ctx)
                (tensor "tokens") (v "tokenIndex") b rfl
                (by simp [v, AExpr.eval, agrees "tokenIndex" (by decide) (by decide) (by decide),
                  index, Value.localValue]) binding)
        let after : Assertion := fun s' r' => s' = loaded ∧ r' = r ∧
          (wordValue (bytes k) 4).toNat < vocabularySize
        apply Derives.seq (Q := after)
        · apply Derives.seq load
          apply Derives.seq (Q := after)
          · apply Derives.branch
            · rintro s' r' ⟨rfl, rfl⟩
              exact ⟨!(decide (vocabularySize ≤ (wordValue (bytes k) 4).toNat)),
                by simp [lt, v, lit, BExpr.eval, AExpr.eval, loaded,
                  wordPrefix_value, Value.localValue, Value.le, vocabularySize]; rfl⟩
            · apply Derives.pre Derives.skip
              rintro s' r' ⟨⟨rfl, rfl⟩, passed⟩
              refine ⟨rfl, rfl, ?_⟩
              simpa [pure, lt, v, lit, BExpr.eval, AExpr.eval, loaded,
                wordPrefix_value, Value.localValue, Value.le, vocabularySize] using passed
            · apply Derives.pre Derives.ret
              rintro s' r' ⟨⟨rfl, rfl⟩, _⟩
              -- Each ABI descriptor is a local value; evaluation is preserved by Keep.
              obtain ⟨values, evaluated⟩ := returnEval
              have evaluated : evalArgs loaded [lit 2, v "weights", v "tokens", v "workspace", v "logits"] ctx = some values := by
                simpa only [evalArgs, lit, v, AExpr.eval,
                  loadedKeep "weights" (by decide), loadedKeep "tokens" (by decide),
                  loadedKeep "workspace" (by decide), loadedKeep "logits" (by decide)] using evaluated
              exact ⟨values, evaluated, ⟨loaded, loadedKeep, evaluated⟩, mem, free, valid⟩
          · exact Derives.skip
        · apply Derives.pre Derives.assign
          rintro s' r' ⟨rfl, rfl, accepted⟩
          refine ⟨.u64 (BitVec.ofNat 64 (k+1)), ?_, k+1, by omega, ?_⟩
          · simp [v, lit, AExpr.eval, loadedIndex, Value.localValue,
              Value.arithmetic, ArithmeticOp.evalUInt, BitVec.ofNat_add]
          · refine ⟨by simp, loadedKeep.update (by simp), mem, free, valid, credit, ?_⟩
            intro i hi
            by_cases eq : i = k
            · subst i; exact accepted
            · exact checked i (by omega)
    · rintro s r ⟨⟨k, bound, index, keep, mem, free, valid, credit, checked⟩, stopped⟩
      change (lt (v "tokenIndex") (v "n")).eval s ctx = some false at stopped
      rw [guard s k bound index keep] at stopped
      have eq : k = n := by simp at stopped; omega
      subst k
      exact ⟨keep, mem, free, valid, checked, by simpa using credit⟩
    · intro _ _ h; exact h

end CatenaLean.Models.Qwen3.Proofs
