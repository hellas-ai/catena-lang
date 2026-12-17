import CatenaLean.Stdlib.NaiveMatmul.Proofs.Initialization

namespace CatenaLean.Stdlib.NaiveMatmul
open TiledMatmul
set_option linter.unusedSimpArgs false

/-- The inner loop changes only its counter, accumulator, and two read temporaries. -/
def InnerState (entry : State) (i : Nat) (s : State) : Prop :=
  s "i" = .u64 (BitVec.ofNat 64 i) ∧
  (∃ acc, s "acc" = .u8 acc) ∧
  ∀ name, name ∉ ["i", "acc", "av", "bv"] → s name = entry name

private theorem InnerState.scratch (held : InnerState entry i s)
    (temporary : name = "av" ∨ name = "bv") :
    InnerState entry i (s.update name value) := by
  rcases temporary with rfl | rfl <;>
    refine ⟨by simpa using held.1, ?_, ?_⟩
  · obtain ⟨a, h⟩ := held.2.1; exact ⟨a, by simpa using h⟩
  · intro x outside
    have neq : x ≠ "av" := by simp_all
    simpa [State.update, neq] using held.2.2 x outside
  · obtain ⟨a, h⟩ := held.2.1; exact ⟨a, by simpa using h⟩
  · intro x outside
    have neq : x ≠ "bv" := by simp_all
    simpa [State.update, neq] using held.2.2 x outside

/-- Address availability for all inner-loop iterations; byte values are unrestricted. -/
def InnerReads (entry : State) (k : Nat) (env : MemoryEnv)
    (ctx : Option ThreadContext) (memory : OwnedMemory) : Prop :=
  ∀ s i, InnerState entry i s → i < k →
    (∃ address cell, inputLeft.eval env s ctx = some address ∧ memory address = some cell) ∧
    (∃ address cell, inputRight.eval env s ctx = some address ∧ memory address = some cell)

/-- One iteration reads two global bytes and preserves all permissions and tokens. -/
theorem accumulateBody_derivation {owned : Resource} {state : State}
    (valid : owned.Valid scale) (held : InnerState entry i state)
    (reads : InnerReads entry k env ctx owned.memory) (iteration : i < k) :
    Derives scale table thread fs env ctx
      (fun s r => s = state ∧ r = owned) accumulateBody
      (fun s r => InnerState entry (i + 1) s ∧ r = owned) R := by
  obtain ⟨a, av, leftEval, leftCell⟩ := (reads state i held iteration).1
  let s1 := state.update "av" (.u8 av.value)
  have held1 : InnerState entry i s1 := held.scratch (.inl rfl)
  obtain ⟨b, bv, rightEval, rightCell⟩ := (reads s1 i held1 iteration).2
  let s2 := s1.update "bv" (.u8 bv.value)
  have held2 : InnerState entry i s2 := held1.scratch (.inr rfl)
  obtain ⟨acc, accEq⟩ := held.2.1
  let nextAcc := acc + av.value * bv.value
  let s3 := s2.update "acc" (.u8 nextAcc)
  let s4 := s3.update "i" (.u64 (BitVec.ofNat 64 (i + 1)))
  change Derives _ _ _ _ _ _ _ (.seq (.read "av" inputLeft)
    (.seq (.read "bv" inputRight) (.seq (.assign "acc" _) (.assign "i" _)))) _ _
  apply Derives.seq (Q := fun s r => s = s1 ∧ r = owned)
    (Derives.read_owned valid leftCell leftEval)
  apply Derives.seq (Q := fun s r => s = s2 ∧ r = owned)
    (Derives.read_owned valid rightCell rightEval)
  apply Derives.seq (Q := fun s r => s = s3 ∧ r = owned)
  · apply Derives.pre Derives.assign
    rintro s r ⟨rfl, rfl⟩
    refine ⟨.u8 nextAcc, ?_, rfl, rfl⟩
    change AExpr.eval s2 (.add (.var "acc") (.mul (.var "av") (.var "bv"))) ctx = _
    simp [AExpr.eval, s2, s1, State.update, accEq, Value.localValue,
      Value.arithmetic, ArithmeticOp.evalUInt, nextAcc]
  · apply Derives.pre Derives.assign
    rintro s r ⟨rfl, rfl⟩
    refine ⟨.u64 (BitVec.ofNat 64 (i + 1)), ?_, ?_, rfl⟩
    · change AExpr.eval s3 (.add (.var "i") (.lit 1)) ctx = _
      simp [AExpr.eval, s3, s2, s1, State.update, held.1, Value.localValue,
        Value.arithmetic, ArithmeticOp.evalUInt, BitVec.ofNat_add]
    · refine ⟨by simp, ⟨nextAcc, by simp [s3]⟩, ?_⟩
      intro x outside
      have ni : x ≠ "i" := by simp_all
      have na : x ≠ "acc" := by simp_all
      simpa [s3, State.update, ni, na] using held2.2.2 x outside

private theorem inner_guard (held : InnerState entry i s) (bound : i ≤ k)
    (kEq : entry "k" = .u64 (BitVec.ofNat 64 k)) (kBound : k < 2^64) :
    BExpr.eval s (.not (.le (.var "k") (.var "i"))) ctx = some (decide (i < k)) := by
  have kState := held.2.2 "k" (by decide)
  have iBound : i < 2^64 := Nat.lt_of_le_of_lt bound kBound
  simp [BExpr.eval, AExpr.eval, held.1, kState, kEq, Value.localValue,
    Value.le, Nat.mod_eq_of_lt kBound, Nat.mod_eq_of_lt iBound]
  by_cases h : i < k
  · have h' : ¬ k ≤ i := by omega
    simp [h, h']
  · have h' : k ≤ i := by omega
    simp [h, h']

/-- The complete inner loop terminates and preserves memory and protocol tokens. -/
theorem accumulate_derivation {owned : Resource}
    (valid : owned.Valid scale) (reads : InnerReads entry k env ctx owned.memory)
    (kEq : entry "k" = .u64 (BitVec.ofNat 64 k)) (kBound : k < 2^64) :
    Derives scale table thread fs env ctx
      (fun s r => InnerState entry 0 s ∧ r = {owned with credits := owned.credits + k})
      accumulate (fun s r => InnerState entry k s ∧ r = owned) R := by
  let J : Assertion := fun s r => ∃ i, i ≤ k ∧ InnerState entry i s ∧
    r = {owned with credits := owned.credits + (k - i)}
  let P : Assertion := fun s r => ∃ i, i < k ∧ InnerState entry i s ∧
    r = {owned with credits := owned.credits + (k - (i + 1))}
  have evaluates : ∀ s r, J s r → ∃ result,
      BExpr.eval s (.not (.le (.var "k") (.var "i"))) ctx = some result := by
    rintro s r ⟨i, bound, held, _⟩
    exact ⟨_, inner_guard held bound kEq kBound⟩
  have budget : Entails (and J (pure (fun s =>
      BExpr.eval s (.not (.le (.var "k") (.var "i"))) ctx = some true)))
      (star scale (Assertion.owns (credit 1)) P) := by
    rintro s r ⟨⟨i, bound, held, rfl⟩, active⟩
    have guard := inner_guard (ctx := ctx) held bound kEq kBound
    dsimp only [pure] at active
    rw [guard] at active
    have iteration : i < k := of_decide_eq_true (Option.some.inj active)
    apply supply_credit (Resource.valid_credits valid _) (by dsimp; omega)
    refine ⟨i, iteration, held, ?_⟩
    congr 1
    dsimp
    omega
  have body : Derives scale table thread fs env ctx P accumulateBody J R := by
    apply Derives.pointwise
    rintro s r ⟨i, iteration, held, rfl⟩
    have step := accumulateBody_derivation (table := table) (thread := thread) (fs := fs)
      (R := R) (Resource.valid_credits valid (owned.credits + (k - (i + 1)))) held reads iteration
    refine Derives.consequence (fun _ _ h => h) step ?_ (fun _ _ h => h)
    rintro s r ⟨next, rfl⟩
    exact ⟨i + 1, by omega, next, rfl⟩
  change Derives _ _ _ _ _ _ _ (.whileDo (.not (.le (.var "k") (.var "i"))) accumulateBody) _ _
  refine Derives.consequence ?_ (Derives.loop evaluates budget body) ?_ (fun _ _ h => h)
  · rintro s r ⟨held, rfl⟩
    exact ⟨0, Nat.zero_le _, held, rfl⟩
  · rintro s r ⟨⟨i, bound, held, rfl⟩, inactive⟩
    have guard := inner_guard (ctx := ctx) held bound kEq kBound
    dsimp only [pure] at inactive
    rw [guard] at inactive
    have finish : ¬ i < k := of_decide_eq_false (Option.some.inj inactive)
    have equal : i = k := by omega
    subst i
    exact ⟨held, by simp⟩


end CatenaLean.Stdlib.NaiveMatmul
