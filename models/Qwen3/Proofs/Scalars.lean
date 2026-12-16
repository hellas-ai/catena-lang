import Qwen3.Proofs.Resources

namespace CatenaLean.Models.Qwen3.Internal
open Stdlib

/-- The state invariant uses the same ordinary local types as the function. -/
def localType (x : Var) : ValueType :=
  if x = "byte" then .u8 else if x ∈ floatLocals then .f32 else .u64

def scalarNames : List Var := "byte" :: floatLocals ++ wordLocals

structure Typed (span : Nat) (s : State) : Prop where
  locals : ∀ x, x ∈ scalarNames → ∃ value : (localType x).Denote,
    s x = Value.ofTyped (localType x) value
  buffer : ∃ b, s "arena" = .buffer b ∧ b.byteLength = span

theorem Typed.update (h : Typed span s) (safe : x ≠ "arena") (value : (localType x).Denote) :
    Typed span (s.update x (Value.ofTyped (localType x) value)) := by
  refine ⟨?_, ?_⟩
  · intro y member
    by_cases eq : y = x
    · subst y; exact ⟨value, by simp⟩
    · simpa [State.update, eq] using h.locals y member
  · simpa [State.update, Ne.symm safe] using h.buffer

theorem Typed.update_as (h : Typed span s) (safe : x ≠ "arena")
    (eq : localType x = ty) (value : ty.Denote) :
    Typed span (s.update x (Value.ofTyped ty value)) := by
  cases eq
  exact h.update safe value

/-- Total, correctly typed evaluation of an existing Catena expression. -/
def Evaluates (e : AExpr) (ty : ValueType) : Prop :=
  ∀ span s, Typed span s → ∃ value : ty.Denote, ∀ ctx, e.eval s ctx = some (Value.ofTyped ty value)

theorem eval_var (known : x ∈ scalarNames) (eq : localType x = ty)
    (scalar : ∀ value : ty.Denote, (Value.ofTyped ty value).localValue = some (Value.ofTyped ty value)) :
    Evaluates (.var x) ty := by
  intro span s typed
  have found := typed.locals x known
  rw [eq] at found
  obtain ⟨value, h⟩ := found
  exact ⟨value, fun ctx => by simpa only [AExpr.eval, h] using scalar value⟩

theorem eval_word (value : BitVec 64) : Evaluates (.lit (.u64 value)) .u64 :=
  fun _ _ _ => ⟨value, fun _ => rfl⟩
theorem eval_float (value : F32) : Evaluates (.lit (.f32 value)) .f32 :=
  fun _ _ _ => ⟨value, fun _ => rfl⟩
theorem eval_byte (value : BitVec 8) : Evaluates (.lit (.u8 value)) .u8 :=
  fun _ _ _ => ⟨value, fun _ => rfl⟩

theorem eval_add_u64 (ha : Evaluates a .u64) (hb : Evaluates b .u64) :
    Evaluates (.add a b) .u64 := by
  intro span s typed
  obtain ⟨av, ha⟩ := ha span s typed
  obtain ⟨bv, hb⟩ := hb span s typed
  refine ⟨av + bv, ?_⟩
  intro ctx
  simp [AExpr.eval, ha, hb, Value.ofTyped, Value.arithmetic, ArithmeticOp.evalUInt, ArithmeticOp.evalF32]

theorem eval_sub_u64 (ha : Evaluates a .u64) (hb : Evaluates b .u64) :
    Evaluates (.sub a b) .u64 := by
  intro span s typed
  obtain ⟨av, ha⟩ := ha span s typed
  obtain ⟨bv, hb⟩ := hb span s typed
  refine ⟨av - bv, ?_⟩
  intro ctx
  simp [AExpr.eval, ha, hb, Value.ofTyped, Value.arithmetic, ArithmeticOp.evalUInt, ArithmeticOp.evalF32]

theorem eval_mul_u64 (ha : Evaluates a .u64) (hb : Evaluates b .u64) :
    Evaluates (.mul a b) .u64 := by
  intro span s typed
  obtain ⟨av, ha⟩ := ha span s typed
  obtain ⟨bv, hb⟩ := hb span s typed
  refine ⟨av * bv, ?_⟩
  intro ctx
  simp [AExpr.eval, ha, hb, Value.ofTyped, Value.arithmetic, ArithmeticOp.evalUInt, ArithmeticOp.evalF32]

theorem eval_add_f32 (ha : Evaluates a .f32) (hb : Evaluates b .f32) :
    Evaluates (.add a b) .f32 := by
  intro span s typed
  obtain ⟨av, ha⟩ := ha span s typed
  obtain ⟨bv, hb⟩ := hb span s typed
  refine ⟨av.map₂ (· + ·) bv, ?_⟩
  intro ctx
  simp [AExpr.eval, ha, hb, Value.ofTyped, Value.arithmetic, ArithmeticOp.evalUInt, ArithmeticOp.evalF32]

theorem eval_sub_f32 (ha : Evaluates a .f32) (hb : Evaluates b .f32) :
    Evaluates (.sub a b) .f32 := by
  intro span s typed
  obtain ⟨av, ha⟩ := ha span s typed
  obtain ⟨bv, hb⟩ := hb span s typed
  refine ⟨av.map₂ (· - ·) bv, ?_⟩
  intro ctx
  simp [AExpr.eval, ha, hb, Value.ofTyped, Value.arithmetic, ArithmeticOp.evalUInt, ArithmeticOp.evalF32]

theorem eval_mul_f32 (ha : Evaluates a .f32) (hb : Evaluates b .f32) :
    Evaluates (.mul a b) .f32 := by
  intro span s typed
  obtain ⟨av, ha⟩ := ha span s typed
  obtain ⟨bv, hb⟩ := hb span s typed
  refine ⟨av.map₂ (· * ·) bv, ?_⟩
  intro ctx
  simp [AExpr.eval, ha, hb, Value.ofTyped, Value.arithmetic, ArithmeticOp.evalUInt, ArithmeticOp.evalF32]

theorem eval_div_f32 (ha : Evaluates a .f32) (hb : Evaluates b .f32) :
    Evaluates (.div a b) .f32 := by
  intro span s typed
  obtain ⟨av, ha⟩ := ha span s typed
  obtain ⟨bv, hb⟩ := hb span s typed
  refine ⟨av.map₂ (· / ·) bv, ?_⟩
  intro ctx
  simp [AExpr.eval, ha, hb, Value.ofTyped, Value.arithmetic, ArithmeticOp.evalUInt, ArithmeticOp.evalF32]

theorem eval_div_word (ha : Evaluates a .u64) (nonzero : n ≠ 0#64) :
    Evaluates (.div a (.lit (.u64 n))) .u64 := by
  intro span s typed
  obtain ⟨av, ha⟩ := ha span s typed
  refine ⟨av / n, ?_⟩
  intro ctx
  simp [AExpr.eval, ha, Value.ofTyped, Value.arithmetic, ArithmeticOp.evalUInt, nonzero]

theorem eval_mod_word (ha : Evaluates a .u64) (nonzero : n ≠ 0#64) :
    Evaluates (.mod a (.lit (.u64 n))) .u64 := by
  intro span s typed
  obtain ⟨av, ha⟩ := ha span s typed
  refine ⟨av % n, ?_⟩
  intro ctx
  simp [AExpr.eval, ha, Value.ofTyped, Value.arithmetic, ArithmeticOp.evalUInt, nonzero]

syntax "qwen_eval_expr" : tactic
macro_rules
  | `(tactic| qwen_eval_expr) => `(tactic|
  first
  | assumption
  | exact eval_word _
  | exact eval_float _
  | exact eval_byte _
  | exact eval_var (by decide) rfl (fun _ => rfl)
  | apply eval_add_u64 <;> qwen_eval_expr
  | apply eval_sub_u64 <;> qwen_eval_expr
  | apply eval_mul_u64 <;> qwen_eval_expr
  | apply eval_add_f32 <;> qwen_eval_expr
  | apply eval_sub_f32 <;> qwen_eval_expr
  | apply eval_mul_f32 <;> qwen_eval_expr
  | apply eval_div_f32 <;> qwen_eval_expr
  | apply eval_div_word; qwen_eval_expr; decide
  | apply eval_mod_word; qwen_eval_expr; decide
  | (unfold runtimeLayout; dsimp only; qwen_eval_expr))

def Keep (names : Var → Prop) (entry s : State) : Prop := ∀ x, names x → s x = entry x

def Ready (scale : PermissionScale) (arena : MemRef) (span budget : Nat)
    (names : Var → Prop) (entry : State) : Assertion :=
  fun s r => Typed span s ∧ Own scale arena span r ∧ budget ≤ r.credits ∧ Keep names entry s

theorem Keep.update (h : Keep names entry s) (outside : ¬ names x) :
    Keep names entry (s.update x value) := by
  intro y hy
  have neq : y ≠ x := by intro eq; subst y; exact outside hy
  simpa [State.update, neq] using h y hy

theorem assign_rule (safe : x ≠ "arena") (evaluates : Evaluates a (localType x))
    (outside : ∀ y, names y → y ∉ modified (.assign x a)) :
    Derives scale table thread Stdlib.functions env ctx
      (Ready scale arena span (budget + credits (.assign x a)) names entry) (.assign x a)
      (Ready scale arena span budget names entry) R := by
  apply Derives.pre Derives.assign
  rintro s r ⟨typed, own, credit, keep⟩
  obtain ⟨value, hv⟩ := evaluates span s typed
  exact ⟨_, hv ctx, typed.update safe value, own, credit,
    keep.update (by intro h; exact outside x h (by simp [modified]))⟩

theorem seq_rule (outside : ∀ x, names x → x ∉ modified (.seq a b))
    (first : (∀ x, names x → x ∉ modified a) →
      Derives scale table thread Stdlib.functions env ctx
        (Ready scale arena span (budget + credits b + credits a) names entry) a
        (Ready scale arena span (budget + credits b) names entry) R)
    (second : (∀ x, names x → x ∉ modified b) →
      Derives scale table thread Stdlib.functions env ctx
        (Ready scale arena span (budget + credits b) names entry) b
        (Ready scale arena span budget names entry) R) :
    Derives scale table thread Stdlib.functions env ctx
      (Ready scale arena span (budget + credits (.seq a b)) names entry) (.seq a b)
      (Ready scale arena span budget names entry) R := by
  have oa : ∀ x, names x → x ∉ modified a := by
    intro x h m; exact outside x h (List.mem_append_left _ m)
  have ob : ∀ x, names x → x ∉ modified b := by
    intro x h m; exact outside x h (List.mem_append_right _ m)
  simpa [credits, Nat.add_assoc, Nat.add_comm, Nat.add_left_comm] using Derives.seq (first oa) (second ob)

theorem branch_rule (hx : Evaluates x .u64) (hy : Evaluates y .u64)
    (outside : ∀ z, names z → z ∉ modified (.ifThenElse (.le x y) a b))
    (yes : (∀ z, names z → z ∉ modified a) →
      Derives scale table thread Stdlib.functions env ctx
        (Ready scale arena span (budget + credits a) names entry) a
        (Ready scale arena span budget names entry) R)
    (no : (∀ z, names z → z ∉ modified b) →
      Derives scale table thread Stdlib.functions env ctx
        (Ready scale arena span (budget + credits b) names entry) b
        (Ready scale arena span budget names entry) R) :
    Derives scale table thread Stdlib.functions env ctx
      (Ready scale arena span (budget + credits (.ifThenElse (.le x y) a b)) names entry)
      (.ifThenElse (.le x y) a b) (Ready scale arena span budget names entry) R := by
  have oa : ∀ z, names z → z ∉ modified a := by
    intro z h m; exact outside z h (List.mem_append_left _ m)
  have ob : ∀ z, names z → z ∉ modified b := by
    intro z h m; exact outside z h (List.mem_append_right _ m)
  apply Derives.branch
  · rintro s r ⟨typed, _⟩
    obtain ⟨vx, hx⟩ := hx span s typed
    obtain ⟨vy, hy⟩ := hy span s typed
    exact ⟨decide (vx.toNat ≤ vy.toNat), by simp [BExpr.eval, hx, hy, Value.ofTyped, Value.le]⟩
  · apply (yes oa).pre
    rintro s r ⟨⟨typed, own, credit, keep⟩, _⟩
    exact ⟨typed, own, Nat.le_trans (Nat.add_le_add_left (Nat.le_max_left _ _) _) credit, keep⟩
  · apply (no ob).pre
    rintro s r ⟨⟨typed, own, credit, keep⟩, _⟩
    exact ⟨typed, own, Nat.le_trans (Nat.add_le_add_left (Nat.le_max_right _ _) _) credit, keep⟩

end CatenaLean.Models.Qwen3.Internal
