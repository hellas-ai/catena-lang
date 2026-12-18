import Qwen3.Proofs.Words

namespace CatenaLean.Models.Qwen3.Proofs

variable {scratch : List Var}

/-- Local scratch names are explicit in each kernel rule. -/
def Unchanged (scratch : List Var) (entry s : State) : Prop :=
  ∀ x, x ∉ scratch → s x = entry x

theorem Unchanged.refl : Unchanged scratch s s := fun _ _ => rfl

theorem Unchanged.trans (first : Unchanged xs a b) (second : Unchanged ys b c)
    (left : xs ⊆ zs) (right : ys ⊆ zs) : Unchanged zs a c := by
  intro x outside
  exact (second x (fun h => outside (right h))).trans (first x (fun h => outside (left h)))

theorem Unchanged.weaken (same : Unchanged xs entry s) (subset : xs ⊆ ys) :
    Unchanged ys entry s := fun _ outside => same _ (fun h => outside (subset h))

theorem Unchanged.update (same : Unchanged scratch entry s) (member : x ∈ scratch) :
    Unchanged scratch entry (s.update x value) := by
  intro y outside
  have different : y ≠ x := fun eq => outside (eq ▸ member)
  simpa [State.update, different] using same y outside

/-- Scratch updates cannot change an expression whose inputs are retained. -/
theorem expression_congr (expression : AExpr)
    (same : ∀ x, x ∈ expression.reads → s x = entry x) :
    expression.eval s ctx = expression.eval entry ctx := by
  induction expression with
  | lit value => rfl
  | thread field => rfl
  | var x => simp only [AExpr.eval, same x (by simp [AExpr.reads])]
  | toU64 a ih | memSize a ih =>
    simp only [AExpr.eval, ih same]
  | add a b ia ib | sub a b ia ib | mul a b ia ib | div a b ia ib | mod a b ia ib =>
    have ha := ia (fun x hx => same x (List.mem_append_left _ hx))
    have hb := ib (fun x hx => same x (List.mem_append_right _ hx))
    simp only [AExpr.eval, ha, hb]

theorem Unchanged.eval {expression : AExpr} (same : Unchanged scratch entry s)
    (apart : ∀ x, x ∈ expression.reads → x ∉ scratch) :
    expression.eval s ctx = expression.eval entry ctx :=
  expression_congr expression (fun x hx => same x (apart x hx))

/-- Writes preserve the permission footprint, credits, and synchronization tokens. -/
structure Preserved (scale : PermissionScale) (shares : Address → Nat) (before after : Resource) : Prop where
  valid : after.Valid scale
  shape : OwnedMemory.HasShares shares after.memory
  credits : after.credits = before.credits
  phases : after.phases = before.phases
  sync : after.sync = before.sync

theorem Preserved.refl (valid : owned.Valid scale) (shape : OwnedMemory.HasShares shares owned.memory) :
    Preserved scale shares owned owned := ⟨valid, shape, rfl, rfl, rfl⟩

theorem Preserved.trans (first : Preserved scale shares a b) (second : Preserved scale shares b c) :
    Preserved scale shares a c :=
  ⟨second.valid, second.shape, second.credits.trans first.credits,
    second.phases.trans first.phases, second.sync.trans first.sync⟩

theorem storeResource_preserved
    (valid : owned.Valid scale) (shape : OwnedMemory.HasShares shares owned.memory)
    (full : ∀ i, i < k → shares (addresses i) = scale.denominator) :
    Preserved scale shares owned (storeResource scale owned addresses value k) := by
  induction k with
  | zero => exact Preserved.refl valid shape
  | succ k ih =>
    have previous := ih (fun i h => full i (by omega))
    exact ⟨Resource.write_valid previous.valid, previous.shape.write (full k (by omega)),
      previous.credits, previous.phases, previous.sync⟩

/-- Read any permitted F32 word, preserving the entire resource and all other locals. -/
theorem read_footprint {addresses : Nat → Address}
    (valid : owned.Valid scale) (shape : OwnedMemory.HasShares shares owned.memory)
    (readable : ∀ i, i < 4 → 0 < shares (addresses i))
    (locations : ∀ s, Unchanged ["bits", "byte", "temp"] state s →
      ∀ i, i < 4 → (address t index i).eval env s ctx = some (addresses i)) :
    Derives scale table thread Stdlib.functions env ctx
      (fun s r => s = state ∧ r = owned) (read out t index)
      (fun s r => (∃ value, s out = .f32 value) ∧
        Unchanged [out, "bits", "byte", "temp"] state s ∧ r = owned) R := by
  classical
  have cells : ∀ i : Fin 4, ∃ cell, owned.memory (addresses i) = some cell :=
    fun i => shape.readable (readable i i.isLt)
  let bytes (i : Nat) : BitVec 8 := if h : i < 4 then (Classical.choose (cells ⟨i, h⟩)).value else 0
  have load := read_float (bytes := bytes) (table := table) (thread := thread) (out := out) (R := R) valid
    (fun i hi => ⟨(Classical.choose (cells ⟨i, hi⟩)).share, by
      simpa only [bytes, dite_eq_left hi] using Classical.choose_spec (cells ⟨i, hi⟩)⟩)
    (fun s same => locations s (by
      intro x outside
      simp only [List.mem_cons, List.not_mem_nil, or_false, not_or] at outside
      exact same x outside.1 outside.2.1 outside.2.2))
  refine Derives.consequence (fun _ _ h => h) load ?_ (fun _ _ h => h)
  rintro s r ⟨rfl, rfl⟩
  refine ⟨⟨⟨(wordValue bytes 4).setWidth 32⟩, by simp⟩, ?_, rfl⟩
  intro x outside
  simp only [List.mem_cons, List.not_mem_nil, or_false, not_or] at outside
  simp only [State.update, outside.1, ↓reduceIte]
  exact wordPrefix_unchanged outside.2.1 outside.2.2.1 outside.2.2.2

theorem write_footprint {addresses : Nat → Address}
    (valid : owned.Valid scale) (shape : OwnedMemory.HasShares shares owned.memory)
    (evaluates : expression.eval state ctx = some (.f32 value))
    (writable : ∀ i, i < 4 → shares (addresses i) = scale.denominator)
    (locations : ∀ s, Unchanged ["bits", "byte"] state s →
      ∀ i, i < 4 → (address t index i).eval env s ctx = some (addresses i)) :
    Derives scale table thread Stdlib.functions env ctx
      (fun s r => s = state ∧ r = owned) (write t index expression)
      (fun s r => Unchanged ["bits", "byte"] state s ∧ Preserved scale shares owned r) R := by
  have store := write_float (table := table) (thread := thread) (R := R) valid evaluates (fun i hi => shape.writable (writable i hi))
    (fun s same => locations s (by
      intro x outside
      simp only [List.mem_cons, List.not_mem_nil, or_false, not_or] at outside
      exact same x outside.1 outside.2))
  refine Derives.consequence (fun _ _ h => h) store ?_ (fun _ _ h => h)
  rintro s r ⟨rfl, rfl⟩
  refine ⟨?_, storeResource_preserved valid shape writable⟩
  intro x outside
  simp only [List.mem_cons, List.not_mem_nil, or_false, not_or] at outside
  exact storePrefix_unchanged outside.1 outside.2

end CatenaLean.Models.Qwen3.Proofs
