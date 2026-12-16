import CatenaLean.Logic.Rules

namespace CatenaLean

/-- Lift a derivation for each entry state and resource to an arbitrary precondition. -/
theorem Derives.pointwise
    (proof : ∀ s r, P s r → Derives scale table thread fs env ctx
      (fun s' r' => s' = s ∧ r' = r) c Q R) :
    Derives scale table thread fs env ctx P c Q R := by
  let Entry := {entry : State × Resource // P entry.1 entry.2}
  apply Derives.consequence (P' := existsQ (fun (e : Entry) s r => s = e.val.1 ∧ r = e.val.2))
    (Q' := existsQ (fun _ : Entry => Q)) (R' := fun vs r => ∃ _ : Entry, R vs r)
  · intro s r pre
    exact ⟨⟨(s, r), pre⟩, rfl, rfl⟩
  · exact .existsRule _ _ _ (fun e => proof e.val.1 e.val.2 e.property)
  · rintro s r ⟨_, post⟩; exact post
  · rintro vs r ⟨_, post⟩; exact post

/-- A read retains the whole footprint, credits, and protocol tokens. -/
theorem Derives.read_owned {owned : Resource} {cell : OwnedCell} {state : State}
    (valid : owned.Valid scale) (found : owned.memory address = some cell)
    (evaluates : location.eval env state ctx = some address) :
    Derives scale table thread fs env ctx
      (fun s r => s = state ∧ r = owned) (.read x location)
      (fun s r => s = state.update x (.u8 cell.value) ∧ r = owned) R := by
  let rest := {owned with memory := owned.memory.without address}
  let F : Assertion := fun s r => r = rest ∧ ∀ y, y ≠ x → s y = state y
  have stable : Stable [x] F := by
    intro s s' r agree held
    refine ⟨held.1, ?_⟩
    intro y different
    exact (agree y (by simpa using different)).symm.trans (held.2 y different)
  have joined := Resource.extract valid found
  have framed := Derives.frame (c := .read x location) (R := fun _ _ => False) (F := F)
    stable (Or.inl trivial) (Derives.read (address := address) (byte := cell.value) (x := x) (location := location)
      (table := table) (thread := thread) (fs := fs) (env := env) (ctx := ctx)
      (valid.memory.2 address cell found))
  refine Derives.consequence ?_ framed ?_ ?_
  · rintro s r ⟨rfl, rfl⟩
    exact ⟨_, rest, joined, ⟨rfl, evaluates⟩, rfl, fun _ _ => rfl⟩
  · rintro s r ⟨point, retained, join, ⟨rfl, value⟩, rfl, unchanged⟩
    refine ⟨?_, Resource.join_unique join joined⟩
    funext y
    by_cases same : y = x
    · subst y; exact value.trans (State.update_same _ _ _).symm
    · exact (unchanged y same).trans (State.update_other _ _ _ _ same).symm
  · rintro values r ⟨_, _, _, impossible, _⟩
    exact False.elim impossible

/-- A write changes one full-share cell and retains everything else. -/
theorem Derives.write_owned {owned : Resource} {state : State}
    (valid : owned.Valid scale)
    (found : owned.memory address = some ⟨old, scale.denominator⟩)
    (locationEval : location.eval env state ctx = some address)
    (valueEval : value.eval state ctx = some (.u8 byte)) :
    Derives scale table thread fs env ctx
      (fun s r => s = state ∧ r = owned) (.write location value)
      (fun s r => s = state ∧ r = owned.write address byte scale) R := by
  let rest := {owned with memory := owned.memory.without address}
  let F : Assertion := fun s r => r = rest ∧ s = state
  have stable : Stable [] F := by
    intro s s' r agree held
    exact ⟨held.1, (funext (fun y => (agree y (by simp)).symm)).trans held.2⟩
  have joined := Resource.extract valid found
  have updated := Resource.framed_write (address := address) (old := old) (byte := byte) joined
    (by simp [OwnedMemory.singleton])
  have pointEq : (Resource.mk (OwnedMemory.singleton address old scale.denominator) 0
      TokenMap.empty TokenMap.empty).write address byte scale =
      ⟨OwnedMemory.singleton address byte scale.denominator, 0, TokenMap.empty, TokenMap.empty⟩ := by
    simp only [Resource.write, Resource.mk.injEq, and_true]
    funext a
    by_cases same : a = address <;> simp [Resource.write, OwnedMemory.update, OwnedMemory.singleton, same]
  rw [pointEq] at updated
  have framed := Derives.frame (c := .write location value) (R := fun _ _ => False) (F := F)
    stable (Or.inl trivial) (Derives.write (old := old) (byte := byte) (address := address)
      (location := location) (value := value) (scale := scale) (table := table)
      (thread := thread) (fs := fs) (env := env) (ctx := ctx))
  refine Derives.consequence ?_ framed ?_ ?_
  · rintro s r ⟨rfl, rfl⟩
    exact ⟨_, rest, joined, ⟨rfl, locationEval, valueEval⟩, rfl, rfl⟩
  · rintro s r ⟨point, retained, join, rfl, rfl, same⟩
    exact ⟨same, Resource.join_unique join updated⟩
  · rintro values r ⟨_, _, _, impossible, _⟩
    exact False.elim impossible

/-- Read from a larger footprint without manually splitting a separating conjunction. -/
theorem Derives.read_preserving
    (access : ∀ s r, P s r → r.Valid scale ∧ ∃ address cell,
      location.eval env s ctx = some address ∧ r.memory address = some cell ∧
      Q (s.update x (.u8 cell.value)) r) :
    Derives scale table thread fs env ctx P (.read x location) Q R := by
  apply Derives.pointwise
  intro s r pre
  obtain ⟨valid, address, cell, evaluates, found, post⟩ := access s r pre
  refine Derives.consequence (fun _ _ h => h) (Derives.read_owned valid found evaluates) ?_
    (fun _ _ h => h)
  rintro _ _ ⟨rfl, rfl⟩
  exact post

/-- Write through a full permission while retaining the surrounding resource. -/
theorem Derives.write_preserving
    (access : ∀ s r, P s r → r.Valid scale ∧ ∃ address old byte,
      location.eval env s ctx = some address ∧ value.eval s ctx = some (.u8 byte) ∧
      r.memory address = some ⟨old, scale.denominator⟩ ∧
      Q s (r.write address byte scale)) :
    Derives scale table thread fs env ctx P (.write location value) Q R := by
  apply Derives.pointwise
  intro s r pre
  obtain ⟨valid, address, old, byte, loc, val, found, post⟩ := access s r pre
  refine Derives.consequence (fun _ _ h => h) (Derives.write_owned valid found loc val) ?_
    (fun _ _ h => h)
  rintro _ _ ⟨rfl, rfl⟩
  exact post

/-- Split one loop credit without changing memory or tokens. -/
theorem supply_credit {r : Resource} (valid : r.Valid scale) (positive : 0 < r.credits)
    (body : P s {r with credits := r.credits - 1}) :
    star scale (Assertion.owns (credit 1)) P s r := by
  refine ⟨⟨OwnedMemory.empty, 1, TokenMap.empty, TokenMap.empty⟩,
    {r with credits := r.credits - 1}, ?_, rfl, body⟩
  exact ⟨credit_valid scale 1, Resource.valid_credits valid _, valid,
    OwnedMemory.join_comm (OwnedMemory.join_empty valid.memory), by simp; omega,
    TokenMap.join_comm (TokenMap.join_empty _), TokenMap.join_comm (TokenMap.join_empty _)⟩

end CatenaLean
