import CatenaLean.Semantics.Execution
import CatenaLean.Semantics.Execution.Proofs.Correspondence

namespace CatenaLean.Execution

theorem firstRunnable_some
    (h : firstRunnable f cs = .ok (some (i,n))) :
    ∃ active, cs[i]? = some active ∧ f active = .ok (some n) := by
  induction cs generalizing i with
  | nil => simp [firstRunnable] at h
  | cons c cs ih =>
    cases hc : f c with
    | error e => simp [firstRunnable, hc] at h
    | ok result =>
      cases result with
      | some next =>
        simp [firstRunnable, hc] at h
        obtain ⟨rfl,rfl⟩ := h
        exact ⟨c,rfl,hc⟩
      | none =>
        cases hr : firstRunnable f cs with
        | error e => simp [Except.map, firstRunnable, hc, hr] at h
        | ok result =>
          cases result with
          | none => simp [Except.map, firstRunnable, hc, hr] at h
          | some pair =>
            obtain ⟨j,next⟩ := pair
            simp [Except.map, firstRunnable, hc, hr] at h
            obtain ⟨rfl,rfl⟩ := h
            obtain ⟨active,ha,hs⟩ := ih hr
            exact ⟨active, by simpa using ha, hs⟩

/-- The executable scheduler selects a single step of the authoritative
interleaving semantics, preserving the finite heap representation. -/
theorem advance_sound (h : advance fuel c = .ok (some n))
    (represented : RepresentsHeap c.heap heap) : StepRefines c n heap := by
  induction fuel generalizing c n heap with
  | zero => simp [advance] at h
  | succ fuel ih =>
    cases hu : unfold c with
    | error e => simp [advance, hu] at h
    | ok action =>
      cases action with
      | stop => simp [advance, hu] at h
      | next next =>
        simp [advance, hu] at h
        subst n
        exact direct_refines hu represented
      | context active resume =>
        cases hs : advance fuel active with
        | error e => simp [Except.map, advance, hu, hs] at h
        | ok result =>
          cases result with
          | none => simp [Except.map, advance, hu, hs] at h
          | some next =>
            simp [Except.map, advance, hu, hs] at h
            subst n
            obtain ⟨same, lift⟩ := context_refines hu
            exact lift next heap (ih hs (by simpa only [same] using represented))
      | schedule blocks caller heap =>
        cases hs : firstRunnable (fun threads =>
            firstRunnable (fun t => advance fuel ⟨t,heap⟩) threads) blocks with
        | error e => simp [advance, hu, hs] at h
        | ok result =>
          cases result with
          | some pair =>
            obtain ⟨bi,ti,next⟩ := pair
            simp [advance, hu, hs] at h
            subst n
            obtain ⟨threads,hb,ht⟩ := firstRunnable_some hs
            obtain ⟨active,ha,hstep⟩ := firstRunnable_some ht
            cases schedule_shape hu
            obtain ⟨final, represents, transition⟩ := ih hstep represented
            exact ⟨final, represents, thread_step_refines hb ha transition⟩
          | none =>
            simp [advance, hu, hs] at h
            cases schedule_shape hu
            apply release_refines (represented := represented)
            cases hr : releases blocks caller heap with
            | nil => simp [hr] at h
            | cons a rest => simp [hr] at h; subst n; simp


theorem canonicalStep_deterministic (hl : CanonicalStep c l) (hr : CanonicalStep c r) : l = r := by
  unfold CanonicalStep at *
  exact Option.some.inj (Except.ok.inj (hl.symm.trans hr))

theorem canonicalStep_interleaving (step : CanonicalStep c n)
    (represented : RepresentsHeap c.heap heap) :
    ∃ final, RepresentsHeap n.heap final ∧
      LocalStep (abstractControl c.control) heap (abstractControl n.control) final :=
  advance_sound step represented

theorem terminal_no_successor (h : c.control.terminal = some status) :
    successor c = .ok none := by
  obtain ⟨control,heap⟩ := c
  cases control <;> try { simp_all [Control.terminal] }
  all_goals simp [successor, controlDepth, advance, unfold, Pure.pure, Except.pure]

/-- The Lean API's advanced response is exactly E, including its step granularity. -/
theorem step_advanced_iff : step c = .ok ("advanced",n) ↔ CanonicalStep c n := by
  cases ht : c.control.terminal with
  | some status =>
    have hs := terminal_no_successor ht
    have status_ne : status ≠ "advanced" := by
      obtain ⟨control,heap⟩ := c
      cases control <;> simp only [Control.terminal] at ht
      all_goals try { contradiction }
      all_goals cases ht; decide
    simp [step, ht, CanonicalStep, hs, status_ne]

  | none =>
    cases hs : successor c with
    | error e => simp [step, ht, CanonicalStep, hs]
    | ok result =>
      cases result <;> simp [step, ht, CanonicalStep, hs]

end CatenaLean.Execution
