import CatenaLean.Semantics.Execution.Proofs.Correctness

namespace CatenaLean.Execution

/-- Completion is represented structurally, without normalizing DSL commands. -/
theorem completed_of_abstract (finished : abstractControl c = .done result) :
    c.completed = true := by
  cases c <;> simp only [abstractControl] at finished
  all_goals repeat first | contradiction | (split at finished) | (cases finished)
  all_goals rfl

/-- Every interleaving barrier offer has an executable representation. -/
theorem offer_complete (offered : Offers (abstractControl c) label next) :
    ∃ resumed, offer c = some (label, resumed) ∧ abstractControl resumed = next := by
  cases c with
  | run stmt l =>
    simp only [abstractControl] at offered
    cases offered
    exact ⟨.done l, by simp [offer], by simp only [abstractControl]⟩
  | sequence active following caller =>
    simp only [abstractControl] at offered
    cases offered with
    | sequence inner =>
      obtain ⟨resumed, computed, same⟩ := offer_complete inner
      exact ⟨.sequence resumed following caller, by simp [offer, computed, sequence],
        by simp [abstractControl, same]⟩
  | invoke destinations name args caller =>
    simp only [abstractControl] at offered
    split at offered
    · cases offered
    · cases offered with | call inner => cases inner
  | callReturn destinations name values caller =>
    simp only [abstractControl] at offered
    split at offered
    · cases offered
    · cases offered with | call inner => cases inner
  | callFault destinations name caller =>
    simp only [abstractControl] at offered
    cases offered with | call inner => cases inner
  | _ => simp only [abstractControl] at offered; cases offered
termination_by sizeOf c

private theorem firstRunnable_none
    (h : firstRunnable f cs = .ok none) (member : active ∈ cs) :
    f active = .ok none := by
  induction cs with
  | nil => simp at member
  | cons c cs ih =>
    cases hc : f c with
    | error e => simp [firstRunnable, hc] at h
    | ok result =>
      cases result with
      | some next => simp [firstRunnable, hc] at h
      | none =>
        have hr : firstRunnable f cs = .ok none := by
          cases hr : firstRunnable f cs with
          | error e => simp [Except.map, firstRunnable, hc, hr] at h
          | ok result =>
            cases result with
            | none => rfl
            | some pair => simp [Except.map, firstRunnable, hc, hr] at h
        rcases List.mem_cons.mp member with rfl | member
        · exact hc
        · exact ih hr member

private theorem abort_of_none {control : Control} (computed : advance fuel ⟨control, cells⟩ = .ok none)
    (aborted : abstractControl control = .abort) : control = .abort := by
  cases fuel with
  | zero => simp [advance] at computed
  | succ fuel =>
    cases control <;> simp only [abstractControl] at aborted
    all_goals try contradiction
    case abort => rfl
    all_goals
      split at aborted
      · simp [advance, unfold, Stdlib.Runtime.invoke, Stdlib.Runtime.operation,
          bind, Except.bind, *] at computed
      · contradiction

private theorem stop_no_step (rule : unfold configuration = .ok .stop) :
    ¬ LocalStep (abstractControl configuration.control) heap next final := by
  intro step
  obtain ⟨control, cells⟩ := configuration
  cases control
  all_goals
    simp only [unfold, bind, Except.bind, Pure.pure, Except.pure] at rule
    repeat first
      | cases rule
      | (split at rule <;> try simp only [bind, Except.bind, Pure.pure, Except.pure] at rule)
    all_goals
      simp only [abstractControl] at step
      cases step
      all_goals repeat first | contradiction | cases rule | (split at rule <;> try simp only [bind, Except.bind, Pure.pure, Except.pure] at rule)

private theorem context_open
    (rule : unfold configuration = .ok (.context active resume)) :
    active.control.completed = false ∧ active.control ≠ .abort := by
  obtain ⟨control, cells⟩ := configuration
  cases control
  all_goals
    simp only [unfold, bind, Except.bind, Pure.pure, Except.pure] at rule
    repeat first
      | cases rule
      | (split at rule <;> try simp only [bind, Except.bind, Pure.pure, Except.pure] at rule)
    all_goals simp_all [Control.completed]

private theorem context_no_step
    (rule : unfold configuration = .ok (.context active resume))
    (computed : advance fuel active = .ok none)
    (stopped : ¬ ∃ next final, LocalStep (abstractControl active.control) heap next final) :
    ¬ LocalStep (abstractControl configuration.control) heap next final := by
  have opened := context_open rule
  have notDone : ∀ result, abstractControl active.control ≠ .done result := by
    intro result same
    have := completed_of_abstract same
    simp [opened.1] at this
  have notAbort : abstractControl active.control ≠ .abort := by
    intro same
    exact opened.2 (abort_of_none computed same)
  intro step
  obtain ⟨control, cells⟩ := configuration
  cases control
  all_goals
    simp only [unfold, bind, Except.bind, Pure.pure, Except.pure] at rule
    repeat first
      | cases rule
      | (split at rule <;> try simp only [bind, Except.bind, Pure.pure, Except.pure] at rule)
    all_goals
      simp only [abstractControl] at step
      generalize h : abstractControl _ = inner at step
      cases step
      all_goals first
        | exact stopped ⟨_, _, by simpa only [h] using ‹LocalStep _ _ _ _›⟩
        | exact notDone _ (by assumption)
        | exact notAbort (by assumption)

private theorem all_offers_complete {threads : List Control}
    (offered : AllOffer label (threads.map abstractControl) nexts) :
    (threads.map offer).all Option.isSome = true ∧
      (threads.map offer).all (fun x => x.get!.1 == label) = true := by
  induction threads generalizing nexts with
  | nil => simp
  | cons thread rest ih =>
    cases offered with
    | cons head tail =>
      obtain ⟨resumed, computed, _⟩ := offer_complete head
      obtain ⟨available, labels⟩ := ih tail
      simp [computed, available, labels]

private theorem release_available (member : threads ∈ blocks) (nonempty : threads ≠ [])
    (offered : AllOffer label (threads.map abstractControl) nexts) :
    releases blocks caller cells ≠ [] := by
  obtain ⟨index, selected⟩ := List.mem_iff_getElem?.mp member
  have inside : index < blocks.length := (List.getElem?_eq_some_iff.mp selected).1
  have get := List.getElem!_of_getElem? selected
  obtain ⟨available, labels⟩ := all_offers_complete offered
  have first : (threads.map offer).head!.get!.1 = label := by
    cases threads with
    | nil => contradiction
    | cons head rest =>
      cases computed : offer head with
      | none => simp [computed] at available
      | some pair =>
        simp only [List.map_cons, List.all_cons, Bool.and_eq_true] at labels
        simpa [computed, List.head!] using labels.1
  have choice : ∃ next, next ∈ releases blocks caller cells := by
    unfold releases
    refine ⟨⟨.parallel (blocks.set index ((threads.map offer).map fun x => x.get!.2)) caller, cells⟩,
      List.mem_filterMap.mpr ⟨index, List.mem_range.mpr inside, ?_⟩⟩
    simp [get, nonempty, available, first, labels]
  rintro empty
  obtain ⟨next, member⟩ := choice
  simp [empty] at member

private theorem abstract_member {blocks : List (List Control)} (member : active ∈ (blocks.map (List.map abstractControl)).flatten) :
    ∃ threads ∈ blocks, ∃ control ∈ threads, abstractControl control = active := by
  obtain ⟨threads, block, member⟩ := List.mem_flatten.mp member
  obtain ⟨concrete, concreteBlock, rfl⟩ := List.mem_map.mp block
  obtain ⟨control, member, same⟩ := List.mem_map.mp member
  exact ⟨concrete, concreteBlock, control, member, same⟩

private theorem parallel_no_step
    (rule : unfold ⟨.parallel blocks caller, cells⟩ = .ok (.schedule blocks caller cells))
    (waiting : ∀ threads ∈ blocks, ∀ control ∈ threads,
      advance fuel ⟨control,cells⟩ = .ok none)
    (stopped : ∀ threads ∈ blocks, ∀ control ∈ threads,
      ¬ ∃ next final, LocalStep (abstractControl control) heap next final)
    (noRelease : releases blocks caller cells = []) :
    ¬ LocalStep (abstractControl (.parallel blocks caller)) heap next final := by
  have noAbort : ∀ threads ∈ blocks, Control.abort ∉ threads := by
    intro threads block member
    simp only [unfold, Pure.pure, Except.pure, List.any_eq_true] at rule
    split at rule
    · cases rule
    · rename_i absent
      exact absent ⟨threads, block, .abort, member, rfl⟩
  have notDone : blocks.all (fun ts => ts.all Control.completed) ≠ true := by
    intro done
    simp only [unfold, Pure.pure, Except.pure] at rule
    split at rule <;> simp_all
  intro step
  simp only [abstractControl] at step
  generalize same : blocks.map (List.map abstractControl) = abstractBlocks at step
  cases step with
  | parallelThread before after left right inner =>
    rename_i active successor
    have member : active ∈ (blocks.map (List.map abstractControl)).flatten := by
      rw [same]
      simp
    obtain ⟨threads, block, control, member, equal⟩ := abstract_member member
    exact stopped threads block control member ⟨_, _, by simpa [equal] using inner⟩
  | parallelAbort before after left right =>
    have member : ThreadState.abort ∈ (blocks.map (List.map abstractControl)).flatten := by
      rw [same]
      simp
    obtain ⟨threads, block, control, member, equal⟩ := abstract_member member
    have aborted := abort_of_none (waiting threads block control member) equal
    subst control
    exact noAbort threads block member
  | parallelRelease before after offered nonempty nextNonempty =>
    rename_i label offeredThreads nextThreads
    have member : offeredThreads ∈ blocks.map (List.map abstractControl) := by
      rw [same]
      simp
    obtain ⟨threads, block, equal⟩ := List.mem_map.mp member
    have release := release_available (caller := caller) (cells := cells) block
      (by intro empty; simp [empty] at equal; simp [← equal] at nonempty)
      (by simpa [equal] using offered)
    exact release noRelease
  | parallelDone results =>
    apply notDone
    apply List.all_eq_true.mpr
    intro threads block
    apply List.all_eq_true.mpr
    intro control member
    have mapped : abstractControl control ∈ (results.map (List.map ThreadState.done)).flatten := by
      rw [← same]
      apply List.mem_flatten.mpr
      exact ⟨threads.map abstractControl, List.mem_map.mpr ⟨threads, block, rfl⟩,
        List.mem_map.mpr ⟨control, member, rfl⟩⟩
    obtain ⟨outcomes, outcomesMember, completed⟩ := List.mem_flatten.mp mapped
    obtain ⟨outcomes, _, rfl⟩ := List.mem_map.mp outcomesMember
    obtain ⟨result, _, equal⟩ := List.mem_map.mp completed
    exact completed_of_abstract equal.symm

/-- A successful no-successor response cannot hide an interleaving transition.
This statement is about the original `LocalStep`, not a second scheduling relation. -/
theorem advance_none (computed : advance fuel c = .ok none) :
    ¬ ∃ next final, LocalStep (abstractControl c.control) heap next final := by
  induction fuel generalizing c with
  | zero => simp [advance] at computed
  | succ fuel ih =>
    cases rule : unfold c with
    | error error => simp [advance, rule] at computed
    | ok action =>
      cases action with
      | stop => rintro ⟨next, final, step⟩; exact stop_no_step rule step
      | next next => simp [advance, rule] at computed
      | context active resume =>
        cases inner : advance fuel active with
        | error error => simp [advance, rule, inner, Except.map] at computed
        | ok result =>
          cases result with
          | some next => simp [advance, rule, inner, Except.map] at computed
          | none =>
            rintro ⟨next, final, step⟩
            exact context_no_step rule inner (ih inner) step
      | schedule blocks caller cells =>
        cases scan : firstRunnable (fun threads =>
            firstRunnable (fun t => advance fuel ⟨t,cells⟩) threads) blocks with
        | error error => simp [advance, rule, scan] at computed
        | ok result =>
          cases result with
          | some pair => simp [advance, rule, scan] at computed
          | none =>
            have noRelease : releases blocks caller cells = [] := by
              simp [advance, rule, scan] at computed
              exact computed
            have waiting : ∀ threads ∈ blocks, ∀ control ∈ threads,
                advance fuel ⟨control,cells⟩ = .ok none := by
              intro threads block control member
              have blockWait := firstRunnable_none scan block
              exact firstRunnable_none (f := fun t => advance fuel ⟨t,cells⟩) blockWait member
            cases schedule_shape rule
            rintro ⟨next, final, step⟩
            exact parallel_no_step rule waiting
              (fun threads block control member => ih (waiting threads block control member)) noRelease step

/-- Total correctness rules out an executor-reported blocked state. Errors from
unsupported or malformed representations remain a separate support obligation. -/
theorem no_blocking (total : Total post (abstractControl c.control) heap)
    (computed : successor c = .ok none) : ∃ result, abstractControl c.control = .done result := by
  generalize same : abstractControl c.control = state at total
  cases total with
  | done held => exact ⟨_, rfl⟩
  | step progress all => exact False.elim (advance_none computed (by simpa only [same] using progress))

end CatenaLean.Execution
