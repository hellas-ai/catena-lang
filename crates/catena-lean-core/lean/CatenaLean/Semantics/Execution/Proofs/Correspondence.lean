import CatenaLean.Semantics.Execution.Proofs.LocalRules

namespace CatenaLean.Execution
open Stdlib.Runtime

/-- A concrete transition represents exactly one authoritative interleaving step. -/
def StepRefines (before after : Configuration) (heap : Heap) : Prop :=
  ∃ final, RepresentsHeap after.heap final ∧
    LocalStep (abstractControl before.control) heap
      (abstractControl after.control) final

theorem parallelFor_refines
    (transition : unfold ⟨.run (.parallelFor name body declarations) caller, cells⟩ = .ok (.next next))
    (represented : RepresentsHeap cells heap) :
    StepRefines ⟨.run (.parallelFor name body declarations) caller, cells⟩ next heap := by
  cases located : storeState caller.store name with
  | grid grid =>
    by_cases bounded : grid.valid = true
    · cases evaluated : SharedDecl.evaluate declarations (storeState caller.store) with
      | none =>
        simp [unfold, located, bounded, evaluated, Pure.pure, Except.pure] at transition
        cases transition
        refine ⟨heap, represented, ?_⟩
        simp only [abstractControl]
        apply LocalStep.parallelFault
        rintro ⟨other, sizes, same, _, sizesEq⟩
        rw [located] at same
        cases same
        rw [evaluated] at sizesEq
        cases sizesEq
      | some sizes =>
        cases declarations with
        | nil =>
          have empty : sizes = [] := by simpa [SharedDecl.evaluate] using evaluated.symm
          subst sizes
          simp [unfold, located, bounded, SharedDecl.evaluate, SharedLayout.named,
            Pure.pure, Except.pure] at transition
          cases transition
          have trace := launch_grid_refines (body := body) (heap := heap) located bounded
          exact ⟨heap, represented, trace⟩
        | cons declaration declarations =>
          simp [unfold, located, bounded, evaluated, Pure.pure, Except.pure] at transition
          cases transition
          let stem := "_" ++ String.join ((sharedNames cells).mergeSort (· ≤ ·))
          let layout := SharedLayout.named sizes stem
          let launched : Local := {caller with memories :=
            (layout.regions.map (fun (n, m, _) => (n, .shared, m)) ++ caller.memories)}
          have matching := SharedLayout.named_matches sizes stem (evaluated_sizes evaluated).2
          have fresh := allocation_names_fresh represented sizes
          have memories : memoryEnv launched = layout.memories (memoryEnv caller) :=
            layout_memories layout caller
          have trace := allocate_grid_refines (body := body) (heap := heap)
            (layout := layout) (launched := launched) located bounded (by simp) evaluated
            matching fresh rfl memories
          exact ⟨heap.allocate (layout.cells grid) (fun _ => 0),
            allocate_represents represented (layout.cells grid), trace⟩
    · simp [unfold, located, bounded, Pure.pure, Except.pure] at transition
      cases transition
      refine ⟨heap, represented, ?_⟩
      simp only [abstractControl]
      apply LocalStep.parallelFault
      rintro ⟨other, _, same, valid, _⟩
      rw [located] at same
      cases same
      exact bounded valid
  | _ =>
    simp [unfold, located, Pure.pure, Except.pure] at transition
    cases transition
    refine ⟨heap, represented, ?_⟩
    simp only [abstractControl]
    apply LocalStep.parallelFault
    rintro ⟨grid, _, same, _, _⟩
    rw [located] at same
    cases same

private theorem write_fault (failure : ¬ ∃ address byte final,
    location caller destination = some address ∧ eval caller expression = some (.u8 byte) ∧
      heap.write address byte = some final) :
    LocalStep (abstractControl (.run (.write destination expression) caller)) heap
      (abstractControl .abort) heap := by
  simpa only [abstractControl] using
    (LocalStep.writeFault (fs := Stdlib.functions) (heap := heap) failure)

theorem write_step_refines
    (transition : unfold ⟨.run (.write destination expression) caller, cells⟩ = .ok (.next next))
    (represented : RepresentsHeap cells heap) :
    StepRefines ⟨.run (.write destination expression) caller, cells⟩ next heap := by
  cases located : location caller destination with
  | none =>
    simp [unfold, located, Pure.pure, Except.pure] at transition
    cases transition
    refine ⟨heap, represented, (write_fault ?_)⟩
    rintro ⟨address, byte, final, addressEq, _, _⟩
    rw [located] at addressEq
    cases addressEq
  | some address =>
    cases evaluated : eval caller expression with
    | none =>
      simp [unfold, located, evaluated, Pure.pure, Except.pure] at transition
      cases transition
      refine ⟨heap, represented, (write_fault ?_)⟩
      rintro ⟨address, byte, final, _, valueEq, _⟩
      rw [evaluated] at valueEq
      cases valueEq
    | some value =>
      cases value with
      | u8 byte =>
        cases written : write cells address byte with
        | none =>
          simp [unfold, located, evaluated, written, Pure.pure, Except.pure] at transition
          cases transition
          refine ⟨heap, represented, (write_fault ?_)⟩
          rintro ⟨other, value, final, addressEq, valueEq, writeEq⟩
          rw [located] at addressEq
          cases addressEq
          rw [evaluated] at valueEq
          cases valueEq
          rw [write_missing represented written] at writeEq
          cases writeEq
        | some updated =>
          simp [unfold, located, evaluated, written, Pure.pure, Except.pure] at transition
          cases transition
          obtain ⟨final, represents, step⟩ := write_refines represented located evaluated written
          exact ⟨final, represents, step⟩
      | _ =>
        simp [unfold, located, evaluated, Pure.pure, Except.pure] at transition
        cases transition
        refine ⟨heap, represented, (write_fault ?_)⟩
        rintro ⟨address, byte, final, _, valueEq, _⟩
        rw [evaluated] at valueEq
        cases valueEq

private theorem stdlib_host (lookup : Functions.resolve Stdlib.functions name = some (f, prior)) :
    f.domain = .host := by
  have member := Functions.resolve_mem lookup
  simp only [Stdlib.functions, List.mem_cons, List.not_mem_nil, or_false] at member
  rcases member with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl <;> rfl

theorem call_step_refines
    (transition : unfold ⟨.run (.call destinations name expressions) caller, cells⟩ = .ok (.next next))
    (represented : RepresentsHeap cells heap) :
    StepRefines ⟨.run (.call destinations name expressions) caller, cells⟩ next heap := by
  cases lookup : Functions.resolve Stdlib.functions name with
  | none => simp [unfold, operation, lookup, bind, Except.bind] at transition
  | some pair =>
    obtain ⟨f, prior⟩ := pair
    cases values : arguments caller expressions with
    | none =>
      simp [unfold, operation, lookup, values, bind, Except.bind, Pure.pure, Except.pure] at transition
      cases transition
      refine ⟨heap, represented, ?_⟩
      simp only [abstractControl]
      apply LocalStep.callFault
      rintro ⟨f, prior, inputs, _, evaluated, _⟩
      change arguments caller expressions = some inputs at evaluated
      rw [values] at evaluated
      cases evaluated
    | some inputs =>
      by_cases legal : inputs.map Value.type = f.signature.inputs.map Parameter.type ∧
          destinations.length = f.signature.outputs.length ∧ destinations.Nodup
      · simp [unfold, operation, lookup, values, legal.1, legal.2.1, legal.2.2,
          bind, Except.bind, Pure.pure, Except.pure] at transition
        cases transition
        refine ⟨heap, represented, ?_⟩
        simp only [abstractControl, lookup]
        exact .call lookup values legal.1 legal.2.1 legal.2.2 (stdlib_host lookup)
      · simp [unfold, operation, lookup, values, Bool.and_eq_true, and_assoc, legal,
          bind, Except.bind, Pure.pure, Except.pure] at transition
        cases transition
        refine ⟨heap, represented, ?_⟩
        simp only [abstractControl]
        apply LocalStep.callFault
        rintro ⟨other, prior', args, resolved, evaluated, typed, arity, unique, _⟩
        rw [lookup] at resolved
        cases resolved
        change arguments caller expressions = some args at evaluated
        rw [values] at evaluated
        cases evaluated
        exact legal ⟨typed, arity, unique⟩

/-- Every direct DSL-command transition has the certificate-model meaning. -/
theorem run_direct_refines
    (transition : unfold ⟨.run statement caller, cells⟩ = .ok (.next next))
    (represented : RepresentsHeap cells heap) :
    StepRefines ⟨.run statement caller, cells⟩ next heap := by
  cases statement with
  | skip =>
    simp [unfold, Pure.pure, Except.pure] at transition
    cases transition
    exact ⟨heap, represented, by simpa [abstractControl] using (LocalStep.skip (fs := Stdlib.functions) (heap := heap) (s := storeState caller.store) (env := memoryEnv caller) (ctx := caller.context))⟩
  | memAlloc name bytes next => simp [unfold, Pure.pure, Except.pure] at transition
  | memFree name next => simp [unfold, Pure.pure, Except.pure] at transition
  | barrier label => simp [unfold, Pure.pure, Except.pure] at transition
  | parallelFor name body declarations => exact parallelFor_refines transition represented
  | write destination expression => exact write_step_refines transition represented
  | call destinations name expressions => exact call_step_refines transition represented
  | assign name expression =>
    cases evaluated : eval caller expression with
    | none =>
      simp [unfold, evaluated, Pure.pure, Except.pure] at transition
      cases transition
      exact ⟨heap, represented, (assign_fault_refines evaluated)⟩
    | some value =>
      simp [unfold, evaluated, Pure.pure, Except.pure] at transition
      cases transition
      exact ⟨heap, represented, (assign_refines evaluated)⟩
  | read name expression =>
    cases located : location caller expression with
    | none =>
      simp [unfold, located, Pure.pure, Except.pure] at transition
      cases transition
      refine ⟨heap, represented, ?_⟩
      simpa only [abstractControl] using
        (LocalStep.readFault (fs := Stdlib.functions) (heap := heap) (x := name) (.inl located))
    | some address =>
      cases found : read cells address with
      | none =>
        simp [unfold, located, found, Pure.pure, Except.pure] at transition
        cases transition
        refine ⟨heap, represented, ?_⟩
        simpa only [abstractControl] using
          (LocalStep.readFault (fs := Stdlib.functions) (heap := heap) (x := name)
            (.inr ⟨address, located, (represented address).symm.trans found⟩))
      | some byte =>
        simp [unfold, located, found, Pure.pure, Except.pure] at transition
        cases transition
        exact ⟨heap, represented, (read_refines represented located found)⟩
  | seq first following =>
    simp [unfold, Pure.pure, Except.pure] at transition
    cases transition
    exact ⟨heap, represented, by simp only [abstractControl]; exact .seq⟩
  | ifThenElse condition yes no =>
    cases evaluated : test caller condition with
    | none =>
      simp [unfold, evaluated, Pure.pure, Except.pure] at transition
      cases transition
      refine ⟨heap, represented, ?_⟩
      simpa only [abstractControl] using
        (LocalStep.ifFault (fs := Stdlib.functions) (heap := heap) (env := memoryEnv caller)
          (yes := yes) (no := no) evaluated)
    | some decision =>
      simp [unfold, evaluated, Pure.pure, Except.pure] at transition
      cases transition
      have trace := if_refines (yes := yes) (no := no) (heap := heap) evaluated
      exact ⟨heap, represented, trace⟩
  | whileDo condition body =>
    cases evaluated : test caller condition with
    | none =>
      simp [unfold, evaluated, Pure.pure, Except.pure] at transition
      cases transition
      refine ⟨heap, represented, ?_⟩
      simpa only [abstractControl] using
        (LocalStep.whileFault (fs := Stdlib.functions) (heap := heap)
          (env := memoryEnv caller) (body := body) evaluated)
    | some decision =>
      cases decision with
      | false =>
        simp [unfold, evaluated, Pure.pure, Except.pure] at transition
        cases transition
        exact ⟨heap, represented, (while_false_refines evaluated)⟩
      | true =>
        simp [unfold, evaluated, Pure.pure, Except.pure] at transition
        cases transition
        have trace := while_true_refines (body := body) (heap := heap) evaluated
        exact ⟨heap, represented, trace⟩
  | ret expressions =>
    cases evaluated : arguments caller expressions with
    | none =>
      simp [unfold, evaluated, Pure.pure, Except.pure] at transition
      cases transition
      refine ⟨heap, represented, ?_⟩
      simpa only [abstractControl] using
        (LocalStep.retFault (fs := Stdlib.functions) (heap := heap) (env := memoryEnv caller) evaluated)
    | some values =>
      simp [unfold, evaluated, Pure.pure, Except.pure] at transition
      cases transition
      exact ⟨heap, represented, (ret_refines evaluated)⟩

/-- Direct residual-control rules, including all modeled failures, refine the
certificate presentation by exactly one transition. -/
theorem direct_refines (transition : unfold before = .ok (.next next))
    (represented : RepresentsHeap before.heap heap) : StepRefines before next heap := by
  obtain ⟨control, cells⟩ := before
  cases control with
  | run statement caller => exact run_direct_refines transition represented
  | invoke destinations name inputs caller =>
    cases lookup : Functions.resolve Stdlib.functions name with
    | none => simp [unfold, invoke, operation, lookup, bind, Except.bind] at transition
    | some pair =>
      obtain ⟨f, prior⟩ := pair
      cases computed : invoke name inputs with
      | error error => simp [unfold, computed, bind, Except.bind] at transition
      | ok result =>
        cases result with
        | none =>
          simp [unfold, computed, bind, Except.bind, Pure.pure, Except.pure] at transition
          cases transition
          exact ⟨heap, represented, (invoke_fault_refines lookup computed)⟩
        | some values =>
          simp [unfold, computed, bind, Except.bind, Pure.pure, Except.pure] at transition
          cases transition
          exact ⟨heap, represented,
            (invoke_refines lookup (invoke_allowed lookup computed)).2⟩
  | callFault destinations name caller =>
    simp [unfold, Pure.pure, Except.pure] at transition
    cases transition
    refine ⟨heap, represented, ?_⟩
    simp only [abstractControl]
    exact .callAbort
  | callReturn destinations name values caller =>
    cases lookup : Functions.resolve Stdlib.functions name with
    | none => simp [unfold, operation, lookup, bind, Except.bind] at transition
    | some pair =>
      obtain ⟨f, prior⟩ := pair
      by_cases typed : values.map Value.type = f.signature.outputs.map Parameter.type
      · simp [unfold, operation, lookup, typed, bind, Except.bind, Pure.pure, Except.pure] at transition
        cases transition
        exact ⟨heap, represented, (callReturn_refines lookup typed)⟩
      · simp [unfold, operation, lookup, typed, bind, Except.bind, Pure.pure, Except.pure] at transition
        cases transition
        exact ⟨heap, represented, (callReturn_fault_refines lookup typed)⟩
  | sequence active following caller =>
    cases active with
    | done resultLocal =>
      simp [unfold, Pure.pure, Except.pure] at transition
      cases transition
      have trace := sequence_continue_refines following resultLocal caller heap
      exact ⟨heap, represented, trace⟩
    | finished blocks resultLocal =>
      simp [unfold, Pure.pure, Except.pure] at transition
      cases transition
      have trace := sequence_continue_refines following resultLocal caller heap
      exact ⟨heap, represented, by simpa only [abstractControl] using trace⟩
    | returned values =>
      simp [unfold, Pure.pure, Except.pure] at transition
      cases transition
      refine ⟨heap, represented, ?_⟩
      simp only [abstractControl]
      exact .sequenceReturn
    | abort =>
      simp [unfold, Pure.pure, Except.pure] at transition
      cases transition
      refine ⟨heap, represented, ?_⟩
      simp only [abstractControl]
      exact .sequenceAbort
    | _ => simp [unfold, Pure.pure, Except.pure] at transition
  | sharedScope removed active =>
    cases active with
    | done localState =>
      simp [unfold, Pure.pure, Except.pure] at transition
      cases transition
      obtain ⟨rep, step⟩ := shared_done_refines (cells := removed) (active := .done localState) represented rfl
      exact ⟨heap.release removed, rep, step⟩
    | returned values =>
      simp [unfold, Pure.pure, Except.pure] at transition
      cases transition
      obtain ⟨rep, step⟩ := shared_done_refines (cells := removed) (active := .returned values) represented rfl
      exact ⟨heap.release removed, rep, step⟩
    | finished blocks localState =>
      simp [unfold, Pure.pure, Except.pure] at transition
      cases transition
      obtain ⟨rep, step⟩ := shared_done_refines (cells := removed) (active := .finished blocks localState) represented rfl
      exact ⟨heap.release removed, rep, step⟩
    | abort =>
      simp [unfold, Pure.pure, Except.pure] at transition
      cases transition
      obtain ⟨rep, step⟩ := shared_abort_refines (cells := removed) represented
      exact ⟨heap.release removed, rep, step⟩
    | _ => simp [unfold, Pure.pure, Except.pure] at transition
  | parallel blocks caller =>
    simp only [unfold, Pure.pure, Except.pure] at transition
    split at transition
    next aborted =>
      cases transition
      obtain ⟨threads, member, aborts⟩ := List.any_eq_true.mp aborted
      have fault : Control.abort ∈ threads := by
        obtain ⟨thread, member, isAbort⟩ := List.any_eq_true.mp aborts
        cases thread <;> simp_all
      exact ⟨heap, represented, (parallel_abort_refines member fault)⟩
    next noAbort =>
      split at transition
      next completed =>
        cases transition
        exact ⟨heap, represented, (parallel_done_refines completed)⟩
      next incomplete => cases transition
  | done localState => simp [unfold, Pure.pure, Except.pure] at transition
  | returned values => simp [unfold, Pure.pure, Except.pure] at transition
  | finished blocks localState => simp [unfold, Pure.pure, Except.pure] at transition
  | abort => simp [unfold, Pure.pure, Except.pure] at transition

/-- Scheduling choices are exposed only by a parallel residual. -/
theorem schedule_shape
    (rule : unfold configuration = .ok (.schedule blocks caller cells)) :
    configuration = ⟨.parallel blocks caller, cells⟩ := by
  obtain ⟨control, heap⟩ := configuration
  cases control
  all_goals
    simp only [unfold, bind, Except.bind, Pure.pure, Except.pure] at rule
    repeat first
      | cases rule
      | (split at rule <;> try simp only [bind, Except.bind, Pure.pure, Except.pure] at rule)
    all_goals rfl

private theorem sequence_step_refines
    (refinement : StepRefines ⟨active, cells⟩ next heap) :
    StepRefines ⟨.sequence active following caller, cells⟩
      ⟨sequence next.control following caller,next.heap⟩ heap := by
  obtain ⟨final, represented, step⟩ := refinement
  exact ⟨final, represented, by simpa [abstractControl, sequence] using LocalStep.sequenceStep (fs := Stdlib.functions) (c := following) (env := memoryEnv caller) (ctx := caller.context) step⟩

private theorem shared_step_refines
    (refinement : StepRefines ⟨active, cells⟩ next heap) :
    StepRefines ⟨.sharedScope removed active, cells⟩
      ⟨.sharedScope removed next.control,next.heap⟩ heap := by
  obtain ⟨final, represented, step⟩ := refinement
  exact ⟨final, represented, by simpa [abstractControl] using LocalStep.sharedStep (cells := removed) step⟩

/-- Residual contexts share the current heap and preserve the
selected inner interleaving transition. -/
theorem context_refines
    (rule : unfold configuration = .ok (.context active resume)) :
    active.heap = configuration.heap ∧ ∀ next heap,
      StepRefines active next heap → StepRefines configuration (resume next) heap := by
  obtain ⟨control, cells⟩ := configuration
  cases control with
  | sequence inner following caller =>
    simp only [unfold, Pure.pure, Except.pure] at rule
    repeat first
      | cases rule
      | (split at rule <;> try simp only [bind, Except.bind, Pure.pure, Except.pure] at rule)
    all_goals exact ⟨rfl, fun _ _ refinement => sequence_step_refines refinement⟩
  | sharedScope removed inner =>
    simp only [unfold, Pure.pure, Except.pure] at rule
    repeat first
      | cases rule
      | (split at rule <;> try simp only [bind, Except.bind, Pure.pure, Except.pure] at rule)
    all_goals exact ⟨rfl, fun _ _ refinement => shared_step_refines refinement⟩
  | _ =>
    simp only [unfold, bind, Except.bind, Pure.pure, Except.pure] at rule
    repeat first
      | cases rule
      | (split at rule <;> try simp only [bind, Except.bind, Pure.pure, Except.pure] at rule)

/-- Each release enumerated by the executable rules is a collective labeled
release of the certificate model. -/
theorem release_refines (chosen : next ∈ releases blocks caller cells)
    (represented : RepresentsHeap cells heap) :
    StepRefines ⟨.parallel blocks caller, cells⟩ next heap := by
  unfold releases at chosen
  obtain ⟨index, inside, computed⟩ := List.mem_filterMap.mp chosen
  have bound : index < blocks.length := List.mem_range.mp inside
  have selected : blocks[index]? = some (blocks[index]!) := by
    have ordinary : blocks[index]? = some (blocks[index]'bound) :=
      List.getElem?_eq_some_iff.mpr ⟨bound, rfl⟩
    rw [List.getElem!_of_getElem? ordinary]
    exact ordinary
  dsimp only at computed
  split at computed
  next enabled =>
    have available := (Bool.and_eq_true_iff.mp enabled).2
    have nonempty : blocks[index]! ≠ [] := by
      have present := (Bool.and_eq_true_iff.mp enabled).1
      simpa using present
    split at computed
    next uniform =>
      cases computed
      exact ⟨heap, represented, (release_index_refines selected available uniform nonempty)⟩
    next notUniform => cases computed
  next unavailable => cases computed

end CatenaLean.Execution
