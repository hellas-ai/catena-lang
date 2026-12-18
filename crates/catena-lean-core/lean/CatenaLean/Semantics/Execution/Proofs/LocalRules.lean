import CatenaLean.Semantics.Execution.Step
import CatenaLean.Semantics.Execution.Proofs.Representation
import CatenaLean.Stdlib.Proofs.RuntimeCorrectness
import CatenaLean.Logic.Soundness
import CatenaLean.Stdlib.Proofs.Contracts

namespace CatenaLean.Execution
open Stdlib.Runtime

private def outputs (name : String) : List Parameter :=
  match Functions.resolve Stdlib.functions name with
  | none => []
  | some (f, _) => f.signature.outputs

/-- The certificate model observes functional locals and heap reads. Completed
participant stores are retained by execution but are not part of the host
certificate's return observation. -/
def abstractControl : Control → ThreadState
  | .run stmt l => ThreadState.run Stdlib.functions stmt (storeState l.store) (memoryEnv l) l.context
  | .sequence active next caller =>
      .sequence (abstractControl active) Stdlib.functions next (memoryEnv caller) caller.context
  | .invoke dst name args caller =>
      match Functions.resolve Stdlib.functions name with
      | none => .abort
      | some (f, prior) => .callFrame (.invoke f prior args) (storeState caller.store) dst f.signature.outputs
  | .callReturn dst name results caller =>
      match Functions.resolve Stdlib.functions name with
      | none => .abort
      | some (f, _) => .callFrame (.done (.returned results)) (storeState caller.store) dst f.signature.outputs
  | .callFault dst name caller =>
      .callFrame .abort (storeState caller.store) dst (outputs name)
  | .parallel blocks caller => .parallel (blocks.map (List.map abstractControl)) (storeState caller.store)
  | .sharedScope cells active => .sharedScope cells (abstractControl active)
  | .done l | .finished _ l => .done (.normal (storeState l.store))
  | .returned values => .done (.returned values)
  | .abort => .abort
termination_by c => sizeOf c
decreasing_by
  all_goals simp_wf
  all_goals try omega
  have h := List.sizeOf_lt_of_mem ‹_ ∈ blocks›
  have h' := List.sizeOf_lt_of_mem ‹_ ∈ _›
  omega

/-- The abstract heap may retain arbitrary values outside the concrete domain. -/
def Represents (c : Configuration) (state : ThreadState) (heap : Heap) : Prop :=
  abstractControl c.control = state ∧ RepresentsHeap c.heap heap

theorem assign_refines (evaluated : eval l expression = some value) :
    LocalStep (abstractControl (.run (.assign name expression) l)) heap
      (abstractControl (.done {l with store := put l.store name value})) heap := by
  simpa [abstractControl, storeState_put] using
    (LocalStep.assign (fs := Stdlib.functions) (heap := heap) (env := memoryEnv l)
      (x := name) evaluated)

theorem read_refines (represented : RepresentsHeap cells heap)
    (located : location l expression = some address) (found : read cells address = some value) :
    LocalStep (abstractControl (.run (.read name expression) l)) heap
      (abstractControl (.done {l with store := put l.store name (.u8 value)})) heap := by
  simpa [abstractControl, storeState_put] using
    (LocalStep.read (fs := Stdlib.functions) (heap := heap) (x := name)
      located ((represented address).symm.trans found))

theorem write_refines (represented : RepresentsHeap cells heap)
    (located : location l destination = some address) (evaluated : eval l expression = some (.u8 value))
    (written : write cells address value = some next) :
    ∃ final, RepresentsHeap next final ∧
      LocalStep (abstractControl (.run (.write destination expression) l)) heap
        (abstractControl (.done l)) final := by
  obtain ⟨final, written, represented⟩ := write_represents represented written
  exact ⟨final, represented, by
    simpa [abstractControl] using
      (LocalStep.write (fs := Stdlib.functions) located evaluated written)⟩

/-- The concrete invoke phase and the proof-model call phase perform the same
external operation; their caller frame remains explicit in both models. -/
theorem invoke_refines
    (lookup : Functions.resolve Stdlib.functions name = some (f, prior))
    (allowed : f.Allows args results) :
    invoke name args = .ok (some results) ∧
      LocalStep (abstractControl (.invoke destinations name args caller)) heap
        (abstractControl (.callReturn destinations name results caller)) heap := by
  refine ⟨invoke_of_allows lookup allowed, ?_⟩
  simp only [abstractControl, lookup]
  exact .callStep (.invokeExternal
    (Stdlib.functions_external f (Functions.resolve_mem lookup)) allowed)

theorem callReturn_refines
    (lookup : Functions.resolve Stdlib.functions name = some (f, prior))
    (typed : results.map Value.type = f.signature.outputs.map Parameter.type) :
    LocalStep (abstractControl (.callReturn destinations name results caller)) heap
      (abstractControl (.done
        {caller with store := bindValues caller.store destinations results})) heap := by
  simpa only [abstractControl, lookup, storeState_bindValues] using
    (LocalStep.callReturn (heap := heap) (caller := storeState caller.store)
      (destinations := destinations) typed)

theorem callReturn_fault_refines
    (lookup : Functions.resolve Stdlib.functions name = some (f, prior))
    (wrong : results.map Value.type ≠ f.signature.outputs.map Parameter.type) :
    LocalStep (abstractControl (.callReturn destinations name results caller)) heap
      (abstractControl .abort) heap := by
  simp only [abstractControl, lookup]
  exact .callReturnFault wrong

theorem sequence_continue_refines (following : Stmt) (resultLocal caller : Local) (heap : Heap) :
    LocalStep (abstractControl (.sequence (.done resultLocal) following caller)) heap
      (abstractControl (.run following {caller with store := resultLocal.store})) heap := by
  simp only [abstractControl]
  exact .sequenceDone

theorem parallel_abort_refines (block : threads ∈ blocks) (fault : Control.abort ∈ threads) :
    LocalStep (abstractControl (.parallel blocks caller)) heap (abstractControl .abort) heap := by
  obtain ⟨before, after, rfl⟩ := List.mem_iff_append.mp block
  obtain ⟨left, right, rfl⟩ := List.mem_iff_append.mp fault
  simpa [abstractControl, List.map_append] using
    LocalStep.parallelAbort (heap := heap) (caller := storeState caller.store)
      (before.map (List.map abstractControl)) (after.map (List.map abstractControl))
      (left.map abstractControl) (right.map abstractControl)

theorem assign_fault_refines (failed : eval l expression = none) :
    LocalStep (abstractControl (.run (.assign name expression) l)) heap
      (abstractControl .abort) heap := by
  simpa [abstractControl] using
    (LocalStep.assignFault (fs := Stdlib.functions) (heap := heap) (env := memoryEnv l)
      (x := name) failed)

theorem ret_refines (evaluated : arguments l expressions = some values) :
    LocalStep (abstractControl (.run (.ret expressions) l)) heap
      (abstractControl (.returned values)) heap := by
  simpa [abstractControl] using
    (LocalStep.ret (fs := Stdlib.functions) (heap := heap) (env := memoryEnv l) evaluated)

theorem if_refines (evaluated : test l condition = some decision) :
    LocalStep (abstractControl (.run (.ifThenElse condition yes no) l)) heap
      (abstractControl (.run (if decision then yes else no) l)) heap := by
  cases decision with
  | false => simpa [abstractControl] using (LocalStep.ifFalse (fs := Stdlib.functions) (heap := heap) (env := memoryEnv l) (yes := yes) evaluated)
  | true => simpa [abstractControl] using (LocalStep.ifTrue (fs := Stdlib.functions) (heap := heap) (env := memoryEnv l) (no := no) evaluated)

theorem while_true_refines (evaluated : test l condition = some true) :
    LocalStep (abstractControl (.run (.whileDo condition body) l)) heap
      (abstractControl (.sequence (.run body l) (.whileDo condition body) l)) heap := by
  simpa [abstractControl] using (LocalStep.whileTrue (fs := Stdlib.functions) (heap := heap) (env := memoryEnv l) (body := body) evaluated)

theorem while_false_refines (evaluated : test l condition = some false) :
    LocalStep (abstractControl (.run (.whileDo condition body) l)) heap
      (abstractControl (.done l)) heap := by
  simpa [abstractControl] using
    (LocalStep.whileFalse (fs := Stdlib.functions) (heap := heap)
      (env := memoryEnv l) (body := body) evaluated)

theorem invoke_fault_refines
    (lookup : Functions.resolve Stdlib.functions name = some (f, prior))
    (computed : invoke name args = .ok none) :
    LocalStep (abstractControl (.invoke destinations name args caller)) heap
      (abstractControl (.callFault destinations name caller)) heap := by
  simp only [abstractControl, outputs, lookup]
  exact .callStep (.invokeExternalFault
    (Stdlib.functions_external f (Functions.resolve_mem lookup)) (invoke_failed lookup computed))

private theorem split_index {xs : List α} (atIndex : xs[index]? = some value) :
    ∃ before after, xs = before ++ value :: after ∧
      ∀ replacement, xs.set index replacement = before ++ replacement :: after := by
  induction xs generalizing index with
  | nil => simp at atIndex
  | cons x xs ih =>
    cases index with
    | zero =>
      simp only [List.getElem?_cons_zero, Option.some.injEq] at atIndex
      subst value
      exact ⟨[], xs, rfl, fun _ => rfl⟩
    | succ index =>
      obtain ⟨before, after, same, update⟩ := ih atIndex
      refine ⟨x :: before, after, by simp [same], ?_⟩
      intro replacement
      simp [List.set, update]

theorem grid_entry (grid : Grid) (body : Stmt) (localState caller : Local) :
    abstractControl (.parallel ((List.finRange grid.blockCount).map fun block =>
        (List.finRange grid.threadsPerBlock).map fun thread =>
          Control.run body {localState with context := some ⟨grid, ⟨block, thread⟩⟩}) caller) =
      .parallel (grid.threads Stdlib.functions body (storeState localState.store)
        (memoryEnv localState)) (storeState caller.store) := by
  have env (ctx : Option ThreadContext) : memoryEnv {localState with context := ctx} = memoryEnv localState := rfl
  simp [abstractControl, Grid.threads, List.map_map, Function.comp_def, env]

theorem launch_grid_refines
    (located : storeState caller.store name = .grid grid) (bounded : grid.Bounded) :
    LocalStep (abstractControl (.run (.parallelFor name body []) caller)) heap
      (abstractControl (.parallel ((List.finRange grid.blockCount).map fun block =>
        (List.finRange grid.threadsPerBlock).map fun thread =>
          Control.run body {caller with context := some ⟨grid, ⟨block, thread⟩⟩}) caller)) heap := by
  rw [grid_entry]
  simp only [abstractControl]
  exact .parallelLaunch located bounded

theorem allocate_grid_refines {layout : SharedLayout} {launched : Local}
    (located : storeState caller.store name = .grid grid) (bounded : grid.Bounded)
    (nonempty : declarations ≠ [])
    (evaluated : SharedDecl.evaluate declarations (storeState caller.store) = some sizes)
    (matching : layout.Matches sizes) (fresh : layout.Fresh heap)
    (stores : storeState launched.store = storeState caller.store)
    (memories : memoryEnv launched = layout.memories (memoryEnv caller)) :
    LocalStep (abstractControl (.run (.parallelFor name body declarations) caller)) heap
      (abstractControl (.sharedScope (layout.cells grid)
        (.parallel ((List.finRange grid.blockCount).map fun block =>
          (List.finRange grid.threadsPerBlock).map fun thread =>
            Control.run body {launched with context := some ⟨grid, ⟨block, thread⟩⟩}) caller)))
      (heap.allocate (layout.cells grid) (fun _ => 0)) := by
  have entry := grid_entry grid body launched caller
  simp only [abstractControl] at entry ⊢
  rw [entry, stores, memories]
  exact .parallelAllocate located bounded nonempty evaluated matching fresh

theorem thread_step_refines (block : blocks[bi]? = some threads)
    (thread : threads[ti]? = some active)
    (step : LocalStep (abstractControl active) heap (abstractControl next) final) :
    LocalStep (abstractControl (.parallel blocks caller)) heap
      (abstractControl (threadResult blocks caller bi ti ⟨next, cells⟩).control) final := by
  have selected := List.getElem!_of_getElem? block
  obtain ⟨before, after, original, update⟩ := split_index block
  obtain ⟨left, right, originalThread, updateThread⟩ := split_index thread
  simp only [threadResult, selected, update, updateThread]
  simpa [abstractControl, original, originalThread, List.map_append] using
    LocalStep.parallelThread (caller := storeState caller.store)
      (before.map (List.map abstractControl)) (after.map (List.map abstractControl))
      (left.map abstractControl) (right.map abstractControl) step

theorem completed_abstract {control : Control} (completed : control.completed = true) :
    ∃ result, abstractControl control = .done result := by
  cases control with
  | run stmt l => cases stmt <;> simp_all [Control.completed, abstractControl]
  | _ => simp_all [Control.completed, abstractControl]

private theorem completed_threads {threads : List Control} (completed : threads.all Control.completed = true) :
    ∃ results : List Outcome, threads.map abstractControl = results.map ThreadState.done := by
  induction threads with
  | nil => exact ⟨[], rfl⟩
  | cons thread rest ih =>
    simp only [List.all_cons, Bool.and_eq_true] at completed
    obtain ⟨result, same⟩ := completed_abstract completed.1
    obtain ⟨results, tail⟩ := ih completed.2
    exact ⟨result :: results, by simp [same, tail]⟩

theorem parallel_done_refines
    (completed : blocks.all (fun threads => threads.all Control.completed) = true) :
    LocalStep (abstractControl (.parallel blocks caller)) heap
      (abstractControl (.finished blocks caller)) heap := by
  have outcomes : ∃ results : List (List Outcome), blocks.map (List.map abstractControl) = results.map (List.map ThreadState.done) := by
    induction blocks with
    | nil => exact ⟨[], rfl⟩
    | cons threads rest ih =>
      simp only [List.all_cons, Bool.and_eq_true] at completed
      obtain ⟨results, same⟩ := completed_threads completed.1
      obtain ⟨tails, tail⟩ := ih completed.2
      exact ⟨results :: tails, by simp [same, tail]⟩
  obtain ⟨results, same⟩ := outcomes
  simp only [abstractControl, same]
  exact .parallelDone results

theorem shared_done_refines (represented : RepresentsHeap heap abstractHeap)
    (completed : active.completed = true) :
    RepresentsHeap (release heap cells) (abstractHeap.release cells) ∧
      LocalStep (abstractControl (.sharedScope cells active)) abstractHeap
        (abstractControl active) (abstractHeap.release cells) := by
  obtain ⟨result, same⟩ := completed_abstract completed
  refine ⟨release_represents represented cells, ?_⟩
  simp only [abstractControl, same]
  exact .sharedDone

theorem shared_abort_refines (represented : RepresentsHeap heap abstractHeap) :
    RepresentsHeap (release heap cells) (abstractHeap.release cells) ∧
      LocalStep (abstractControl (.sharedScope cells .abort)) abstractHeap
        (abstractControl .abort) (abstractHeap.release cells) :=
  ⟨release_represents represented cells, by simpa [abstractControl] using
    (LocalStep.sharedAbort (cells := cells) (heap := abstractHeap))⟩

/-- Concrete barrier offers preserve the certificate model's labeled offer.
Offers themselves consume no transition and leave the heap untouched. -/
theorem offer_refines (h : offer c = some (label, next)) :
    next ≠ .abort ∧ (∀ values, next ≠ .returned values) ∧
      Offers (abstractControl c) label (abstractControl next) := by
  cases c with
  | run stmt l =>
    cases stmt with
    | barrier n =>
      simp only [offer, Option.some.injEq, Prod.mk.injEq] at h
      obtain ⟨rfl, rfl⟩ := h
      exact ⟨(by intro h; cases h), (by intro vs h; cases h),
        by simpa [abstractControl] using
          (Offers.barrier (fs := Stdlib.functions) (label := n)
            (s := storeState l.store) (env := memoryEnv l) (ctx := l.context))⟩
    | _ => simp [offer] at h
  | sequence active b l =>
    cases ho : offer active with
    | none => simp [offer, ho] at h
    | some pair =>
      obtain ⟨n, result⟩ := pair
      have ih := offer_refines ho
      simp only [offer, ho, Option.map_some, Option.some.injEq, Prod.mk.injEq] at h
      obtain ⟨rfl, rfl⟩ := h
      have frame : sequence result b l = .sequence result b l := by
        cases result <;> simp_all [sequence]
      rw [frame]
      refine ⟨(by intro h; cases h), (by intro vs h; cases h), ?_⟩
      simpa [abstractControl] using Offers.sequence ih.2.2
  | _ => simp [offer] at h
termination_by sizeOf c

/-- Uniform concrete offers are exactly the premises needed by the proof
model's collective release rule. -/
theorem all_offers_refine {threads : List Control}
    (available : (threads.map offer).all Option.isSome = true)
    (labels : (threads.map offer).all (fun x => x.get!.1 == label) = true) :
    AllOffer label (threads.map abstractControl)
      ((threads.map offer).map fun x => abstractControl x.get!.2) := by
  induction threads with
  | nil => exact .nil
  | cons thread rest ih =>
    simp only [List.map_cons, List.all_cons, Bool.and_eq_true] at available labels
    cases offered : offer thread with
    | none => simp [offered] at available
    | some pair =>
      obtain ⟨n, next⟩ := pair
      have equal : n = label := by simpa [offered] using labels.1
      subst n
      simpa [offered] using AllOffer.cons (offer_refines offered).2.2 (ih available.2 labels.2)

theorem release_block_refines {threads : List Control}
    (available : (threads.map offer).all Option.isSome = true)
    (labels : (threads.map offer).all (fun x => x.get!.1 == label) = true)
    (nonempty : threads ≠ []) :
    LocalStep (abstractControl (.parallel (before ++ threads :: after) caller)) heap
      (abstractControl (.parallel
        (before ++ ((threads.map offer).map fun x => x.get!.2) :: after) caller)) heap := by
  have offered := all_offers_refine available labels
  have oldNonempty : threads.map abstractControl ≠ [] := by simpa using nonempty
  have newNonempty : ((threads.map offer).map fun x => abstractControl x.get!.2) ≠ [] := by
    simpa using nonempty
  simpa [abstractControl, List.map_append, List.map_map, Function.comp_def] using
    LocalStep.parallelRelease (caller := storeState caller.store) (heap := heap)
      (before.map (List.map abstractControl)) (after.map (List.map abstractControl))
      offered oldNonempty newNonempty

theorem release_index_refines (block : blocks[index]? = some threads)
    (available : (threads.map offer).all Option.isSome = true)
    (labels : (threads.map offer).all (fun x => x.get!.1 == label) = true)
    (nonempty : threads ≠ []) :
    LocalStep (abstractControl (.parallel blocks caller)) heap
      (abstractControl (.parallel (blocks.set index ((threads.map offer).map fun x => x.get!.2)) caller)) heap := by
  obtain ⟨before, after, original, update⟩ := split_index block
  rw [update]
  simpa only [original] using
    (release_block_refines (before := before) (after := after) (caller := caller) (heap := heap)
      available labels nonempty)

end CatenaLean.Execution
