import CatenaLean.Semantics.Execution.Proofs.Progress

namespace CatenaLean.Execution
open Stdlib.Runtime

/-- The executable fragment uses the standard-library environment. This is a
syntax restriction checked by core, independent of Hoare validity. -/
def SupportedStmt : Stmt → Prop
  | .memAlloc .. | .memFree .. => False
  | .call _ name _ => ∃ f prior, Functions.resolve Stdlib.functions name = some (f, prior)
  | .seq first next | .ifThenElse _ first next => SupportedStmt first ∧ SupportedStmt next
  | .whileDo _ body | .parallelFor _ body _ => SupportedStmt body
  | _ => True

/-- Internal call frames retain the lookup and input-type facts checked at entry. -/
def SupportedControl : Control → Prop
  | .run stmt _ => SupportedStmt stmt
  | .sequence active following _ => SupportedControl active ∧ SupportedStmt following
  | .invoke _ name args _ => ∃ f prior, Functions.resolve Stdlib.functions name = some (f, prior) ∧
      args.map Value.type = f.signature.inputs.map Parameter.type
  | .callReturn _ name _ _ => ∃ f prior, Functions.resolve Stdlib.functions name = some (f, prior)
  | .parallel blocks _ => ∀ threads ∈ blocks, ∀ active ∈ threads, SupportedControl active
  | .sharedScope _ active => SupportedControl active
  | _ => True
termination_by c => sizeOf c
decreasing_by
  all_goals simp_wf
  all_goals try omega
  have h := List.sizeOf_lt_of_mem ‹_ ∈ blocks›
  have h' := List.sizeOf_lt_of_mem ‹_ ∈ _›
  omega

private def SupportedAction : Action → Prop
  | .stop => True
  | .next c => SupportedControl c.control
  | .context active resume => SupportedControl active.control ∧
      ∀ next, SupportedControl next.control → SupportedControl (resume next).control
  | .schedule blocks _ _ => ∀ threads ∈ blocks, ∀ active ∈ threads, SupportedControl active

private theorem unfold_supported (supported : SupportedControl c.control) :
    ∃ action, unfold c = .ok action ∧ SupportedAction action := by
  obtain ⟨control, cells⟩ := c
  cases control with
  | run stmt caller =>
    simp only [SupportedControl] at supported
    cases stmt with
    | call destinations name args =>
      obtain ⟨f, prior, lookup⟩ := supported
      simp only [unfold, operation, lookup, bind, Except.bind, Pure.pure, Except.pure]
      repeat first | split | (refine ⟨_, rfl, ?_⟩)
      all_goals simp_all [SupportedAction, SupportedControl]
    | parallelFor name body declarations =>
      simp only [unfold, bind, Except.bind, Pure.pure, Except.pure]
      repeat first | split | (refine ⟨_, rfl, ?_⟩)
      all_goals simp_all [SupportedAction, SupportedControl, SupportedStmt, List.mem_map]
    | _ =>
      simp only [unfold, bind, Except.bind, Pure.pure, Except.pure]
      repeat first | split | (refine ⟨_, rfl, ?_⟩)
      all_goals simp_all [SupportedAction, SupportedControl, SupportedStmt, sequence]
  | invoke destinations name args caller =>
    simp only [SupportedControl] at supported
    obtain ⟨f, prior, lookup, typed⟩ := supported
    obtain ⟨result, computed⟩ := invoke_supported lookup typed
    cases result <;> simp [unfold, computed, SupportedAction, SupportedControl,
      bind, Except.bind, Pure.pure, Except.pure]
    exact ⟨f, prior, lookup⟩
  | callReturn destinations name values caller =>
    simp only [SupportedControl] at supported
    obtain ⟨f, prior, lookup⟩ := supported
    simp only [unfold, operation, lookup, bind, Except.bind, Pure.pure, Except.pure]
    split <;> simp [SupportedAction, SupportedControl]
  | sequence active following caller =>
    simp only [SupportedControl] at supported
    cases active <;> simp only [unfold, Pure.pure, Except.pure]
    all_goals simp_all [SupportedAction, SupportedControl, sequence]
    exact supported.1
  | sharedScope removed active =>
    simp only [SupportedControl] at supported
    cases active <;> simp only [unfold, Pure.pure, Except.pure]
    all_goals simp_all [SupportedAction, SupportedControl]
    exact supported
  | parallel blocks caller =>
    simp only [unfold, Pure.pure, Except.pure]
    split
    · simp [SupportedAction, SupportedControl]
    · split <;> simp_all [SupportedAction, SupportedControl]
      exact supported
  | _ => simp [unfold, SupportedAction, SupportedControl, Pure.pure, Except.pure]

private theorem offer_supported (computed : offer c = some (label, next))
    (supported : SupportedControl c) : SupportedControl next := by
  cases c with
  | run stmt caller =>
    cases stmt <;> simp only [offer] at computed
    all_goals try contradiction
    cases computed
    simp [SupportedControl]
  | sequence active following caller =>
    simp only [SupportedControl] at supported
    cases inner : offer active with
    | none => simp [offer, inner] at computed
    | some pair =>
      obtain ⟨label', resumed⟩ := pair
      have safe := offer_supported inner supported.1
      simp [offer, inner, sequence] at computed
      obtain ⟨rfl, rfl⟩ := computed
      simpa only [SupportedControl] using And.intro safe supported.2
  | _ => simp [offer] at computed
termination_by sizeOf c

private theorem releases_supported (chosen : next ∈ releases blocks caller cells)
    (supported : ∀ threads ∈ blocks, ∀ active ∈ threads, SupportedControl active) :
    SupportedControl next.control := by
  unfold releases at chosen
  obtain ⟨index, inside, computed⟩ := List.mem_filterMap.mp chosen
  have bound : index < blocks.length := List.mem_range.mp inside
  have member : blocks[index]! ∈ blocks := by
    rw [List.getElem!_eq_getElem?_getD, List.getElem?_eq_getElem bound]
    exact List.getElem_mem bound
  dsimp only at computed
  split at computed
  next available =>
    split at computed
    next labels =>
      cases computed
      simp only [SupportedControl]
      intro threads block active thread
      rcases List.mem_or_eq_of_mem_set block with old | rfl
      · exact supported threads old active thread
      · obtain ⟨offered, offeredMember, rfl⟩ := List.mem_map.mp thread
        obtain ⟨original, originalMember, rfl⟩ := List.mem_map.mp offeredMember
        have present := List.all_eq_true.mp (Bool.and_eq_true_iff.mp available).2 _
          (List.mem_map.mpr ⟨original, originalMember, rfl⟩)
        cases h : offer original with
        | none => simp [h] at present
        | some pair =>
          simpa [h] using offer_supported h (supported _ member original originalMember)
    next => cases computed
  next => cases computed

private theorem threadResult_supported (block : blocks[bi]? = some threads)
    (supported : ∀ threads ∈ blocks, ∀ active ∈ threads, SupportedControl active)
    (nextSupported : SupportedControl next.control) :
    SupportedControl (threadResult blocks caller bi ti next).control := by
  simp only [threadResult, SupportedControl]
  intro chosen member active inside
  rcases List.mem_or_eq_of_mem_set member with old | rfl
  · exact supported chosen old active inside
  · rcases List.mem_or_eq_of_mem_set inside with old | rfl
    · rw [List.getElem!_of_getElem? block] at old
      exact supported threads (List.mem_of_getElem? block) active old
    · exact nextSupported

private theorem fold_max_seed (xs : List Nat) (seed : Nat) : seed ≤ xs.foldl max seed := by
  induction xs generalizing seed with
  | nil => exact Nat.le_refl _
  | cons x xs ih => exact Nat.le_trans (Nat.le_max_left _ _) (ih _)

private theorem fold_max_member {xs : List Nat} (member : x ∈ xs) : x ≤ xs.foldl max seed := by
  induction xs generalizing seed with
  | nil => simp at member
  | cons head tail ih =>
    rcases List.mem_cons.mp member with rfl | member
    · exact Nat.le_trans (Nat.le_max_right _ _) (fold_max_seed tail _)
    · exact ih member

private theorem context_depth
    (rule : unfold configuration = .ok (.context active resume)) :
    controlDepth active.control < controlDepth configuration.control := by
  obtain ⟨control, cells⟩ := configuration
  cases control
  all_goals
    simp only [unfold, bind, Except.bind, Pure.pure, Except.pure] at rule
    repeat first
      | cases rule
      | (split at rule <;> try simp only [bind, Except.bind, Pure.pure, Except.pure] at rule)
    all_goals simp only [controlDepth]; omega

private theorem participant_depth (block : threads ∈ blocks) (thread : active ∈ threads) :
    controlDepth active < controlDepth (.parallel blocks caller) := by
  have inner := fold_max_member (seed := 0) (List.mem_map.mpr ⟨active, thread, rfl⟩ : controlDepth active ∈ threads.map controlDepth)
  have outer := fold_max_member (seed := 0) (List.mem_map.mpr ⟨threads, block, rfl⟩ :
    (threads.map controlDepth).foldl max 0 ∈ blocks.map (fun ts => (ts.map controlDepth).foldl max 0))
  simp only [controlDepth]
  omega

private theorem scan_supported {f : α → Except String (Option β)} {xs : List α} {P : β → Prop}
    (supported : ∀ x ∈ xs, ∃ result, f x = .ok result ∧
      ∀ next, result = some next → P next) :
    ∃ result, firstRunnable f xs = .ok result ∧
      ∀ index next, result = some (index,next) → P next := by
  induction xs with
  | nil => exact ⟨none, rfl, by intros; contradiction⟩
  | cons head tail ih =>
    obtain ⟨result, computed, safe⟩ := supported head (by simp)
    cases result with
    | some next =>
      refine ⟨some (0,next), by simp [firstRunnable, computed], ?_⟩
      intro index other same
      cases same
      exact safe next rfl
    | none =>
      obtain ⟨result, scanned, safeTail⟩ := ih (fun x member => supported x (by simp [member]))
      cases result with
      | none => exact ⟨none, by simp [firstRunnable, computed, scanned, Except.map], by intros; contradiction⟩
      | some pair =>
        obtain ⟨index,next⟩ := pair
        refine ⟨some (index+1,next), by simp [firstRunnable, computed, scanned, Except.map], ?_⟩
        intro otherIndex other same
        cases same
        exact safeTail index next rfl

/-- The structural traversal bound suffices for every supported configuration.
Successful transitions preserve the internal call-frame invariant. -/
theorem advance_supported (supported : SupportedControl c.control)
    (depth : controlDepth c.control ≤ fuel) :
    ∃ result, advance fuel c = .ok result ∧
      ∀ next, result = some next → SupportedControl next.control := by
  induction fuel generalizing c with
  | zero =>
    have positive : 0 < controlDepth c.control := by
      cases c.control <;> simp [controlDepth]
    omega
  | succ fuel ih =>
    obtain ⟨action, rule, safe⟩ := unfold_supported supported
    cases action with
    | stop => exact ⟨none, by simp [advance, rule], by intros; contradiction⟩
    | next next =>
      exact ⟨some next, by simp [advance, rule], by intro other same; cases same; exact safe⟩
    | context active resume =>
      have lower := context_depth rule
      obtain ⟨result, computed, preserved⟩ := ih safe.1 (by omega)
      cases result with
      | none => exact ⟨none, by simp [advance, rule, computed, Except.map], by intros; contradiction⟩
      | some next =>
        refine ⟨some (resume next), by simp [advance, rule, computed, Except.map], ?_⟩
        intro other same
        cases same
        exact safe.2 next (preserved next rfl)
    | schedule blocks caller cells =>
      cases schedule_shape rule
      have participant : ∀ threads ∈ blocks, ∀ active ∈ threads,
          ∃ result, advance fuel ⟨active,cells⟩ = .ok result ∧
            ∀ next, result = some next → SupportedControl next.control := by
        intro threads block active member
        have lower := participant_depth (caller := caller) block member
        exact ih (safe threads block active member) (by
          change controlDepth active ≤ fuel
          change controlDepth (.parallel blocks caller) ≤ fuel + 1 at depth
          omega)
      have blockScan : ∀ threads ∈ blocks, ∃ result,
          firstRunnable (fun t => advance fuel ⟨t,cells⟩) threads = .ok result ∧
          ∀ pair, result = some pair → SupportedControl pair.2.control := by
        intro threads block
        obtain ⟨result, computed, preserved⟩ := scan_supported (participant threads block)
        exact ⟨result, computed, fun pair same => preserved pair.1 pair.2 same⟩
      obtain ⟨result, scanned, preserved⟩ := scan_supported blockScan
      cases result with
      | some pair =>
        obtain ⟨bi,ti,next⟩ := pair
        obtain ⟨threads, block, computed⟩ := firstRunnable_some scanned
        refine ⟨some (threadResult blocks caller bi ti next), by simp [advance, rule, scanned], ?_⟩
        intro other same
        cases same
        exact threadResult_supported block safe (preserved bi (ti,next) rfl)
      | none =>
        refine ⟨(releases blocks caller cells).head?, by simp [advance, rule, scanned], ?_⟩
        intro next selected
        exact releases_supported (List.mem_of_head? selected) safe

/-- All configurations in the executable fragment have a computed successor
answer; the recursion depth is derived from the control, not a caller fuel limit. -/
theorem successor_supported (supported : SupportedControl c.control) :
    ∃ result, successor c = .ok result ∧
      ∀ next, result = some next → SupportedControl next.control :=
  advance_supported supported (Nat.le_refl _)

end CatenaLean.Execution
