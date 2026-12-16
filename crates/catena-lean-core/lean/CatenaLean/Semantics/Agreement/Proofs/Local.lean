import CatenaLean.Logic.RaceFreedom
import CatenaLean.Stdlib.Proofs.Determinism

namespace CatenaLean

/-- The standard-library instance of the function environment, throughout frames. -/
def ThreadState.Standard : ThreadState → Prop
  | .run fs _ _ _ _ => fs = Stdlib.functions
  | .sequence active fs _ _ _ => active.Standard ∧ fs = Stdlib.functions
  | .invoke f _ _ => f ∈ Stdlib.functions
  | .callFrame active _ _ _ | .sharedScope _ active => active.Standard
  | .parallel blocks _ => ∀ threads ∈ blocks, ∀ active ∈ threads, active.Standard
  | _ => True
termination_by state => sizeOf state
decreasing_by
  all_goals simp_wf
  all_goals try omega
  have h := List.sizeOf_lt_of_mem ‹_ ∈ blocks›
  have h' := List.sizeOf_lt_of_mem ‹_ ∈ _›
  omega

private theorem stdlib_no_fault (member : f ∈ Stdlib.functions)
    (allowed : f.Allows args values) (failed : f.Fails args) : False := by
  obtain ⟨inputs, outputs, inputEq, _, _, post⟩ := allowed
  obtain ⟨other, otherEq, fault⟩ := failed
  have same := Values.toList_injective (inputEq.trans otherEq.symm)
  subst other
  simp only [Stdlib.functions, List.mem_cons, List.not_mem_nil, or_false] at member
  rcases member with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl
  all_goals try exact fault
  repeat (cases ‹Values _›)
  simp [Stdlib.makeGrid, Values.get, parameterType, Grid.Bounded, Grid.valid] at post fault
  grind

@[simp] private theorem no_done_step : ¬ LocalStep (.done result) heap next final := by
  intro step; cases step
@[simp] private theorem no_abort_step : ¬ LocalStep .abort heap next final := by
  intro step; cases step

/-- Local kernel control is deterministic; scheduling is the only remaining
choice in the fixed-block fragment. Native calls use their actual behavior. -/
theorem LocalStep.kernel_deterministic
    (left : LocalStep state heap l hl) (right : LocalStep state heap r hr)
    (kernel : state.Kernel) (standard : state.Standard) : l = r ∧ hl = hr := by
  induction left generalizing r hr with
  | invokeExternal implementation allowed =>
    simp only [ThreadState.Standard] at standard
    cases right with
    | invokeDefined defined => simp_all
    | invokeExternal _ other =>
      exact ⟨congrArg (ThreadState.done ∘ Outcome.returned)
        (Stdlib.functions_deterministic standard allowed other), rfl⟩
    | invokeExternalFault _ failed => exact False.elim (stdlib_no_fault standard allowed failed)
  | invokeExternalFault implementation failed =>
    simp only [ThreadState.Standard] at standard
    cases right with
    | invokeDefined defined => simp_all
    | invokeExternal _ allowed => exact False.elim (stdlib_no_fault standard allowed failed)
    | invokeExternalFault _ _ => exact ⟨rfl,rfl⟩
  | invokeDefined implementation =>
    simp only [ThreadState.Standard] at standard
    have external := Stdlib.functions_external _ standard
    rw [implementation] at external
    contradiction
  | sequenceStep inner ih =>
    simp only [ThreadState.Kernel, ThreadState.Standard] at kernel standard
    cases right with
    | sequenceStep other =>
      obtain ⟨rfl,rfl⟩ := ih other kernel.1 standard.1
      exact ⟨rfl,rfl⟩
    | sequenceDone | sequenceReturn | sequenceAbort => simp_all
  | callStep inner ih =>
    simp only [ThreadState.Kernel, ThreadState.Standard] at kernel standard
    cases right with
    | callStep other =>
      obtain ⟨rfl,rfl⟩ := ih other kernel standard
      exact ⟨rfl,rfl⟩
    | callReturn | callReturnFault | callFallthrough | callAbort => simp_all
  | _ =>
    simp only [ThreadState.Kernel, KernelFragment] at kernel
    all_goals try contradiction
    all_goals cases right <;> simp_all [ThreadState.Kernel, KernelFragment, ThreadState.Standard]
    all_goals grind

theorem LocalStep.kernel_standard (step : LocalStep state heap next final)
    (kernel : state.Kernel) (standard : state.Standard) : next.Standard := by
  induction step with
  | call lookup _ _ _ _ _ =>
    simp only [ThreadState.Standard] at standard ⊢
    rw [standard] at lookup
    exact Functions.resolve_mem lookup
  | sequenceStep inner ih =>
    simp only [ThreadState.Kernel, ThreadState.Standard] at kernel standard ⊢
    exact ⟨ih kernel.1 standard.1, standard.2⟩
  | callStep inner ih =>
    simp only [ThreadState.Kernel, ThreadState.Standard] at kernel standard ⊢
    exact ih kernel standard
  | invokeDefined implementation =>
    simp only [ThreadState.Kernel] at kernel
    rw [implementation] at kernel
    contradiction
  | _ => simp_all [ThreadState.Kernel, KernelFragment, ThreadState.Standard]

/-- The sequential fragment, including standard-library calls, has a unique
interleaving result. Parallel scheduling needs the separate commuting-step proof. -/
theorem Total.kernel_unique (total : Total post state heap)
    (kernel : state.Kernel) (standard : state.Standard)
    (left : LocalSteps state heap (.done l) hl) (right : LocalSteps state heap (.done r) hr) :
    l = r ∧ hl = hr := by
  induction total generalizing l hl r hr with
  | done held =>
    obtain ⟨_, left⟩ := left
    obtain ⟨_, right⟩ := right
    obtain ⟨_, lEq, hEq⟩ := left.done
    obtain ⟨_, rEq, kEq⟩ := right.done
    exact ⟨ThreadState.done.inj (lEq.trans rEq.symm), hEq.trans kEq.symm⟩
  | step progress all ih =>
    obtain ⟨_, left⟩ := left
    obtain ⟨_, right⟩ := right
    cases left with
    | refl => obtain ⟨_, _, step⟩ := progress; cases step
    | cons left restLeft =>
      cases right with
      | refl => cases left
      | cons right restRight =>
        obtain ⟨rfl,rfl⟩ := left.kernel_deterministic right kernel standard
        exact ih _ _ left (left.kernel kernel) (left.kernel_standard kernel standard)
          ⟨_, restLeft⟩ ⟨_, restRight⟩

end CatenaLean
