import CatenaLean.Semantics.Agreement.Proofs.Block

namespace CatenaLean

/-- Two heaps may disagree on bytes that have not yet been initialized. Their
allocation domains and all initialized reads agree. -/
def Heap.AgreesOn (known : Address → Prop) (left right : Heap) : Prop :=
  left.domain = right.domain ∧ ∀ a, known a → left.read a = right.read a

private theorem agrees_write (agrees : Heap.AgreesOn known heap other)
    (written : heap.write a byte = some final) :
    ∃ result, other.write a byte = some result ∧
      Heap.AgreesOn (fun b => b = a ∨ known b) final result := by
  unfold Heap.write at written
  split at written
  next present =>
    cases written
    have present' : a ∈ other.domain := by simpa [← agrees.1] using present
    let result : Heap := {other with value := fun b => if b = a then byte else other.value b}
    refine ⟨result, by simp [result, Heap.write, present'], agrees.1, ?_⟩
    intro b initialized
    rcases initialized with rfl | initialized
    · simp [result, Heap.read, present, present']
    · by_cases same : b = a
      · subst b; simp [result, Heap.read, present, present']
      · simpa [result, Heap.read, same] using agrees.2 b initialized
  next => cases written

private theorem agrees_release (agrees : Heap.AgreesOn known heap other) :
    Heap.AgreesOn known (heap.release cells) (other.release cells) := by
  refine ⟨congrArg (List.filter (fun a => decide (a ∉ cells))) agrees.1, ?_⟩
  intro a initialized
  by_cases member : a ∈ cells
  · simp [Heap.read_release_removed member]
  · simpa [Heap.read_release_other member] using agrees.2 a initialized

/-- A kernel step observes only its enabled reads. -/
theorem LocalStep.replay_initialized_reads (step : LocalStep state heap next final)
    (kernel : state.Kernel)
    (initialized : ∀ a, EnabledAccess state a false → known a)
    (agrees : Heap.AgreesOn known heap other) :
    ∃ result, LocalStep state other next result ∧ Heap.AgreesOn known final result := by
  induction step generalizing other with
  | read located found =>
    exact ⟨other, .read located ((agrees.2 _ (initialized _ (.read located))).symm.trans found), agrees⟩
  | write located evaluated written =>
    obtain ⟨result, written, related⟩ := agrees_write agrees written
    exact ⟨result, .write located evaluated written, related.1, fun a h => related.2 a (.inr h)⟩
  | readFault failed =>
    refine ⟨other, .readFault ?_, agrees⟩
    rcases failed with absent | ⟨a, located, missing⟩
    · exact .inl absent
    · refine .inr ⟨a, located, ?_⟩
      simpa only [Heap.read, ← agrees.1, ite_eq_right_iff, Option.some_ne_none, imp_false] using missing
  | @writeFault fs location value store env context current failed =>
    refine ⟨other, .writeFault ?_, agrees⟩
    rintro ⟨a, byte, result, located, evaluated, written⟩
    have present : a ∈ current.domain := by
      unfold Heap.write at written
      split at written
      · simpa [agrees.1] using ‹a ∈ other.domain›
      · cases written
    exact failed ⟨a,byte,
      {current with value := fun b => if b = a then byte else current.value b},
      located,evaluated,by simp [Heap.write,present]⟩
  | sequenceStep inner ih =>
    obtain ⟨result, replay, related⟩ := ih kernel.1 (fun a h => initialized a (.sequence h)) agrees
    exact ⟨result,.sequenceStep replay,related⟩
  | callStep inner ih =>
    obtain ⟨result, replay, related⟩ := ih kernel (fun a h => initialized a (.callFrame h)) agrees
    exact ⟨result,.callStep replay,related⟩
  | _ =>
    simp only [ThreadState.Kernel, KernelFragment] at kernel
    all_goals try contradiction
    all_goals refine ⟨other, ?_, agrees⟩
    all_goals constructor <;> assumption

/-- Ghost initialization evidence attached to ordinary interleaving transitions.
`command` checks reads; `write` additionally records a newly initialized byte.
The remaining constructors only propagate this evidence through existing frames
and scheduling. This relation does not change `LocalStep` or certificate validity.
It describes a region after its shared allocation, without nested allocations. -/
inductive InitializedStep : (Address → Prop) → ThreadState → Heap →
    (Address → Prop) → ThreadState → Heap → Prop where
  | command (step : LocalStep state heap next final) (kernel : state.Kernel)
      (reads : ∀ a, EnabledAccess state a false → known a) :
      InitializedStep known state heap known next final
  | write (located : location.eval env s ctx = some address)
      (evaluated : value.eval s ctx = some (.u8 byte))
      (written : heap.write address byte = some final) :
      InitializedStep known (.run fs (.write location value) s env ctx) heap
        (fun a => a = address ∨ known a) (.done (.normal s)) final
  | sequence (inner : InitializedStep known active heap after next final) :
      InitializedStep known (.sequence active fs c env ctx) heap after (.sequence next fs c env ctx) final
  | call (inner : InitializedStep known active heap after next final) :
      InitializedStep known (.callFrame active s dests outputs) heap after (.callFrame next s dests outputs) final
  | shared (inner : InitializedStep known active heap after next final) :
      InitializedStep known (.sharedScope cells active) heap after (.sharedScope cells next) final
  | sharedDone : InitializedStep known (.sharedScope cells (.done result)) heap
      known (.done result) (heap.release cells)
  | thread (before after : List (List ThreadState)) (left right : List ThreadState)
      (inner : InitializedStep known active heap updated next final) :
      InitializedStep known (.parallel (before ++ (left ++ active :: right) :: after) caller) heap
        updated (.parallel (before ++ (left ++ next :: right) :: after) caller) final
  | release (before after : List (List ThreadState))
      (offers : AllOffer label threads nexts) (ne : threads ≠ []) (ne' : nexts ≠ []) :
      InitializedStep known (.parallel (before ++ threads :: after) caller) heap known
        (.parallel (before ++ nexts :: after) caller) heap
  | finish (results : List (List Outcome)) :
      InitializedStep known (.parallel (results.map (List.map ThreadState.done)) caller) heap
        known (.done (.normal caller)) heap

/-- Initialization before reads along a trace of the authoritative semantics. -/
inductive InitializedTrace : (Address → Prop) → ThreadState → Heap →
    (Address → Prop) → ThreadState → Heap → Prop where
  | refl : InitializedTrace known state heap known state heap
  | cons : InitializedStep known first heap updated next middle →
      InitializedTrace updated next middle after last final →
      InitializedTrace known first heap after last final

theorem InitializedStep.step (initialized : InitializedStep known state heap after next final) :
    LocalStep state heap next final := by
  induction initialized with
  | command step _ _ => exact step
  | write located evaluated written => exact .write located evaluated written
  | sequence _ ih => exact .sequenceStep ih
  | call _ ih => exact .callStep ih
  | shared _ ih => exact .sharedStep ih
  | sharedDone => exact .sharedDone
  | thread before after left right _ ih => exact .parallelThread before after left right ih
  | release before after offers ne ne' => exact .parallelRelease before after offers ne ne'
  | finish results => exact .parallelDone results

theorem InitializedStep.monotone (initialized : InitializedStep known state heap after next final) :
    ∀ a, known a → after a := by
  induction initialized <;> simp_all

/-- Changing unread initial bytes does not change a selected transition. -/
theorem InitializedStep.replay (initialized : InitializedStep known state heap after next final)
    (agrees : Heap.AgreesOn known heap other) :
    ∃ result, LocalStep state other next result ∧ Heap.AgreesOn after final result := by
  induction initialized generalizing other with
  | command step kernel reads => exact step.replay_initialized_reads kernel reads agrees
  | write located evaluated written =>
    obtain ⟨result, written, related⟩ := agrees_write agrees written
    exact ⟨result,.write located evaluated written,related⟩
  | sequence inner ih =>
    obtain ⟨result, replay, related⟩ := ih agrees
    exact ⟨result,.sequenceStep replay,related⟩
  | call inner ih =>
    obtain ⟨result, replay, related⟩ := ih agrees
    exact ⟨result,.callStep replay,related⟩
  | shared inner ih =>
    obtain ⟨result, replay, related⟩ := ih agrees
    exact ⟨result,.sharedStep replay,related⟩
  | sharedDone => exact ⟨_,.sharedDone,agrees_release agrees⟩
  | thread before after left right inner ih =>
    obtain ⟨result, replay, related⟩ := ih agrees
    exact ⟨result,.parallelThread before after left right replay,related⟩
  | release before after offers ne ne' => exact ⟨_,.parallelRelease before after offers ne ne',agrees⟩
  | finish results => exact ⟨_,.parallelDone results,agrees⟩

theorem InitializedTrace.steps (trace : InitializedTrace known state heap after next final) :
    LocalSteps state heap next final := by
  induction trace with
  | refl => exact ⟨0,.refl⟩
  | cons step rest ih =>
    obtain ⟨n, tail⟩ := ih
    exact ⟨n+1,.cons step.step tail⟩

theorem InitializedTrace.monotone (trace : InitializedTrace known state heap after next final) :
    ∀ a, known a → after a := by
  induction trace with
  | refl => exact fun _ h => h
  | cons step rest ih => exact fun a h => ih a (step.monotone a h)

/-- A trace that initializes before reading is insensitive to the other bytes. -/
theorem InitializedTrace.replay (trace : InitializedTrace known state heap after next final)
    (agrees : Heap.AgreesOn known heap other) :
    ∃ result, LocalSteps state other next result ∧ Heap.AgreesOn after final result := by
  induction trace generalizing other with
  | refl => exact ⟨other,⟨0,.refl⟩,agrees⟩
  | cons step rest ih =>
    obtain ⟨middle,replay,related⟩ := step.replay agrees
    obtain ⟨result,⟨n,tail⟩,related⟩ := ih related
    exact ⟨result,⟨n+1,.cons replay tail⟩,related⟩

/-- Initialization removes dependence on the unknown bytes; race freedom removes
dependence on the schedule. The comparison heap can contain any initial bytes
outside `known`, provided the allocation layout is the same. -/
theorem InitializedTrace.fixedBlock_agreement
    (trace : InitializedTrace known state heap after (.done left) final)
    (agrees : Heap.AgreesOn known heap other) (fragment : FixedBlock state)
    (total : Total post state other) (safe : RaceFree state other)
    (run : LocalSteps state other (.done right) result) :
    left = right ∧ Heap.AgreesOn after final result := by
  obtain ⟨replayed, steps, related⟩ := trace.replay agrees
  obtain ⟨rfl,rfl⟩ := total.fixedBlock_unique fragment safe steps run
  exact ⟨rfl,related⟩

/-- Fresh allocation preserves the caller's initialized bytes, independently of
the values chosen for the new cells. No zero-initialization axiom is used. -/
theorem Heap.allocate_agrees {heap : Heap} (fresh : ∀ a ∈ cells, a ∉ heap.domain) :
    Heap.AgreesOn (fun a => a ∈ heap.domain)
      (heap.allocate cells initial) (heap.allocate cells otherInitial) := by
  refine ⟨rfl, ?_⟩
  intro a old
  rw [Heap.read_allocate_old fresh old, Heap.read_allocate_old fresh old]

/-- For a fixed allocation layout, initialization before reads gives the same
caller-visible bytes for every safe interleaving and every choice of initial
shared-memory contents. Fresh-name equivalence is a separate concern. -/
theorem InitializedTrace.allocated_block_agreement
    {heap : Heap}
    (trace : InitializedTrace (fun a => a ∈ heap.domain) state
      (heap.allocate cells initial) after (.done left) final)
    (fresh : ∀ a ∈ cells, a ∉ heap.domain) (fragment : FixedBlock state)
    (total : Total post state (heap.allocate cells otherInitial))
    (safe : RaceFree state (heap.allocate cells otherInitial))
    (run : LocalSteps state (heap.allocate cells otherInitial) (.done right) result) :
    left = right ∧ ∀ a ∈ heap.domain, (final.release cells).read a = (result.release cells).read a := by
  obtain ⟨equal, related⟩ := trace.fixedBlock_agreement (Heap.allocate_agrees fresh)
    fragment total safe run
  refine ⟨equal, ?_⟩
  intro a old
  have outside : a ∉ cells := fun member => fresh a member old
  rw [Heap.read_release_other outside, Heap.read_release_other outside]
  exact related.2 a (trace.monotone a old)

end CatenaLean
