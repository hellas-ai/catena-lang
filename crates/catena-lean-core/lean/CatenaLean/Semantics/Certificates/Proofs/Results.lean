import CatenaLean.Certification
import CatenaLean.Semantics.Execution.Proofs.Support
import CatenaLean.Semantics.Execution.Proofs.Trace

namespace CatenaLean

/-- Erase the certificate-side ABI witness, preserving exactly the program syntax
consumed by execution. -/
def Stdlib.Program.toExecution (program : Stdlib.Program) : Execution.Program :=
  ⟨program.parameters, program.body, some program.outputs⟩

end CatenaLean

namespace CatenaLean.Execution

/-- Finite execution traces preserve the heap representation and follow the
authoritative interleaving rules, one step at a time. -/
theorem trace_refines (steps : Trace CanonicalStep before after)
    (represented : RepresentsHeap before.heap heap) :
    ∃ final, RepresentsHeap after.heap final ∧
      LocalSteps (abstractControl before.control) heap (abstractControl after.control) final := by
  induction steps generalizing heap with
  | refl => exact ⟨heap, represented, 0, .refl⟩
  | cons step rest ih =>
    obtain ⟨middle, represents, transition⟩ := canonicalStep_interleaving step represented
    obtain ⟨final, represents, length, tail⟩ := ih represents
    exact ⟨final, represents, length + 1, .cons transition tail⟩

private def AbstractPrecedes (next before : ThreadState × Heap) : Prop :=
  LocalStep before.1 before.2 next.1 next.2

private theorem total_accessible (total : Total post state heap) :
    Acc AbstractPrecedes (state, heap) := by
  induction total with
  | done post =>
    refine .intro _ ?_
    intro next step
    cases step
  | step progress all ih =>
    refine .intro _ ?_
    intro next step
    exact ih next.1 next.2 step

private theorem lift_accessible (accessible : Acc AbstractPrecedes state) :
    ∀ c, abstractControl c.control = state.1 → RepresentsHeap c.heap state.2 →
      Acc (fun next before => CanonicalStep before next) c := by
  induction accessible with
  | intro state all ih =>
    obtain ⟨abstract, heap⟩ := state
    intro c same represented
    refine .intro c ?_
    intro next step
    obtain ⟨final, represents, transition⟩ := canonicalStep_interleaving step represented
    have descent : AbstractPrecedes (abstractControl next.control, final) (abstract, heap) := by
      simpa only [same, AbstractPrecedes] using transition
    exact ih (abstractControl next.control, final) descent next rfl represents

/-- Each execution step descends in the well-founded interleaving relation.
Progress is a separate obligation. -/
theorem execution_accessible (total : Total post (abstractControl c.control) heap)
    (represented : RepresentsHeap c.heap heap) :
    Acc (fun next before => CanonicalStep before next) c :=
  lift_accessible (total_accessible total) c rfl represented

theorem accessible_no_infinite
    (accessible : Acc (fun next before => CanonicalStep before next) c) :
    ¬ ∃ run : Nat → Configuration, run 0 = c ∧
      ∀ n, CanonicalStep (run n) (run (n + 1)) := by
  induction accessible with
  | intro c all ih =>
    rintro ⟨run, initial, steps⟩
    have first := steps 0
    rw [initial] at first
    exact ih (run 1) first ⟨fun n => run (n + 1), rfl, fun n => steps (n + 1)⟩

private theorem terminal_of_done (done : abstractControl c = .done result) :
    c.terminal = some "halted" := by
  have completed := completed_of_abstract done
  cases c <;> simp_all [Control.completed, Control.terminal]

private theorem completes_of_accessible
    (accessible : Acc (fun next before => CanonicalStep before next) c) :
    ∀ heap, Total post (abstractControl c.control) heap → RepresentsHeap c.heap heap →
      SupportedControl c.control →
      ∃ last result final, Trace CanonicalStep c last ∧
        last.control.terminal = some "halted" ∧ abstractControl last.control = .done result ∧
        RepresentsHeap last.heap final ∧ post result final := by
  induction accessible with
  | intro c all ih =>
    intro heap total represented supported
    obtain ⟨result, computed, preserved⟩ := successor_supported supported
    cases result with
    | none =>
      obtain ⟨result, done⟩ := no_blocking total computed
      refine ⟨c, result, heap, .refl, terminal_of_done done, done, represented, ?_⟩
      rw [done] at total
      exact total.finished
    | some next =>
      obtain ⟨middle, represents, transition⟩ := canonicalStep_interleaving computed represented
      obtain ⟨last, result, final, trace, rest⟩ :=
        ih next computed middle (total.advance transition) represents (preserved next rfl)
      exact ⟨last, result, final, .cons computed trace, rest⟩

/-- Total correctness of interleaving gives successful finite execution for
supported DSL programs, with the same certified postcondition. -/
theorem completes (total : Total post (abstractControl c.control) heap)
    (represented : RepresentsHeap c.heap heap) (supported : SupportedControl c.control) :
    ∃ last result final, Trace CanonicalStep c last ∧
      last.control.terminal = some "halted" ∧ abstractControl last.control = .done result ∧
      RepresentsHeap last.heap final ∧ post result final :=
  completes_of_accessible (execution_accessible total represented) heap total represented supported

end CatenaLean.Execution

namespace CatenaLean.Certification
open Execution

/-- Parameter binding represents exactly the initial interleaving state covered
by the checked certificate. -/
theorem ProgramCertificate.execution_entry {program : Stdlib.Program}
    {post : ABIArguments program.parameters → Outcome → Heap → Prop}
    (certificate : ProgramCertificate program.toProgram (ABI.precondition program.parameters) post)
    (args : ABIArguments program.parameters) (valid : args.WellFormed)
    (bytes : Address → BitVec 8) (cells : Cells)
    (represented : RepresentsHeap cells (args.initialState bytes).heap) :
    let entry := program.toExecution.initialize args.values.toList cells
    RepresentsHeap entry.heap (args.initialState bytes).heap ∧
      Total (post args) (abstractControl entry.control) (args.initialState bytes).heap ∧
      RaceFree (abstractControl entry.control) (args.initialState bytes).heap := by
  refine ⟨represented, ?_⟩
  obtain ⟨total, raceFree⟩ := certificate.call args valid bytes
  have context : (Local.ofArguments program.parameters args.values.toList).context = none := rfl
  simpa only [Stdlib.Program.toExecution, Execution.Program.initialize, abstractControl,
    store_ofArguments, memories_ofArguments, context, ABIArguments.store, Program.run, Stdlib.Program.toProgram, ABIArguments.initialState] using
    And.intro total raceFree



/-- Checked certificate guarantees hold at every execution-reachable state.
Heap representation ignores unobservable bytes outside the allocation domain. -/
theorem ProgramCertificate.execution_trace {program : Stdlib.Program}
    {post : ABIArguments program.parameters → Outcome → Heap → Prop}
    (certificate : ProgramCertificate program.toProgram (ABI.precondition program.parameters) post)
    (args : ABIArguments program.parameters) (valid : args.WellFormed)
    (bytes : Address → BitVec 8) (cells : Cells)
    (represented : RepresentsHeap cells (args.initialState bytes).heap)
    (trace : Trace CanonicalStep (program.toExecution.initialize args.values.toList cells) last) :
    ∃ final, RepresentsHeap last.heap final ∧
      Total (post args) (abstractControl last.control) final ∧
      RaceFree (abstractControl last.control) final := by
  have entry := certificate.execution_entry args valid bytes cells represented
  obtain ⟨final, represents, count, run⟩ := trace_refines trace entry.1
  refine ⟨final, represents, entry.2.1.trace run, ?_⟩
  intro length next final' tail
  exact entry.2.2 (length + count) next final' (run.trans tail)

/-- Every reachable execution state is free of modeled faults and conflicting
accesses, and every observed completion satisfies the certified postcondition. -/
theorem ProgramCertificate.execution_observations {program : Stdlib.Program}
    {post : ABIArguments program.parameters → Outcome → Heap → Prop}
    (certificate : ProgramCertificate program.toProgram (ABI.precondition program.parameters) post)
    (args : ABIArguments program.parameters) (valid : args.WellFormed)
    (bytes : Address → BitVec 8) (cells : Cells)
    (represented : RepresentsHeap cells (args.initialState bytes).heap)
    (trace : Trace CanonicalStep (program.toExecution.initialize args.values.toList cells) last) :
    ∃ final, RepresentsHeap last.heap final ∧ ¬ Races (abstractControl last.control) ∧
      last.control ≠ .abort ∧
      ∀ result, abstractControl last.control = .done result → post args result final := by
  obtain ⟨final, represents, total, raceFree⟩ :=
    certificate.execution_trace args valid bytes cells represented trace
  refine ⟨final, represents, raceFree.current, ?_, ?_⟩
  · intro aborted
    have impossible : Total (post args) .abort final := by
      simpa only [aborted, abstractControl] using total
    exact impossible.no_fault
  · intro result finished
    rw [finished] at total
    exact total.finished

/-- A certified initial configuration cannot have an infinite canonical run. -/
theorem ProgramCertificate.execution_no_infinite {program : Stdlib.Program}
    {post : ABIArguments program.parameters → Outcome → Heap → Prop}
    (certificate : ProgramCertificate program.toProgram (ABI.precondition program.parameters) post)
    (args : ABIArguments program.parameters) (valid : args.WellFormed)
    (bytes : Address → BitVec 8) (cells : Cells)
    (represented : RepresentsHeap cells (args.initialState bytes).heap) :
    ¬ ∃ run : Nat → Configuration,
      run 0 = program.toExecution.initialize args.values.toList cells ∧
      ∀ n, CanonicalStep (run n) (run (n + 1)) := by
  have entry := certificate.execution_entry args valid bytes cells represented
  have finite := accessible_no_infinite (execution_accessible entry.2.1 entry.1)
  rintro ⟨run, initial, steps⟩
  exact finite ⟨run, initial, steps⟩

/-- The accepted standard-library fragment executes to a certified result.
Core's call validator establishes the syntax support premise. -/
theorem ProgramCertificate.execution_result {program : Stdlib.Program}
    {post : ABIArguments program.parameters → Outcome → Heap → Prop}
    (certificate : ProgramCertificate program.toProgram (ABI.precondition program.parameters) post)
    (supported : SupportedStmt program.body)
    (args : ABIArguments program.parameters) (valid : args.WellFormed)
    (bytes : Address → BitVec 8) (cells : Cells)
    (represented : RepresentsHeap cells (args.initialState bytes).heap) :
    ∃ last result final,
      Trace CanonicalStep (program.toExecution.initialize args.values.toList cells) last ∧
      last.control.terminal = some "halted" ∧ abstractControl last.control = .done result ∧
      RepresentsHeap last.heap final ∧ post args result final := by
  have entry := certificate.execution_entry args valid bytes cells represented
  exact completes entry.2.1 entry.1 (by simpa [Program.initialize, Stdlib.Program.toExecution,
    SupportedControl] using supported)

end CatenaLean.Certification
