import CatenaLean.Semantics.Certificates.Proofs.Results
import CatenaLean.Semantics.Agreement.Proofs.Initialization

namespace CatenaLean.Execution

/-- Every successful interleaving result in the sequential standard-library
fragment is the result of the deterministic executor. The converse is the
unrestricted `trace_refines` theorem. -/
theorem kernel_agreement (total : Total post (abstractControl c.control) heap)
    (kernel : (abstractControl c.control).Kernel)
    (standard : (abstractControl c.control).Standard)
    (represented : RepresentsHeap c.heap heap) (supported : SupportedControl c.control)
    (interleaving : LocalSteps (abstractControl c.control) heap (.done result) final) :
    ∃ last, Trace CanonicalStep c last ∧ last.control.terminal = some "halted" ∧
      abstractControl last.control = .done result ∧ RepresentsHeap last.heap final := by
  obtain ⟨last, value, _, trace, halted, done, _⟩ := completes total represented supported
  obtain ⟨actual, represented, steps⟩ := trace_refines trace represented
  rw [done] at steps
  obtain ⟨rfl,rfl⟩ := total.kernel_unique kernel standard steps interleaving
  exact ⟨last,trace,halted,done,represented⟩

/-- Supplement G.3, extended with standard-library calls: for a terminating,
race-free fixed block, every interleaving result is the deterministic execution
result. `completes` supplies existence and the certified postcondition;
`canonicalStep_deterministic` supplies uniqueness of execution itself. -/
theorem fixedBlock_agreement (total : Total post (abstractControl c.control) heap)
    (fragment : FixedBlock (abstractControl c.control))
    (safe : RaceFree (abstractControl c.control) heap)
    (represented : RepresentsHeap c.heap heap) (supported : SupportedControl c.control)
    (interleaving : LocalSteps (abstractControl c.control) heap (.done result) final) :
    ∃ last, Trace CanonicalStep c last ∧ last.control.terminal = some "halted" ∧
      abstractControl last.control = .done result ∧ RepresentsHeap last.heap final := by
  obtain ⟨last, value, _, trace, halted, done, _⟩ := completes total represented supported
  obtain ⟨actual, represented, steps⟩ := trace_refines trace represented
  rw [done] at steps
  obtain ⟨rfl,rfl⟩ := total.fixedBlock_unique fragment safe steps interleaving
  exact ⟨last,trace,halted,done,represented⟩

/-- The same agreement from the DSL launch, including expansion into threads. -/
theorem singleBlock_agreement
    (entry : abstractControl c.control =
      .run Stdlib.functions (.parallelFor name command []) store env context)
    (total : Total post (abstractControl c.control) heap)
    (safe : RaceFree (abstractControl c.control) heap)
    (lookup : store name = .grid grid) (bounded : grid.Bounded) (single : grid.blockCount = 1)
    (body : KernelFragment command Stdlib.functions)
    (represented : RepresentsHeap c.heap heap) (supported : SupportedControl c.control)
    (interleaving : LocalSteps (abstractControl c.control) heap (.done result) final) :
    ∃ last, Trace CanonicalStep c last ∧ last.control.terminal = some "halted" ∧
      abstractControl last.control = .done result ∧ RepresentsHeap last.heap final := by
  obtain ⟨last, value, _, trace, halted, done, _⟩ := completes total represented supported
  obtain ⟨actual, represented, steps⟩ := trace_refines trace represented
  rw [done] at steps
  rw [entry] at total safe steps interleaving
  obtain ⟨rfl,rfl⟩ := total.singleBlock_unique safe lookup bounded single body steps interleaving
  exact ⟨last,trace,halted,done,represented⟩

/-- Initialization evidence connects arbitrary initial bytes directly to the
executor's chosen bytes. The allocation layout and initial controls are fixed;
the other interleaving may use a different schedule. -/
theorem initialized_fixedBlock_agreement
    (total : Total post (abstractControl c.control) heap)
    (fragment : FixedBlock (abstractControl c.control))
    (safe : RaceFree (abstractControl c.control) heap)
    (represented : RepresentsHeap c.heap heap) (supported : SupportedControl c.control)
    (initialized : InitializedTrace known (abstractControl c.control) other after (.done result) final)
    (agrees : Heap.AgreesOn known other heap) :
    ∃ last actual, Trace CanonicalStep c last ∧ last.control.terminal = some "halted" ∧
      abstractControl last.control = .done result ∧ RepresentsHeap last.heap actual ∧
      Heap.AgreesOn after final actual := by
  obtain ⟨last, value, _, trace, halted, done, _⟩ := completes total represented supported
  obtain ⟨actual, represented, steps⟩ := trace_refines trace represented
  rw [done] at steps
  obtain ⟨rfl, related⟩ := initialized.fixedBlock_agreement agrees fragment total safe steps
  exact ⟨last,actual,trace,halted,done,represented,related⟩

end CatenaLean.Execution

namespace CatenaLean.Certification
open Execution

/-- A certificate for a one-block DSL launch gives agreement from its actual ABI
entry. The executor consumes the same body and arguments as the certified program. -/
theorem ProgramCertificate.singleBlock_agreement {program : Stdlib.Program}
    {post : ABIArguments program.parameters → Outcome → Heap → Prop}
    (certificate : ProgramCertificate program.toProgram (ABI.precondition program.parameters) post)
    (supported : SupportedStmt program.body)
    (args : ABIArguments program.parameters) (valid : args.WellFormed)
    (bytes : Address → BitVec 8) (cells : Cells)
    (represented : RepresentsHeap cells (args.initialState bytes).heap)
    (shape : program.body = .parallelFor name command [])
    (lookup : args.store name = .grid grid) (bounded : grid.Bounded) (single : grid.blockCount = 1)
    (body : KernelFragment command Stdlib.functions)
    (interleaving : LocalSteps (program.toProgram.run args (args.initialState bytes))
      (args.initialState bytes).heap (.done result) final) :
    ∃ last, Trace CanonicalStep (program.toExecution.initialize args.values.toList cells) last ∧
      last.control.terminal = some "halted" ∧ abstractControl last.control = .done result ∧
      RepresentsHeap last.heap final := by
  have entry := certificate.execution_entry args valid bytes cells represented
  have context : (Local.ofArguments program.parameters args.values.toList).context = none := rfl
  have same : abstractControl (program.toExecution.initialize args.values.toList cells).control =
      program.toProgram.run args (args.initialState bytes) := by
    simp only [Stdlib.Program.toExecution, Execution.Program.initialize, abstractControl,
      store_ofArguments, memories_ofArguments, context, ABIArguments.store,
      Program.run, Stdlib.Program.toProgram, ABIArguments.initialState]
  have launch : abstractControl (program.toExecution.initialize args.values.toList cells).control =
      .run Stdlib.functions (.parallelFor name command []) args.store
        (MemoryEnv.bindArgs program.parameters args.values.toList) none := by
    rw [same]
    simp [Program.run, Stdlib.Program.toProgram, ABIArguments.initialState, shape]
  apply Execution.singleBlock_agreement launch entry.2.1 entry.2.2 lookup bounded single body entry.1
  · simpa [Execution.Program.initialize, Stdlib.Program.toExecution, SupportedControl] using supported
  · simpa only [same] using interleaving

end CatenaLean.Certification
