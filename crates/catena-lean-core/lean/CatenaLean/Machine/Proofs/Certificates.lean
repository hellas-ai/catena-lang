import CatenaLean.Machine
import CatenaLean.Stdlib.Validation
import CatenaLean.Semantics.Certificates.Proofs.Results

namespace CatenaLean.Machine
open Stdlib.Validation (validateCalls)
open Stdlib.Runtime (operation)

/-- Call validation and the interpreter entry check establish its supported syntax. -/
theorem validateCalls_supported (accepted : validateCalls statement = .ok ())
    (lifetimes : statement.hasLifetimes = false) :
    Execution.SupportedStmt statement := by
  induction statement with
  | seq first next ihFirst ihNext | ifThenElse condition first next ihFirst ihNext =>
    cases firstResult : validateCalls first with
    | error message => simp [validateCalls, firstResult, bind, Except.bind] at accepted
    | ok value =>
      cases value
      have nextResult : validateCalls next = .ok () := by
        simpa [validateCalls, firstResult, bind, Except.bind] using accepted
      simp only [Stmt.hasLifetimes, Bool.or_eq_false_iff] at lifetimes
      exact ⟨ihFirst firstResult lifetimes.1, ihNext nextResult lifetimes.2⟩
  | whileDo condition body ih | parallelFor name body declarations ih =>
    exact ih accepted lifetimes
  | call destinations name args =>
    cases lookup : Functions.resolve Stdlib.functions name with
    | none => simp [validateCalls, Stdlib.Runtime.operation, lookup, bind, Except.bind] at accepted
    | some pair => exact ⟨pair.1, pair.2, lookup⟩
  | memAlloc name bytes next ih => simp [Stmt.hasLifetimes] at lifetimes
  | memFree name next ih => simp [Stmt.hasLifetimes] at lifetimes
  | _ => trivial

/-- Decoder acceptance and the checked Hoare certificate together guarantee
successful execution. The core adapter adds no semantic assumptions. -/
theorem certified_execution {program : Stdlib.Program}
    {post : ABIArguments program.parameters → Outcome → Heap → Prop}
    (accepted : validateCalls program.body = .ok ())
    (lifetimes : program.body.hasLifetimes = false)
    (certificate : Certification.ProgramCertificate program.toProgram (ABI.precondition program.parameters) post)
    (args : ABIArguments program.parameters) (valid : args.WellFormed)
    (bytes : Address → BitVec 8) (cells : Execution.Cells)
    (represented : Execution.RepresentsHeap cells (args.initialState bytes).heap) :
    ∃ last result final,
      Execution.Trace Execution.CanonicalStep (program.toExecution.initialize args.values.toList cells) last ∧
      last.control.terminal = some "halted" ∧ Execution.abstractControl last.control = .done result ∧
      Execution.RepresentsHeap last.heap final ∧ post args result final :=
  certificate.execution_result (validateCalls_supported accepted lifetimes) args valid bytes cells represented

end CatenaLean.Machine
