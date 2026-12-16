import CatenaLean.Language.ABI
import CatenaLean.Logic.Assertions

namespace CatenaLean

/-- A host or kernel program. Checks, calls, and launches use the same statement
language; the external ABI supplies its initial store, memory bindings, and heap. -/
structure Program where
  parameters : List Parameter
  body : Stmt
  functions : Functions := []
  context : Option ThreadContext := none
  outputs : List ValueType := []

/-- Construct the starting thread state using the supplied locals, argument memory
bindings, and program context. This neither executes the body nor checks the
precondition; execution relates this state to the separately supplied heap. -/
def Program.run (program : Program) (args : ABIArguments program.parameters)
    (initial : InitialState) : ThreadState :=
  .run program.functions program.body initial.store
    (MemoryEnv.bindArgs program.parameters args.values.toList) program.context

end CatenaLean
