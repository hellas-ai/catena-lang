import CatenaLean.Language.Program
import CatenaLean.Stdlib.Definitions

namespace CatenaLean.Stdlib

/-- A host program whose calls resolve only in the trusted standard library.
Producers choose the signature and body, but not external implementations. -/
structure Program where
  parameters : List Parameter
  body : Stmt
  /-- The ABI admits a call; the safety claim cannot rely on an impossible signature. -/
  validABI : ∃ args : ABIArguments parameters, args.WellFormed
  outputs : List ValueType := []

/-- Interpret the submitted body in the fixed standard-library host environment.
Certificates use the ordinary program judgment on this interpretation. -/
def Program.toProgram (program : Program) : CatenaLean.Program where
  parameters := program.parameters
  body := program.body
  functions := functions
  context := none
  outputs := program.outputs

end CatenaLean.Stdlib
