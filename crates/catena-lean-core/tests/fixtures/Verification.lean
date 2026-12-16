import CatenaLean.Certification

namespace Verification
open CatenaLean CatenaLean.Certification

def program : Stdlib.Program where
  parameters := []
  body := .ret []
  validABI := ⟨⟨.nil⟩, by decide⟩

def certificate : ProgramCertificate program.toProgram
    (ABI.precondition program.parameters) (fun _ _ _ => True) where
  derivation := by
    rintro args initial ⟨_, bytes, rfl⟩
    exact ProgramValidity.abi_return args bytes rfl (fun _ _ => trivial)

-- All declarations below are valid Lean. Catena admission must still reject them.
def raw : CatenaLean.Program := program.toProgram

def other : Stdlib.Program where
  parameters := []
  body := .seq .skip (.ret [])
  validABI := ⟨⟨.nil⟩, by decide⟩

def differentOutputs : Stdlib.Program := { program with outputs := [.u64] }

def falsePreCertificate : ProgramCertificate program.toProgram
    (fun _ _ => False) (fun _ _ _ => True) where
  derivation := fun _ _ impossible => impossible.elim

def foreign : CatenaLean.Program := { program.toProgram with functions := [] }

def foreignCertificate : ProgramCertificate foreign
    (ABI.precondition foreign.parameters) (fun _ _ _ => True) where
  derivation := by
    rintro args initial ⟨_, bytes, rfl⟩
    exact ProgramValidity.abi_return args bytes rfl (fun _ _ => trivial)

def notCertificate : Nat := 7

end Verification
