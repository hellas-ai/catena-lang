import Proofs.Lifecycle

namespace MemoryLifecycle
open CatenaLean

def certificate : Lifetime.Certificate program (fun _ => post) where
  scale := .unit
  credits := 0
  derivation := by
    intro args _ bytes
    obtain ⟨values⟩ := args
    cases values
    exact lifecycle _ _ rfl (ABIArguments.ownedResource_tokenFree _)

end MemoryLifecycle
