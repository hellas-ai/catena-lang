import CatenaLean.Stdlib.Program

namespace MemoryLifecycle
open CatenaLean

/-- Allocate and explicitly free scratch memory, then return a new zeroed buffer. -/
def program : Stdlib.Program where
  parameters := []
  outputs := [.mem]
  validABI := ⟨⟨.nil⟩, by decide⟩
  body := .memAlloc "scratch" (.lit (.u64 4)) <|
    .memFree "scratch" <|
    .memAlloc "result" (.lit (.u64 4)) <|
    .ret [.var "result"]

def post (values : List Value) (r : Resource) : Prop :=
  ∃ m : Mem, values = [.mem m] ∧ m.byteLength = 4 ∧
    ∀ a ∈ m.cells, r.memory a = some ⟨0, 1⟩

end MemoryLifecycle
