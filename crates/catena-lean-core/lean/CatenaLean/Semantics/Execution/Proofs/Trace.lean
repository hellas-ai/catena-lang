import CatenaLean.Semantics.Execution.Proofs.Correctness

namespace CatenaLean.Execution

/-- Finite execution, including the empty execution. -/
inductive Trace (relation : Configuration → Configuration → Prop) :
    Configuration → Configuration → Prop where
  | refl : Trace relation c c
  | cons : relation c n → Trace relation n last → Trace relation c last

theorem Trace.trans (first : Trace relation a b) (second : Trace relation b c) :
    Trace relation a c := by
  induction first with
  | refl => exact second
  | cons step rest ih => exact .cons step (ih second)

end CatenaLean.Execution
