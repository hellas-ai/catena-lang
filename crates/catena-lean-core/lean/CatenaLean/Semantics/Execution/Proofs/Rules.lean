import CatenaLean.Semantics.Execution.Proofs.Correctness

namespace CatenaLean.Execution

/-- Sequence entry is the authoritative interleaving rule `LocalStep.seq`. -/
theorem seq_entry (fuel : Nat) (first next : Stmt) (l : Local) (h : Cells) :
    advance (fuel+1) ⟨.run (.seq first next) l,h⟩ =
      .ok (some ⟨.sequence (.run first l) next l,h⟩) := rfl

theorem skip_completes (fuel : Nat) (l : Local) (h : Cells) :
    advance (fuel+1) ⟨.run .skip l,h⟩ = .ok (some ⟨.done l,h⟩) := rfl

theorem barrier_waits (fuel label : Nat) (l : Local) (h : Cells) :
    advance (fuel+1) ⟨.run (.barrier label) l,h⟩ = .ok none := rfl

theorem seq_preserves_frame (active : Control) (next : Stmt) (caller : Local) :
    sequence active next caller = .sequence active next caller := rfl

theorem barrier_offer (label : Nat) (l : Local) :
    offer (.run (.barrier label) l) = some (label,.done l) := by simp [offer]

end CatenaLean.Execution
