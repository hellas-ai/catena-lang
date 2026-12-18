import Qwen3.Proofs.Scalars
import CatenaLean.Logic.Host

namespace CatenaLean.Models.Qwen3.Proofs

/-- Reserve the credits for later launches while a command spends its own budget. -/
theorem retain_credits (valid : owned.Valid scale) (enough : budget ≤ owned.credits)
    (checked : CommandDerives scale Stdlib.functions env ctx
      (fun s r => s = caller ∧ r = {owned with credits := budget}) code
      (fun s r => s = result ∧ r.TokenFree ∧
        OwnedMemory.HasShares (fun a => OwnedCell.amount (owned.memory a)) r.memory)
      (fun _ _ => False)) :
    CommandDerives scale Stdlib.functions env ctx
      (fun s r => s = caller ∧ r = owned) code
      (fun s r => s = result ∧ r.Valid scale ∧ r.TokenFree ∧
        OwnedMemory.HasShares (fun a => OwnedCell.amount (owned.memory a)) r.memory ∧
        owned.credits-budget ≤ r.credits) R := by
  let retained : Resource := ⟨OwnedMemory.empty, owned.credits-budget, TokenMap.empty, TokenMap.empty⟩
  have retainedValid : retained.Valid scale := Resource.valid_credits (Resource.empty_valid scale) _
  have joined : Resource.Join scale {owned with credits := budget} retained owned :=
    ⟨Resource.valid_credits valid _, retainedValid, valid, OwnedMemory.join_empty valid.memory,
      by dsimp [retained]; omega, TokenMap.join_empty _, TokenMap.join_empty _⟩
  have framed := CommandDerives.frame (F := fun _ r => r = retained) (fun _ _ _ _ h => h) checked
  refine CommandDerives.consequence ?_ framed ?_ ?_
  · rintro s r ⟨rfl, rfl⟩; exact ⟨_, retained, joined, ⟨rfl, rfl⟩, rfl⟩
  · rintro s r ⟨active, rest, joint, ⟨stateEq, free, shape⟩, restEq⟩
    subst rest
    have memoryEq := OwnedMemory.join_unique joint.memory (OwnedMemory.join_empty joint.leftValid.memory)
    have phasesEq := joint.phases.2
    have syncEq := joint.sync.2
    refine ⟨stateEq, joint.combinedValid, ?_, ?_, ?_⟩
    · constructor
      · rw [phasesEq, free.1]; rfl
      · rw [syncEq, free.2]; rfl
    · simpa only [memoryEq] using shape
    · have h := joint.credits
      dsimp [retained] at h
      omega
  · rintro _ _ ⟨_, _, _, impossible, _⟩; exact impossible.elim

end CatenaLean.Models.Qwen3.Proofs
