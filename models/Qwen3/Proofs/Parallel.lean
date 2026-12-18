import Qwen3.Proofs.Kernel
import CatenaLean.Stdlib.TiledMatmul.Proofs.Launch

namespace CatenaLean.Models.Qwen3.Proofs
namespace Parallel
open Stdlib.TiledMatmul

/-- Construct an ordinary launch certificate from exact per-thread derivations.
All global permissions are recovered; this rule does not hide a kernel implementation. -/
theorem certificate_values
    (positive : 0 < grid.threadsPerBlock)
    (source : OwnedMemory) (sourceValid : source.Valid scale)
    (shares : ThreadKey → Address → Nat) (budget : Nat)
    (balanced : ∀ a, ((gridKeys grid).map fun key => shares key a).sum = OwnedCell.amount (source a))
    (fragment : KernelFragment body Stdlib.functions)
    (localProof : ∀ (block : Fin grid.blockCount) (tid : Fin grid.threadsPerBlock) (owned : Resource),
      owned.Valid scale → OwnedMemory.HasShares (shares ⟨block.val, tid.val⟩) owned.memory →
      owned.sync ⟨block.val, tid.val⟩ = some [] → owned.credits = budget →
      owned.memory = source.withShares (shares ⟨block.val, tid.val⟩) →
      Derives scale (fun _ => False) ⟨block.val, tid.val⟩ Stdlib.functions env
        (some ⟨grid, ⟨block, tid⟩⟩)
        (fun s r => s = caller ∧ r = owned) body
        (fun _ r => OwnedMemory.HasShares (shares ⟨block.val, tid.val⟩) r.memory ∧
          r.sync ⟨block.val, tid.val⟩ = some []) (fun _ _ => False)) :
    Nonempty (KernelCertificate scale Stdlib.functions env grid body caller
      ⟨source, grid.blockCount * grid.threadsPerBlock * budget, TokenMap.empty, TokenMap.empty⟩
      (fun s r => s = caller ∧ r.TokenFree ∧
        OwnedMemory.HasShares (fun a => OwnedCell.amount (source a)) r.memory)) := by
  have partition : OwnedMemory.Sum scale
      ((gridKeys grid).map fun key => source.withShares (shares key)) source := by
    have h := OwnedMemory.sum_withShares ((gridKeys grid).map shares) sourceValid.2 (by
      intro a
      simpa only [List.map_map, Function.comp_def] using balanced a)
    simpa only [List.map_map, Function.comp_def] using h
  have shareBound (key : ThreadKey) (member : key ∈ gridKeys grid) (a : Address) :
      shares key a ≤ OwnedCell.amount (source a) := by
    rw [← balanced a]
    exact List.member_le_sum_nat (List.mem_map.mpr ⟨key, member, rfl⟩)
  let done : ThreadKey → Assertion := fun key _ r =>
    OwnedMemory.HasShares (shares key) r.memory ∧ r.sync key = some []
  let make (block : Fin grid.blockCount) (tid : Fin grid.threadsPerBlock) :
      Participant scale (fun _ => False) done (fun _ _ _ => False) body.loopBound := {
    key := ⟨block.val, tid.val⟩
    state := .run Stdlib.functions body caller env (some ⟨grid, ⟨block, tid⟩⟩)
    owned := familyResource [⟨block.val, tid.val⟩]
      (source.withShares (shares ⟨block.val, tid.val⟩)) budget []
    proof := by
      have bound := shareBound ⟨block.val, tid.val⟩ (gridKeys_member.mpr ⟨block.isLt, tid.isLt⟩)
      apply ThreadProof.run fragment (localProof block tid _
        (familyResource_valid (keys := [⟨block.val, tid.val⟩]) (credits := budget) (protocol := [])
          (source.withShares_valid sourceValid bound))
        (OwnedMemory.withShares_amount bound)
        (by simp [familyResource, familyTokens]) rfl rfl)
      exact ⟨rfl, rfl⟩
    bounded := Nat.le_refl _
    tokens := by
      intro other different
      simp [familyResource, familyTokens, different] }
  have sum := familyResource_sum gridKeys_nodup partition sourceValid (credits := budget) (protocol := [])
  rw [gridKeys_length] at sum
  have flatSum : Resource.Sum scale
      ((List.finRange grid.blockCount).flatMap fun b =>
        (List.finRange grid.threadsPerBlock).map fun t => (make b t).owned)
      (familyResource (gridKeys grid) source (grid.blockCount * grid.threadsPerBlock * budget) []) := by
    simpa only [gridKeys, make, List.map_flatMap, List.map_map, Function.comp_def] using sum
  obtain ⟨blocks, layout, states, summed⟩ := initial_blocks make (fun _ _ => rfl) _ flatSum
  refine ⟨{
    table := fun _ => False
    tableValid := by
      intro block label rows incoming frames ownedTotal total impossible
      exact (impossible ⟨0, positive⟩).1.elim
    normal := done
    returned := fun _ _ _ => False
    bound := body.loopBound
    initial := blocks
    layout := layout
    states := by simpa [Grid.threads, make] using states
    privateOwned := _
    summed := summed
    ownership := rfl
    normalExit := fun _ _ _ h => h.2
    returnExit := fun _ _ _ h => h.elim
    collect := ?_ }⟩
  intro blocks total layout summed finished
  let ps := blocks.flatMap BlockWitness.participants
  have posts : ∀ p ∈ ps, OwnedMemory.HasShares (shares p.key) p.owned.memory := by
    intro p member
    obtain ⟨block, hb, hp⟩ := List.mem_flatMap.mp member
    have doneBlock : ∃ outcomes : List Outcome, block.states = outcomes.map ThreadState.done := by
      obtain ⟨outcomes, eq⟩ := finished
      have hm : block.states ∈ blocks.map BlockWitness.states := List.mem_map.mpr ⟨block, hb, rfl⟩
      rw [eq] at hm
      obtain ⟨os, _, h⟩ := List.mem_map.mp hm
      exact ⟨os, h.symm⟩
    obtain ⟨result, _, post⟩ := block.exits doneBlock hp
    cases result with
    | normal s => exact post.1
    | returned vs => exact post.elim
  have keys : ps.map Participant.key = gridKeys grid := by
    simp only [ps, List.map_flatMap]
    have eq : (blocks.map BlockWitness.index).flatMap (fun b =>
        (List.finRange grid.threadsPerBlock).map fun t => ThreadKey.mk b.val t.val) = gridKeys grid := by
      rw [layout]; rfl
    rw [← eq, List.flatMap_map]
    apply congrArg (fun f => blocks.flatMap f)
    funext block
    exact block.layout
  have memorySum := (summed.expand (fun block _ => block.summed)).memory
  refine ⟨rfl, Resource.eraseTokens_free _, ?_⟩
  intro a
  change OwnedCell.amount (total.memory a) = _
  rw [memorySum.amount]
  have amounts : (ps.map fun p => OwnedCell.amount (p.owned.memory a)) =
      ps.map (fun p => shares p.key a) := List.map_congr_left (fun p hp => posts p hp a)
  have mapped := congrArg (fun ks : List ThreadKey => (ks.map fun key => shares key a).sum) keys
  simp only [List.map_map, Function.comp_def] at mapped
  simpa only [ps, List.map_flatMap, List.map_map, Function.comp_def] using
    (congrArg List.sum amounts).trans (mapped.trans (balanced a))

/-- Value-independent specialization for kernels whose safety only needs shares. -/
theorem certificate
    (positive : 0 < grid.threadsPerBlock)
    (source : OwnedMemory) (sourceValid : source.Valid scale)
    (shares : ThreadKey → Address → Nat) (budget : Nat)
    (balanced : ∀ a, ((gridKeys grid).map fun key => shares key a).sum = OwnedCell.amount (source a))
    (fragment : KernelFragment body Stdlib.functions)
    (localProof : ∀ (block : Fin grid.blockCount) (tid : Fin grid.threadsPerBlock) (owned : Resource),
      owned.Valid scale → OwnedMemory.HasShares (shares ⟨block.val, tid.val⟩) owned.memory →
      owned.sync ⟨block.val, tid.val⟩ = some [] → owned.credits = budget →
      Derives scale (fun _ => False) ⟨block.val, tid.val⟩ Stdlib.functions env
        (some ⟨grid, ⟨block, tid⟩⟩)
        (fun s r => s = caller ∧ r = owned) body
        (fun _ r => OwnedMemory.HasShares (shares ⟨block.val, tid.val⟩) r.memory ∧
          r.sync ⟨block.val, tid.val⟩ = some []) (fun _ _ => False)) :
    Nonempty (KernelCertificate scale Stdlib.functions env grid body caller
      ⟨source, grid.blockCount * grid.threadsPerBlock * budget, TokenMap.empty, TokenMap.empty⟩
      (fun s r => s = caller ∧ r.TokenFree ∧
        OwnedMemory.HasShares (fun a => OwnedCell.amount (source a)) r.memory)) :=
  certificate_values positive source sourceValid shares budget balanced fragment
    (fun block tid owned valid shape finished credits _ => localProof block tid owned valid shape finished credits)

end Parallel
end CatenaLean.Models.Qwen3.Proofs
