import Qwen3.Proofs.Protocols
import Qwen3.Proofs.TileCooperative
import CatenaLean.Stdlib.TiledMatmul.Proofs.Launch

namespace CatenaLean.Models.Qwen3.Proofs
namespace TileLaunch
open Stdlib.TiledMatmul
open TileCooperative
variable {scratch : MemRef}

/-- Cooperative launch with block-dependent protocols and unused loop credits. -/
theorem certificate
    (lanes : grid.threadsPerBlock = 256)
    (source : OwnedMemory) (sourceValid : source.Valid scale)
    (globalShares : ThreadKey → Address → Nat) (budget : Nat) (protocols : Nat → Protocol) (finalLabel : Nat)
    (balanced : ∀ label a, ((gridKeys grid).map fun key =>
      globalShares key a + TileMemory.shares scale scratch label key a).sum = OwnedCell.amount (source a))
    (fragment : KernelFragment body Stdlib.functions)
    (localProof : ∀ (block : Fin grid.blockCount) (tid : Fin grid.threadsPerBlock),
      Derives scale (TileMemory.table scale scratch) ⟨block.val, tid.val⟩ Stdlib.functions env
        (some ⟨grid, ⟨block, tid⟩⟩)
        (fun s r => s = caller ∧ Held scale scratch ⟨block.val, tid.val⟩ 0 (protocols block.val)
          (globalShares ⟨block.val, tid.val⟩) budget s r) body
        (fun s r => ∃ credits, Held scale scratch ⟨block.val, tid.val⟩ finalLabel [] (globalShares ⟨block.val, tid.val⟩) credits s r)
        (fun _ _ => False)) :
    Nonempty (KernelCertificate scale Stdlib.functions env grid body caller
      ⟨source, grid.blockCount * grid.threadsPerBlock * budget, TokenMap.empty, TokenMap.empty⟩
      (fun s r => s = caller ∧ r.TokenFree ∧
        OwnedMemory.HasShares (fun a => OwnedCell.amount (source a)) r.memory)) := by
  let shares := fun key a => globalShares key a + TileMemory.shares scale scratch 0 key a
  let finalShares := fun key a => globalShares key a + TileMemory.shares scale scratch finalLabel key a
  have partition : OwnedMemory.Sum scale
      ((gridKeys grid).map fun key => source.withShares (shares key)) source := by
    have h := OwnedMemory.sum_withShares ((gridKeys grid).map shares) sourceValid.2 (by
      intro a
      simpa only [List.map_map, Function.comp_def] using balanced 0 a)
    simpa only [List.map_map, Function.comp_def] using h
  have shareBound (key : ThreadKey) (member : key ∈ gridKeys grid) (a : Address) :
      shares key a ≤ OwnedCell.amount (source a) := by
    rw [← balanced 0 a]
    exact List.member_le_sum_nat (List.mem_map.mpr ⟨key, member, rfl⟩)
  let done : ThreadKey → Assertion := fun key s r =>
    ∃ credits, Held scale scratch key finalLabel [] (globalShares key) credits s r
  let make (block : Fin grid.blockCount) (tid : Fin grid.threadsPerBlock) :
      Participant scale (TileMemory.table scale scratch) done (fun _ _ _ => False) body.loopBound := {
    key := ⟨block.val, tid.val⟩
    state := .run Stdlib.functions body caller env (some ⟨grid, ⟨block, tid⟩⟩)
    owned := Protocols.resource [⟨block.val, tid.val⟩]
      (source.withShares (shares ⟨block.val, tid.val⟩)) budget protocols
    proof := by
      have bound := shareBound ⟨block.val, tid.val⟩ (gridKeys_member.mpr ⟨block.isLt, tid.isLt⟩)
      apply ThreadProof.run fragment (localProof block tid)
      refine ⟨rfl, source.withShares (globalShares ⟨block.val, tid.val⟩), ?_, ?_⟩
      · exact OwnedMemory.withShares_amount (fun a => Nat.le_trans (Nat.le_add_right _ _) (bound a))
      · rw [Protocols.singleton]
        apply TileMemory.Own.of_memory (source.withShares_valid sourceValid bound)
        · exact OwnedMemory.join_comm (OwnedMemory.join_withShares sourceValid bound)
        · exact OwnedMemory.withShares_amount (fun a => Nat.le_trans (Nat.le_add_left _ _) (bound a))

    bounded := Nat.le_refl _
    tokens := by
      intro other different
      simp [Protocols.resource, Protocols.tokens, familyTokens, different] }
  have sum := Protocols.sum gridKeys_nodup partition sourceValid (credits := budget) (protocol := protocols)
  rw [gridKeys_length] at sum
  have flatSum : Resource.Sum scale
      ((List.finRange grid.blockCount).flatMap fun b =>
        (List.finRange grid.threadsPerBlock).map fun t => (make b t).owned)
      (Protocols.resource (gridKeys grid) source (grid.blockCount * grid.threadsPerBlock * budget) protocols) := by
    simpa only [gridKeys, make, List.map_flatMap, List.map_map, Function.comp_def] using sum
  obtain ⟨blocks, layout, states, summed⟩ := initial_blocks make (fun _ _ => rfl) _ flatSum
  refine ⟨{
    table := TileMemory.table scale scratch
    tableValid := TileMemory.table_valid lanes (by decide)
    normal := done
    returned := fun _ _ _ => False
    bound := body.loopBound
    initial := blocks
    layout := layout
    states := by simpa [Grid.threads, make] using states
    privateOwned := _
    summed := summed
    ownership := rfl
    normalExit := fun _ _ _ h => h.choose_spec.sync_eq
    returnExit := fun _ _ _ h => h.elim
    collect := ?_ }⟩
  intro blocks total layout summed finished
  let ps := blocks.flatMap BlockWitness.participants
  have posts : ∀ p ∈ ps, OwnedMemory.HasShares (finalShares p.key) p.owned.memory := by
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
    | normal s => exact post.choose_spec.footprint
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
      ps.map (fun p => finalShares p.key a) := List.map_congr_left (fun p hp => posts p hp a)
  have mapped := congrArg (fun ks : List ThreadKey => (ks.map fun key => finalShares key a).sum) keys
  simp only [List.map_map, Function.comp_def] at mapped
  simpa only [ps, List.map_flatMap, List.map_map, Function.comp_def] using
    (congrArg List.sum amounts).trans (mapped.trans (balanced finalLabel a))

end TileLaunch
end CatenaLean.Models.Qwen3.Proofs
