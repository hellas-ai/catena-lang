import CatenaLean.Stdlib.NaiveMatmul.Proofs.Kernel

namespace CatenaLean.Stdlib.NaiveMatmul
open TiledMatmul
set_option linter.unusedSimpArgs false
set_option maxRecDepth 4096
set_option maxHeartbeats 1000000

/-- Full ABI memory ownership and one loop credit per reduction step per thread. -/
def initialResource (a b c : MemRef) (m n k tile : Nat) (bytes : Address → BitVec 8) : Resource :=
  { Resource.empty.allocate scale (globalCells a b c m n k) bytes with
    credits := threadCount m n tile * k }

theorem initialResource_valid : (initialResource a b c m n k tile bytes).Valid scale :=
  Resource.valid_credits (Resource.allocate_valid (Resource.empty_valid scale)) _

theorem partition (dimensions : ValidDimensions m n k tile) (bytes : Address → BitVec 8) :
    let source := (initialResource a b c m n k tile bytes).memory
    OwnedMemory.Sum scale ((gridKeys (launchGrid m n tile)).map fun key =>
      source.withShares (matrixShares a b c m n k tile key)) source := by
  dsimp only
  have amount (address : Address) :
      ((gridKeys (launchGrid m n tile)).map fun key => matrixShares a b c m n k tile key address).sum =
        OwnedCell.amount ((initialResource a b c m n k tile bytes).memory address) := by
    rw [(gridKeys_sum (grid := launchGrid m n tile)
      (fun key => matrixShares a b c m n k tile key address)).trans (matrixShares_sum dimensions address)]
    by_cases h : address ∈ globalCells a b c m n k <;>
      simp [initialResource, Resource.allocate, Resource.empty, OwnedMemory.empty, OwnedCell.amount, h]
  have sum := OwnedMemory.sum_withShares
    ((gridKeys (launchGrid m n tile)).map (matrixShares a b c m n k tile))
    initialResource_valid.memory.2 (by simpa only [List.map_map, Function.comp_def] using amount)
  simpa only [List.map_map, Function.comp_def] using sum

/-- One positive share of each input per thread; each output has exactly one full owner. -/
theorem share_bound (dimensions : ValidDimensions m n k tile)
    (member : key ∈ gridKeys (launchGrid m n tile)) (bytes : Address → BitVec 8) :
    ∀ address, matrixShares a b c m n k tile key address ≤
      OwnedCell.amount ((initialResource a b c m n k tile bytes).memory address) := by
  intro address
  have sum := (partition (a := a) (b := b) (c := c) dimensions bytes).amount address
  simp only [List.map_map, Function.comp_def] at sum
  have amount : ((gridKeys (launchGrid m n tile)).map fun key =>
      matrixShares a b c m n k tile key address).sum =
        OwnedCell.amount ((initialResource a b c m n k tile bytes).memory address) := by
    rw [(gridKeys_sum (grid := launchGrid m n tile)
      (fun key => matrixShares a b c m n k tile key address)).trans (matrixShares_sum dimensions address)]
    by_cases h : address ∈ globalCells a b c m n k <;>
      simp [initialResource, Resource.allocate, Resource.empty, OwnedMemory.empty, OwnedCell.amount, h]
  rw [← amount]
  exact List.member_le_sum_nat (List.mem_map.mpr ⟨key, member, rfl⟩)

theorem kernel_certificate (dimensions : ValidDimensions m n k tile)
    (separateA : c ≠ a) (separateB : c ≠ b)
    (bindA : env "a" = some (.global, a)) (bindB : env "b" = some (.global, b))
    (bindC : env "c" = some (.global, c))
    (mEq : state "m" = .u64 (BitVec.ofNat 64 m))
    (tileEq : state "tile" = .u64 (BitVec.ofNat 64 tile))
    (nEq : state "n" = .u64 (BitVec.ofNat 64 n))
    (kEq : state "k" = .u64 (BitVec.ofNat 64 k)) (bytes : Address → BitVec 8) :
    Nonempty (KernelCertificate scale fs env (launchGrid m n tile) kernelBody state
      (initialResource a b c m n k tile bytes)
      (fun s r => s = state ∧ MatrixOwnership a b c m n k r ∧ r.TokenFree)) := by
  let source := (initialResource a b c m n k tile bytes).memory
  let make (block : Fin (launchGrid m n tile).blockCount) (tid : Fin (tile * tile)) :
      Participant scale (fun _ => False) (fun _ _ _ => False)
        (fun key => KernelFinished key (matrixShares a b c m n k tile key)) kernelBody.loopBound := {
    key := ⟨block.val, tid.val⟩
    state := .run fs kernelBody state env (some ⟨launchGrid m n tile, ⟨block, tid⟩⟩)
    owned := familyResource [⟨block.val, tid.val⟩]
      (source.withShares (matrixShares a b c m n k tile ⟨block.val, tid.val⟩)) k []
    proof := by
      have bound := share_bound (a := a) (b := b) (c := c) dimensions
        (key := ⟨block.val, tid.val⟩)
        (gridKeys_member.mpr ⟨block.isLt, tid.isLt⟩) bytes
      have shape : OwnedMemory.HasShares (matrixShares a b c m n k tile ⟨block.val, tid.val⟩)
          (source.withShares (matrixShares a b c m n k tile ⟨block.val, tid.val⟩)) :=
        OwnedMemory.withShares_amount bound
      have valid := familyResource_valid (source.withShares_valid initialResource_valid.memory bound)
        (keys := [⟨block.val, tid.val⟩]) (credits := k) (protocol := [])
      apply ThreadProof.run (by repeat constructor)
        (kernel_derivation dimensions block tid bindA bindB bindC mEq tileEq nEq kEq valid rfl
          (by simp [familyResource, familyTokens]) shape
          (fun i hi => shape.readable (matrixShares_readA hi))
          (fun i hi => shape.readable (matrixShares_readB hi))
          (fun row col => matrixShares_writeC ⟨row, col⟩ separateA separateB))
      exact ⟨rfl, rfl⟩
    bounded := Nat.le_refl _
    tokens := by
      intro other different
      simp [familyResource, familyTokens, different] }
  have sum := familyResource_sum gridKeys_nodup (partition (a := a) (b := b) (c := c) dimensions bytes)
    initialResource_valid.memory (credits := k) (protocol := [])
  have flatSum : Resource.Sum scale
      ((List.finRange (launchGrid m n tile).blockCount).flatMap fun b =>
        (List.finRange (tile * tile)).map fun t => (make b t).owned)
      (familyResource (gridKeys (launchGrid m n tile)) source (threadCount m n tile * k) []) := by
    rw [gridKeys_length, launchGrid_size dimensions] at sum
    simpa only [gridKeys, launchGrid, make, source, List.map_flatMap, List.map_map, Function.comp_def] using sum
  obtain ⟨blocks, layout, states, summed⟩ :=
    initial_blocks (grid := launchGrid m n tile) make (fun _ _ => rfl) _ flatSum
  refine ⟨{
    table := fun _ => False
    tableValid := by
      intro block label rows incoming frames ownedTotal total impossible
      exact False.elim (impossible ⟨0, Nat.mul_pos dimensions.tilePositive dimensions.tilePositive⟩).1
    normal := fun _ _ _ => False
    returned := fun key => KernelFinished key (matrixShares a b c m n k tile key)
    bound := kernelBody.loopBound
    initial := blocks
    layout := layout
    states := by simpa [Grid.threads, make] using states
    privateOwned := _
    summed := summed
    ownership := rfl
    normalExit := fun _ _ _ h => h.elim
    returnExit := fun _ _ _ h => h.2.2
    collect := ?_ }⟩
  intro blocks total layout summed done
  let ps := blocks.flatMap BlockWitness.participants
  have posts : ∀ p ∈ ps, OwnedMemory.HasShares (matrixShares a b c m n k tile p.key) p.owned.memory := by
    intro p member
    obtain ⟨block, hb, hp⟩ := List.mem_flatMap.mp member
    have doneBlock : ∃ outcomes : List Outcome, block.states = outcomes.map ThreadState.done := by
      obtain ⟨outcomes, eq⟩ := done
      have hm : block.states ∈ blocks.map BlockWitness.states := List.mem_map.mpr ⟨block, hb, rfl⟩
      rw [eq] at hm
      obtain ⟨os, _, h⟩ := List.mem_map.mp hm
      exact ⟨os, h.symm⟩
    obtain ⟨result, _, post⟩ := block.exits doneBlock hp
    cases result with
    | normal s => exact post.elim
    | returned vs => exact post.2.1
  have keys : ps.map Participant.key = gridKeys (launchGrid m n tile) := by
    simp only [ps, List.map_flatMap]
    have eq : (blocks.map BlockWitness.index).flatMap (fun b =>
        (List.finRange (tile * tile)).map fun t => ThreadKey.mk b.val t.val) = gridKeys (launchGrid m n tile) := by
      rw [layout]; rfl
    rw [← eq, List.flatMap_map]
    apply congrArg (fun f => blocks.flatMap f)
    funext block
    exact block.layout
  have memorySum := (summed.expand (fun block _ => block.summed)).memory
  refine ⟨rfl, MatrixOwnership.of_amount summed.valid.memory ?_, Resource.eraseTokens_free _⟩
  intro address
  change OwnedCell.amount (total.memory address) = _
  rw [memorySum.amount]
  have amounts : (ps.map fun p => OwnedCell.amount (p.owned.memory address)) =
      ps.map (fun p => matrixShares a b c m n k tile p.key address) :=
    List.map_congr_left (fun p hp => posts p hp address)
  simp only [ps, List.map_flatMap, List.map_map, Function.comp_def] at amounts ⊢
  rw [amounts]
  have reindex := congrArg (fun keys : List ThreadKey =>
    (keys.map (fun key => matrixShares a b c m n k tile key address)).sum) keys
  simp only [ps, List.map_flatMap, List.map_map, Function.comp_def] at reindex
  rw [reindex, gridKeys_sum]
  exact matrixShares_sum dimensions address

end CatenaLean.Stdlib.NaiveMatmul
