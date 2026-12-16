import CatenaLean.Stdlib.TiledMatmul.Proofs.Distribution

namespace CatenaLean.Stdlib.TiledMatmul

/-- Keys follow the same block and thread order as the operational semantics. -/
def gridKeys (grid : Grid) : List ThreadKey :=
  (List.finRange grid.blockCount).flatMap fun b =>
    (List.finRange grid.threadsPerBlock).map fun t => ⟨b.val, t.val⟩

theorem gridKeys_member : key ∈ gridKeys grid ↔
    key.block < grid.blockCount ∧ key.thread < grid.threadsPerBlock := by
  constructor
  · intro member
    obtain ⟨b, _, member⟩ := List.mem_flatMap.mp member
    obtain ⟨t, _, equal⟩ := List.mem_map.mp member
    subst key
    exact ⟨b.isLt, t.isLt⟩
  · rintro ⟨hb, ht⟩
    apply List.mem_flatMap.mpr
    refine ⟨⟨key.block, hb⟩, by simp [List.finRange], ?_⟩
    exact List.mem_map.mpr ⟨⟨key.thread, ht⟩, by simp [List.finRange], rfl⟩

theorem gridKeys_sum (f : ThreadKey → Nat) :
    ((gridKeys grid).map f).sum =
      ((List.finRange grid.blockCount).map fun b =>
        ((List.finRange grid.threadsPerBlock).map fun t => f ⟨b.val, t.val⟩).sum).sum := by
  unfold gridKeys
  induction List.finRange grid.blockCount with
  | nil => rfl
  | cons b bs ih =>
    simp [List.map_flatMap, List.nat_sum_append, ih, List.map_map, Function.comp_def] at *
    exact ih

theorem gridKeys_nodup : (gridKeys grid).Nodup := by
  apply List.pairwise_flatMap.mpr
  constructor
  · intro b _
    apply List.Pairwise.map _ _ (List.finRange_nodup _)
    intro x y different equal
    exact different (Fin.ext (congrArg ThreadKey.thread equal))
  · apply List.Pairwise.imp _ (List.finRange_nodup grid.blockCount)
    intro a b different
    intro ka ha kb hb equal
    obtain ⟨ta, _, rfl⟩ := List.mem_map.mp ha
    obtain ⟨tb, _, rfl⟩ := List.mem_map.mp hb
    exact different (Fin.ext (congrArg ThreadKey.block equal))

/-- All thread footprints partition the allocated launch memory. -/
theorem launch_memory_partition (dimensions : ValidDimensions m n k tile)
    (bytes initial : Address → BitVec 8) :
    let source := ((initialResource a b c m n k tile bytes).allocate scale
      (scratchCells scratch (launchGrid m n tile)) initial).memory
    OwnedMemory.Sum scale
      ((gridKeys (launchGrid m n tile)).map fun key =>
        source.withShares (threadShares a b c scratch m n k tile key)) source := by
  dsimp only
  have valid := (Resource.allocate_valid (initialResource_valid
    (a := a) (b := b) (c := c) (m := m) (n := n) (k := k) (tile := tile) (bytes := bytes))
    (cells := scratchCells scratch (launchGrid m n tile)) (initial := initial)).1
  have sum := OwnedMemory.sum_withShares
    ((gridKeys (launchGrid m n tile)).map (threadShares a b c scratch m n k tile)) valid.2
    (by
      intro address
      simp only [List.map_map, Function.comp_def]
      rw [gridKeys_sum]
      exact allocated_shares dimensions bytes initial address)
  simpa only [List.map_map, Function.comp_def] using sum

theorem gridKeys_length : (gridKeys grid).length = grid.blockCount * grid.threadsPerBlock := by
  have sum := gridKeys_sum (grid := grid) (fun _ => 1)
  simpa only [sum_ones, sum_constant, List.length_finRange] using sum

/-- Install each thread's private phase and protocol tokens over the memory partition. -/
theorem launch_resource_partition (dimensions : ValidDimensions m n k tile)
    (bytes initial : Address → BitVec 8) :
    let source := ((initialResource a b c m n k tile bytes).allocate scale
      (scratchCells scratch (launchGrid m n tile)) initial).memory
    Resource.Sum scale
      ((gridKeys (launchGrid m n tile)).map fun key =>
        familyResource [key] (source.withShares (threadShares a b c scratch m n k tile key))
          ((tileCount k tile) * (tile + 1)) (tileProtocol (tileCount k tile)))
      (familyResource (gridKeys (launchGrid m n tile)) source
        (loopCredits m n k tile) (tileProtocol (tileCount k tile))) := by
  dsimp only
  have valid := (Resource.allocate_valid (initialResource_valid
    (a := a) (b := b) (c := c) (m := m) (n := n) (k := k) (tile := tile) (bytes := bytes))
    (cells := scratchCells scratch (launchGrid m n tile)) (initial := initial)).1
  have summed := familyResource_sum gridKeys_nodup (launch_memory_partition dimensions bytes initial) valid
    (credits := (tileCount k tile) * (tile + 1)) (protocol := tileProtocol (tileCount k tile))
  simpa only [gridKeys_length, launchGrid_size dimensions, loopCredits] using summed

theorem threadShares_bound (dimensions : ValidDimensions m n k tile)
    (member : key ∈ gridKeys (launchGrid m n tile)) (bytes initial : Address → BitVec 8)
    (address : Address) :
    threadShares a b c scratch m n k tile key address ≤
      OwnedCell.amount (((initialResource a b c m n k tile bytes).allocate scale
        (scratchCells scratch (launchGrid m n tile)) initial).memory address) := by
  rw [← allocated_shares dimensions bytes initial address]
  have summed := gridKeys_sum (grid := launchGrid m n tile)
    (fun key => threadShares a b c scratch m n k tile key address)
  simp only [launchGrid] at summed ⊢
  rw [← summed]
  exact List.member_le_sum_nat (List.mem_map.mpr ⟨key, member, rfl⟩)

/-- The launch constructs the concrete precondition required by the kernel proof. -/
theorem thread_initial_ownership (dimensions : ValidDimensions m n k tile)
    (member : key ∈ gridKeys (launchGrid m n tile)) (bytes initial : Address → BitVec 8) :
    let source := ((initialResource a b c m n k tile bytes).allocate scale
      (scratchCells scratch (launchGrid m n tile)) initial).memory
    WriterPhase scratch (tile * tile) key (tileProtocol (tileCount k tile))
      (source.withShares (matrixShares a b c m n k tile key)) ((tileCount k tile) * (tile + 1)) state
      (familyResource [key] (source.withShares (threadShares a b c scratch m n k tile key))
        ((tileCount k tile) * (tile + 1)) (tileProtocol (tileCount k tile))) := by
  dsimp only
  rw [familyResource_singleton]
  let source := ((initialResource a b c m n k tile bytes).allocate scale
    (scratchCells scratch (launchGrid m n tile)) initial).memory
  have valid : source.Valid scale := (Resource.allocate_valid initialResource_valid).1
  have bound := threadShares_bound dimensions member (a := a) (b := b) (c := c)
    (scratch := scratch) bytes initial
  apply ThreadOwn.of_memory (source.withShares_valid valid bound)
  · have joined := OwnedMemory.join_withShares valid bound
    exact OwnedMemory.join_comm joined
  · apply OwnedMemory.withShares_amount
    intro address
    have h := bound address
    change matrixShares a b c m n k tile key address + writerShares scratch (tile * tile) key address ≤ _ at h
    change writerShares scratch (tile * tile) key address ≤ _
    dsimp [source]
    omega

theorem kernel_fragment : KernelFragment kernelBody fs := by repeat constructor

/-- Each launched thread has a residual proof starting from its allocated footprint. -/
theorem launched_thread (dimensions : ValidDimensions m n k tile)
    (separateA : c ≠ a) (separateB : c ≠ b)
    (block : Fin (launchGrid m n tile).blockCount) (tid : Fin (tile * tile))
    (bindA : env "a" = some (.global, a)) (bindB : env "b" = some (.global, b))
    (bindC : env "c" = some (.global, c)) (bindShared : env "shared" = some (.shared, scratch))
    (mEq : state "m" = .u64 (BitVec.ofNat 64 m))
    (tileEq : state "tile" = .u64 (BitVec.ofNat 64 tile))
    (nEq : state "n" = .u64 (BitVec.ofNat 64 n))
    (kEq : state "k" = .u64 (BitVec.ofNat 64 k))
    (bytes initial : Address → BitVec 8) :
    let key : ThreadKey := ⟨block.val, tid.val⟩
    let source := ((initialResource a b c m n k tile bytes).allocate scale
      (scratchCells scratch (launchGrid m n tile)) initial).memory
    ThreadProof scale (barrierTable scratch (tile * tile)) key
      (.run fs kernelBody state env (some ⟨launchGrid m n tile, ⟨block, tid⟩⟩))
      (familyResource [key] (source.withShares (threadShares a b c scratch m n k tile key))
        ((tileCount k tile) * (tile + 1)) (tileProtocol (tileCount k tile)))
      (fun _ _ => False)
      (KernelFinished scratch (tile * tile) key (matrixShares a b c m n k tile key)) := by
  dsimp only
  let key : ThreadKey := ⟨block.val, tid.val⟩
  let source := ((initialResource a b c m n k tile bytes).allocate scale
    (scratchCells scratch (launchGrid m n tile)) initial).memory
  have member : key ∈ gridKeys (launchGrid m n tile) :=
    gridKeys_member.mpr ⟨block.isLt, tid.isLt⟩
  have bound := threadShares_bound dimensions member (a := a) (b := b) (c := c)
    (scratch := scratch) bytes initial
  have matrixBound : ∀ address, matrixShares a b c m n k tile key address ≤ OwnedCell.amount (source address) := by
    intro address
    have h := bound address
    change _ + _ ≤ OwnedCell.amount (source address) at h
    exact Nat.le_trans (Nat.le_add_right _ _) h
  have shape : OwnedMemory.HasShares (matrixShares a b c m n k tile key)
      (source.withShares (matrixShares a b c m n k tile key)) := OwnedMemory.withShares_amount matrixBound
  apply ThreadProof.run kernel_fragment
    (kernel_derivation dimensions block tid bindA bindB bindC bindShared mEq tileEq nEq kEq shape
      (fun index bound => shape.readable (matrixShares_readA bound))
      (fun index bound => shape.readable (matrixShares_readB bound))
      (fun row col => matrixShares_writeC ⟨row, col⟩ separateA separateB))
  exact ⟨rfl, thread_initial_ownership dimensions member bytes initial⟩

theorem KernelFinished.footprint
    (post : KernelFinished scratch (tile * tile) key (matrixShares a b c m n k tile key) values r) :
    OwnedMemory.HasShares (threadShares a b c scratch m n k tile key) r.memory ∧ r.credits = 0 := by
  obtain ⟨_, matrices, shape, held⟩ := post
  refine ⟨?_, held.credit_count⟩
  obtain ⟨shared, sharedShape, joined⟩ := held.memory_parts
  intro address
  rw [(joined address).amount, shape address, sharedShape address]
  exact Nat.add_comm _ _

/-- Group a flat ownership partition into the blocks used by the collective semantics. -/
theorem initial_blocks
    (make : (b : Fin grid.blockCount) → Fin grid.threadsPerBlock → Participant scale table Q R bound)
    (keys : ∀ b t, (make b t).key = ⟨b.val, t.val⟩)
    (indices : List (Fin grid.blockCount))
    (summed : Resource.Sum scale (indices.flatMap fun b =>
      (List.finRange grid.threadsPerBlock).map fun t => (make b t).owned) total) :
    ∃ blocks : List (BlockWitness scale table grid Q R bound),
      blocks.map BlockWitness.index = indices ∧
      blocks.map BlockWitness.states = indices.map (fun b =>
        (List.finRange grid.threadsPerBlock).map fun t => (make b t).state) ∧
      Resource.Sum scale (blocks.map BlockWitness.owned) total := by
  induction indices generalizing total with
  | nil =>
    exact ⟨[], rfl, rfl, summed⟩
  | cons b bs ih =>
    obtain ⟨owned, rest, ownSum, restSum, joined⟩ := summed.split_append
    obtain ⟨blocks, layout, states, blocksSum⟩ := ih restSum
    let block : BlockWitness scale table grid Q R bound := {
      index := b
      participants := (List.finRange grid.threadsPerBlock).map (make b)
      layout := by simp only [List.map_map, Function.comp_def, keys]
      owned := owned
      summed := by simpa only [List.map_map, Function.comp_def] using ownSum }
    refine ⟨block :: blocks, ?_, ?_, .cons joined blocksSum⟩
    · simp only [List.map_cons, layout, block]
    · simp only [List.map_cons, states, block, BlockWitness.states, List.map_map, Function.comp_def]

/-- The initial collective witness uses the actual grid and kernel states. -/
theorem launch_initial (dimensions : ValidDimensions m n k tile)
    (separateA : c ≠ a) (separateB : c ≠ b)
    (bindA : env "a" = some (.global, a)) (bindB : env "b" = some (.global, b))
    (bindC : env "c" = some (.global, c)) (bindShared : env "shared" = some (.shared, scratch))
    (mEq : state "m" = .u64 (BitVec.ofNat 64 m))
    (tileEq : state "tile" = .u64 (BitVec.ofNat 64 tile))
    (nEq : state "n" = .u64 (BitVec.ofNat 64 n))
    (kEq : state "k" = .u64 (BitVec.ofNat 64 k))
    (bytes initial : Address → BitVec 8) :
    let source := ((initialResource a b c m n k tile bytes).allocate scale
      (scratchCells scratch (launchGrid m n tile)) initial).memory
    ∃ blocks : List (BlockWitness scale (barrierTable scratch (tile * tile)) (launchGrid m n tile)
      (fun _ _ _ => False)
      (fun key => KernelFinished scratch (tile * tile) key (matrixShares a b c m n k tile key)) kernelBody.loopBound),
      blocks.map BlockWitness.index = List.finRange (launchGrid m n tile).blockCount ∧
      blocks.map BlockWitness.states = (launchGrid m n tile).threads fs kernelBody state env ∧
      Resource.Sum scale (blocks.map BlockWitness.owned)
        (familyResource (gridKeys (launchGrid m n tile)) source
          (loopCredits m n k tile) (tileProtocol (tileCount k tile))) := by
  dsimp only
  let source := ((initialResource a b c m n k tile bytes).allocate scale
    (scratchCells scratch (launchGrid m n tile)) initial).memory
  let make (block : Fin (launchGrid m n tile).blockCount) (tid : Fin (tile * tile)) :
      Participant scale (barrierTable scratch (tile * tile))
        (fun _ _ _ => False)
        (fun key => KernelFinished scratch (tile * tile) key (matrixShares a b c m n k tile key)) kernelBody.loopBound := {
    key := ⟨block.val, tid.val⟩
    state := .run fs kernelBody state env (some ⟨launchGrid m n tile, ⟨block, tid⟩⟩)
    owned := familyResource [⟨block.val, tid.val⟩]
      (source.withShares (threadShares a b c scratch m n k tile ⟨block.val, tid.val⟩))
      ((tileCount k tile) * (tile + 1)) (tileProtocol (tileCount k tile))
    proof := launched_thread dimensions separateA separateB block tid bindA bindB bindC bindShared
      mEq tileEq nEq kEq bytes initial
    bounded := Nat.le_refl _
    tokens := by
      intro other different
      simp only [familyResource, familyTokens, List.mem_singleton, different, ↓reduceIte]
      exact ⟨True.intro, True.intro⟩ }
  have partition := launch_resource_partition (a := a) (b := b) (c := c) (scratch := scratch)
    dimensions bytes initial
  have summed : Resource.Sum scale ((List.finRange (launchGrid m n tile).blockCount).flatMap
      fun b => (List.finRange (tile * tile)).map fun t => (make b t).owned)
      (familyResource (gridKeys (launchGrid m n tile)) source (loopCredits m n k tile) (tileProtocol (tileCount k tile))) := by
    simp only [gridKeys, List.map_flatMap, List.map_map, Function.comp_def] at partition ⊢
    exact partition
  exact initial_blocks (grid := launchGrid m n tile) make (fun _ _ => rfl) _ summed

/-- Completed blocks retain exactly the launch footprint and have spent every loop credit. -/
theorem launch_completed (dimensions : ValidDimensions m n k tile)
    (blocks : List (BlockWitness scale (barrierTable scratch (tile * tile)) (launchGrid m n tile)
      (fun _ _ _ => False)
      (fun key => KernelFinished scratch (tile * tile) key (matrixShares a b c m n k tile key)) bound))
    (layout : blocks.map BlockWitness.index = List.finRange (launchGrid m n tile).blockCount)
    (summed : Resource.Sum scale (blocks.map BlockWitness.owned) resource)
    (finished : ∃ results : List (List Outcome), blocks.map BlockWitness.states = results.map (List.map ThreadState.done)) :
    (∀ address, OwnedCell.amount (resource.memory address) =
      (if address ∈ globalCells a b c m n k then scale.denominator else 0) +
      (if InSharedGrid scratch (launchGrid m n tile) address then scale.denominator else 0)) ∧ resource.credits = 0 := by
  let participants := blocks.flatMap BlockWitness.participants
  have allPost : ∀ p ∈ participants,
      OwnedMemory.HasShares (threadShares a b c scratch m n k tile p.key) p.owned.memory ∧ p.owned.credits = 0 := by
    intro p member
    obtain ⟨block, hb, hp⟩ := List.mem_flatMap.mp member
    have doneBlock : ∃ results : List Outcome, block.states = results.map ThreadState.done := by
      obtain ⟨results, done⟩ := finished
      have member : block.states ∈ blocks.map BlockWitness.states := List.mem_map.mpr ⟨block, hb, rfl⟩
      rw [done] at member
      obtain ⟨outcomes, _, equal⟩ := List.mem_map.mp member
      exact ⟨outcomes, equal.symm⟩
    obtain ⟨result, _, post⟩ := block.exits doneBlock hp
    cases result with
    | normal s => exact False.elim post
    | returned values => exact post.footprint
  have keyLayout : participants.map Participant.key = gridKeys (launchGrid m n tile) := by
    simp only [participants, List.map_flatMap]
    have equal : (blocks.map BlockWitness.index).flatMap (fun b =>
        (List.finRange (tile * tile)).map fun t => ThreadKey.mk b.val t.val) =
        gridKeys (launchGrid m n tile) := by rw [layout]; rfl
    rw [← equal, List.flatMap_map]
    apply congrArg (fun f => blocks.flatMap f)
    funext block
    exact block.layout
  have total : Resource.Sum scale (participants.map Participant.owned) resource := by
    have expanded := summed.expand (fun block _ => block.summed)
    simpa only [participants, List.map_flatMap] using expanded
  constructor
  · intro address
    have amounts := total.memory.amount address
    simp only [List.map_map, Function.comp_def] at amounts
    rw [amounts]
    have values : (participants.map fun p => OwnedCell.amount (p.owned.memory address)) =
        participants.map (fun p => threadShares a b c scratch m n k tile p.key address) :=
      List.map_congr_left (fun p hp => (allPost p hp).1 address)
    rw [values]
    have reindex := congrArg (fun keys : List ThreadKey =>
      (keys.map (fun key => threadShares a b c scratch m n k tile key address)).sum) keyLayout
    simp only [List.map_map, Function.comp_def] at reindex
    rw [reindex, gridKeys_sum]
    exact (allocated_shares dimensions (fun _ => 0) (fun _ => 0) address).trans
      (allocation_amount dimensions (fun _ => 0) (fun _ => 0) address)
  · rw [total.credits]
    simp only [List.map_map, Function.comp_def]
    have values : participants.map (fun p => p.owned.credits) = participants.map (fun _ => 0) :=
      List.map_congr_left (fun p hp => (allPost p hp).2)
    rw [values, sum_zeros]

theorem MatrixOwnership.of_amount (valid : r.memory.Valid scale)
    (amount : ∀ address, OwnedCell.amount (r.memory address) =
      if address ∈ globalCells a b c m n k then scale.denominator else 0) :
    MatrixOwnership a b c m n k r := by
  let bytes := fun address => ((r.memory address).map OwnedCell.value).getD 0
  refine ⟨bytes, ?_⟩
  funext address
  have h := amount address
  cases found : r.memory address with
  | none =>
    by_cases member : address ∈ globalCells a b c m n k
    · simp only [found, OwnedCell.amount, Option.map_none, Option.getD_none, member, ↓reduceIte] at h
      exact False.elim (Nat.ne_of_gt scale.positive h.symm)
    · simp only [Resource.allocate, member, ↓reduceIte, Resource.empty, OwnedMemory.empty]
  | some cell =>
    by_cases member : address ∈ globalCells a b c m n k
    · simp only [found, OwnedCell.amount, Option.map_some, Option.getD_some, member, ↓reduceIte] at h
      simp only [Resource.allocate, member, ↓reduceIte]
      congr 1
      cases cell
      simp_all [bytes]
    · have positive := (valid.2 address cell found).1
      simp only [found, OwnedCell.amount, Option.map_some, Option.getD_some, member, ↓reduceIte] at h
      omega

theorem launch_dispose {resource : Resource} (dimensions : ValidDimensions m n k tile)
    (valid : resource.Valid scale)
    (amount : ∀ address, OwnedCell.amount (resource.memory address) =
      (if address ∈ globalCells a b c m n k then scale.denominator else 0) +
      (if InSharedGrid scratch (launchGrid m n tile) address then scale.denominator else 0)) :
    MatrixOwnership a b c m n k
      (resource.eraseTokens.dispose (scratchCells scratch (launchGrid m n tile))) := by
  apply MatrixOwnership.of_amount (Resource.dispose_valid (Resource.eraseTokens_valid valid)).1
  have sizeBound : 2 * (launchGrid m n tile).threadsPerBlock < 2^64 := by
    simpa [launchGrid, Nat.mul_assoc] using dimensions.sharedBound
  intro address
  by_cases shared : address ∈ scratchCells scratch (launchGrid m n tile)
  · have inside := (scratchCells_member sizeBound).mp shared
    have outside : address ∉ globalCells a b c m n k := by
      intro member
      have h := globalCells_space member
      rw [inside.1] at h
      cases h
    simp only [Resource.dispose, shared, ↓reduceIte, OwnedCell.amount, Option.map_none, Option.getD_none,
      outside, ite_false]
  · have outside : ¬ InSharedGrid scratch (launchGrid m n tile) address :=
      fun h => shared ((scratchCells_member sizeBound).mpr h)
    simp only [Resource.dispose, shared, ite_false, Resource.eraseTokens]
    simpa only [outside, ite_false, Nat.add_zero] using amount address

/-- ABI memory bindings and scalar values shared by every launched thread. -/
structure KernelBindings (env : MemoryEnv) (state : State)
    (a b c scratch : MemRef) (m n k tile : Nat) : Prop where
  inputA : env "a" = some (.global, a)
  inputB : env "b" = some (.global, b)
  output : env "c" = some (.global, c)
  shared : env "shared" = some (.shared, scratch)
  rowsValue : state "m" = .u64 (BitVec.ofNat 64 m)
  tileValue : state "tile" = .u64 (BitVec.ofNat 64 tile)
  colsValue : state "n" = .u64 (BitVec.ofNat 64 n)
  reductionValue : state "k" = .u64 (BitVec.ofNat 64 k)

/-- A collective certificate for every bounded grid, including partial tiles, independent of scheduling. -/
theorem kernel_certificate (dimensions : ValidDimensions m n k tile)
    (separateA : c ≠ a) (separateB : c ≠ b)
    (bindings : KernelBindings env state a b c scratch m n k tile)
    (bytes initial : Address → BitVec 8) :
    Nonempty (KernelCertificate scale fs env (launchGrid m n tile) kernelBody state
      ((initialResource a b c m n k tile bytes).allocate scale
        (scratchCells scratch (launchGrid m n tile)) initial)
      (fun _ r => let disposed := r.dispose (scratchCells scratch (launchGrid m n tile))
        MatrixOwnership a b c m n k disposed ∧ disposed.TokenFree ∧ disposed.credits = 0)) := by
  rcases bindings with ⟨bindA, bindB, bindC, bindShared, mEq, tileEq, nEq, kEq⟩
  obtain ⟨blocks, layout, states, summed⟩ := launch_initial (fs := fs) dimensions separateA separateB
    bindA bindB bindC bindShared mEq tileEq nEq kEq bytes initial
  have widthBound : tile * tile ≤ scale.denominator := by
    have h := dimensions.sharedBound
    change tile * tile ≤ 2^64
    have h' : 2 * (tile * tile) < 2^64 := by simpa only [Nat.mul_assoc] using h
    omega
  refine ⟨{
    table := barrierTable scratch (tile * tile)
    tableValid := barrierTable_valid (Nat.mul_pos dimensions.tilePositive dimensions.tilePositive) widthBound
    normal := fun _ _ _ => False
    returned := fun key => KernelFinished scratch (tile * tile) key (matrixShares a b c m n k tile key)
    bound := kernelBody.loopBound
    initial := blocks
    layout := layout
    states := states
    privateOwned := _
    summed := summed
    ownership := rfl
    normalExit := fun _ _ _ h => False.elim h
    returnExit := fun _ _ _ h => h.finished
    collect := ?_ }⟩
  intro blocks resource layout summed done
  obtain ⟨amount, credits⟩ := launch_completed dimensions blocks layout summed done
  exact ⟨launch_dispose dimensions summed.valid amount, ⟨rfl, rfl⟩, credits⟩


end CatenaLean.Stdlib.TiledMatmul
