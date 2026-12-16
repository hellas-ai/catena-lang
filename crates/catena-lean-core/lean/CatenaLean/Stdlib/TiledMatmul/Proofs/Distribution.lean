import CatenaLean.Stdlib.TiledMatmul.Proofs.Kernel

namespace CatenaLean.Stdlib.TiledMatmul

def outputAddress (c : MemRef) (n tile : Nat) (key : ThreadKey) : Address :=
  ⟨.global, c, BitVec.ofNat 64
    (outputRow n tile key.block key.thread * n + outputCol n tile key.block key.thread), 0⟩

def inputReaderShare (threads : Nat) (key : ThreadKey) : Nat :=
  (if key.block = 0 ∧ key.thread = 0 then scale.denominator - threads else 0) + 1

/-- Padded threads synchronize but do not own an output cell. -/
def ActiveOutput (m n tile : Nat) (key : ThreadKey) : Prop :=
  outputRow n tile key.block key.thread < m ∧ outputCol n tile key.block key.thread < n

instance : Decidable (ActiveOutput m n tile key) := inferInstanceAs (Decidable (_ ∧ _))

/-- Inputs are shared by all readers. Each output cell has one exclusive writer. -/
def matrixShares (a b c : MemRef) (m n k tile : Nat) (key : ThreadKey) (address : Address) : Nat :=
  if address ∈ matrixCells a (m * k) ++ matrixCells b (k * n) then
    inputReaderShare (threadCount m n tile) key
  else if ActiveOutput m n tile key ∧ address = outputAddress c n tile key then scale.denominator else 0

theorem matrixCells_member (bound : index < size) :
    (Address.mk .global name (BitVec.ofNat 64 index) 0) ∈ matrixCells name size :=
  List.mem_map.mpr ⟨index, List.mem_range.mpr bound, rfl⟩

theorem matrixCells_memory (member : address ∈ matrixCells name size) : address.memory = name := by
  obtain ⟨index, _, rfl⟩ := List.mem_map.mp member
  rfl

theorem matrixShares_readA (bound : index < m * k) :
    0 < matrixShares a b c m n k tile key ⟨.global, a, BitVec.ofNat 64 index, 0⟩ := by
  have member := matrixCells_member (name := a) bound
  simp [matrixShares, member, inputReaderShare]

theorem matrixShares_readB (bound : index < k * n) :
    0 < matrixShares a b c m n k tile key ⟨.global, b, BitVec.ofNat 64 index, 0⟩ := by
  have member := matrixCells_member (name := b) bound
  simp [matrixShares, member, inputReaderShare]

theorem matrixShares_writeC (active : ActiveOutput m n tile key) (separateA : c ≠ a) (separateB : c ≠ b) :
    matrixShares a b c m n k tile key (outputAddress c n tile key) = scale.denominator := by
  have outside : outputAddress c n tile key ∉ matrixCells a (m * k) ++ matrixCells b (k * n) := by
    intro member
    rcases List.mem_append.mp member with left | right
    · exact separateA (matrixCells_memory left)
    · exact separateB (matrixCells_memory right)
  simp [matrixShares, outside, active]

theorem sum_constant (keys : List α) (amount : Nat) :
    (keys.map (fun _ => amount)).sum = keys.length * amount := by
  induction keys with
  | nil => simp
  | cons _ _ ih => simp [ih, Nat.succ_mul, Nat.add_comm]

theorem inputReaderShare_sum (dimensions : ValidDimensions m n k tile) :
    ((List.finRange (launchGrid m n tile).blockCount).map (fun block =>
      ((List.finRange (tile * tile)).map (fun tid =>
        inputReaderShare (threadCount m n tile) ⟨block.val, tid.val⟩)).sum)).sum = scale.denominator := by
  let grid := launchGrid m n tile
  have bounded := launchGrid_bounded dimensions
  simp only [Grid.Bounded, Grid.valid, Bool.and_eq_true, decide_eq_true_eq] at bounded
  have widthPositive : 0 < tile * tile := bounded.1.2
  let firstThread : Fin (tile * tile) := ⟨0, widthPositive⟩
  let firstBlock : Fin grid.blockCount := ⟨0, bounded.1.1⟩
  have inner (block : Fin grid.blockCount) :
      ((List.finRange (tile * tile)).map (fun tid =>
        inputReaderShare (threadCount m n tile) ⟨block.val, tid.val⟩)).sum =
      (if block = firstBlock then scale.denominator - threadCount m n tile else 0) + tile * tile := by
    have rewrite (tid : Fin (tile * tile)) :
        inputReaderShare (threadCount m n tile) ⟨block.val, tid.val⟩ =
        (if tid = firstThread then
          (if block = firstBlock then scale.denominator - threadCount m n tile else 0) else 0) + 1 := by
      have ht : tid.val = 0 ↔ tid = firstThread := ⟨fun h => Fin.ext h, fun h => by subst tid; rfl⟩
      have hb : block.val = 0 ↔ block = firstBlock := ⟨fun h => Fin.ext h, fun h => by subst block; rfl⟩
      simp only [inputReaderShare, ht, hb]
      by_cases b : block = firstBlock <;> by_cases t : tid = firstThread <;> simp [b, t]
    simp only [rewrite]
    rw [sum_add, sum_marked _ (List.finRange_nodup _), sum_ones]
    simp [List.finRange]
  simp only [inner]
  rw [sum_add, sum_marked _ (List.finRange_nodup _), sum_constant]
  have member : firstBlock ∈ List.finRange grid.blockCount := by simp [List.finRange]
  simp only [member, ↓reduceIte, List.length_finRange]
  have size := launchGrid_size dimensions
  change grid.blockCount * (tile * tile) = threadCount m n tile at size
  rw [size]
  rw [if_pos (by simp [List.finRange])]
  have bound := dimensions.gridBound
  change scale.denominator - threadCount m n tile + threadCount m n tile = scale.denominator
  change threadCount m n tile < scale.denominator at bound
  omega

theorem outputAddress_injective (dimensions : ValidDimensions m n k tile)
    (b b' : Fin (launchGrid m n tile).blockCount) (t t' : Fin (tile * tile))
    (active : ActiveOutput m n tile ⟨b.val, t.val⟩)
    (active' : ActiveOutput m n tile ⟨b'.val, t'.val⟩)
    (equal : outputAddress c n tile ⟨b.val, t.val⟩ = outputAddress c n tile ⟨b'.val, t'.val⟩) :
    b = b' ∧ t = t' := by
  have left := Nat.lt_trans (output_offset_bound active.1 active.2) dimensions.outputBound
  have right := Nat.lt_trans (output_offset_bound active'.1 active'.2) dimensions.outputBound
  have indexEq := congrArg (fun address : Address => address.index.toNat) equal
  simp only [outputAddress, BitVec.toNat_ofNat, Nat.mod_eq_of_lt left, Nat.mod_eq_of_lt right] at indexEq
  exact output_injective dimensions b b' t t' active.2 active'.2 indexEq

private theorem sum_pair_marked (b : Fin blocks) (t : Fin threads) (amount : Nat) :
    ((List.finRange blocks).map (fun b' => ((List.finRange threads).map
      (fun t' => if b' = b ∧ t' = t then amount else 0)).sum)).sum = amount := by
  have inner (b' : Fin blocks) : ((List.finRange threads).map
      (fun t' => if b' = b ∧ t' = t then amount else 0)).sum = if b' = b then amount else 0 := by
    by_cases same : b' = b
    · simp only [same, true_and]
      rw [sum_marked _ (List.finRange_nodup _)]
      simp [List.finRange]
    · simp only [same, false_and, ↓reduceIte]
      exact sum_zeros _
  simp only [inner]
  rw [sum_marked _ (List.finRange_nodup _)]
  simp [List.finRange]

theorem outputShare_sum (dimensions : ValidDimensions m n k tile) (address : Address) :
    ((List.finRange (launchGrid m n tile).blockCount).map (fun block =>
      ((List.finRange (tile * tile)).map (fun tid =>
        if ActiveOutput m n tile ⟨block.val, tid.val⟩ ∧ address = outputAddress c n tile ⟨block.val, tid.val⟩ then scale.denominator else 0)).sum)).sum =
      if address ∈ matrixCells c (m * n) then scale.denominator else 0 := by
  by_cases member : address ∈ matrixCells c (m * n)
  · obtain ⟨index, inside, rfl⟩ := List.mem_map.mp member
    obtain ⟨b, t, row, col, same⟩ := output_surjective dimensions index (List.mem_range.mp inside)
    have addressEq : (Address.mk .global c (BitVec.ofNat 64 index) 0) =
        outputAddress c n tile ⟨b.val, t.val⟩ := by simp [outputAddress, same]
    have iffOwner (b' : Fin (launchGrid m n tile).blockCount) (t' : Fin (tile * tile)) :
        (ActiveOutput m n tile ⟨b'.val, t'.val⟩ ∧ (Address.mk .global c (BitVec.ofNat 64 index) 0) = outputAddress c n tile ⟨b'.val, t'.val⟩) ↔
        b' = b ∧ t' = t := by
      rw [addressEq]
      constructor
      · rintro ⟨active, equal⟩
        have eqs := outputAddress_injective dimensions b b' t t' ⟨row, col⟩ active equal
        exact ⟨eqs.1.symm, eqs.2.symm⟩
      · rintro ⟨rfl, rfl⟩; exact ⟨⟨row, col⟩, rfl⟩
    simp only [iffOwner]
    rw [sum_pair_marked]
    simp [matrixCells_member (List.mem_range.mp inside)]
  · have outside (b : Fin (launchGrid m n tile).blockCount) (t : Fin (tile * tile)) :
        ¬ (ActiveOutput m n tile ⟨b.val, t.val⟩ ∧ address = outputAddress c n tile ⟨b.val, t.val⟩) := by
      rintro ⟨active, equal⟩
      apply member
      rw [equal]
      exact matrixCells_member (output_offset_bound active.1 active.2)
    simp only [outside, ↓reduceIte, sum_zeros, member]

theorem matrixShares_sum (dimensions : ValidDimensions m n k tile) (address : Address) :
    ((List.finRange (launchGrid m n tile).blockCount).map (fun block =>
      ((List.finRange (tile * tile)).map (fun tid =>
        matrixShares a b c m n k tile ⟨block.val, tid.val⟩ address)).sum)).sum =
      if address ∈ globalCells a b c m n k then scale.denominator else 0 := by
  by_cases input : address ∈ matrixCells a (m * k) ++ matrixCells b (k * n)
  · simp only [matrixShares, input, ↓reduceIte]
    rw [inputReaderShare_sum dimensions]
    have member : address ∈ globalCells a b c m n k := by
      exact List.mem_append_left _ input
    simp [member]
  · simp only [matrixShares, input, ↓reduceIte]
    rw [outputShare_sum dimensions]
    have members : address ∈ globalCells a b c m n k ↔ address ∈ matrixCells c (m * n) := by
      change address ∈ (matrixCells a (m * k) ++ matrixCells b (k * n)) ++ matrixCells c (m * n) ↔ _
      simp only [List.mem_append, input, false_or]
    simp only [members]

def familyTokens (keys : List ThreadKey) (value : α) : TokenMap α :=
  fun key => if key ∈ keys then some value else none

def InSharedGrid (scratch : MemRef) (grid : Grid) (address : Address) : Prop :=
  address.space = .shared ∧ address.memory = scratch ∧ address.blockId < grid.blockCount ∧
    address.index.toNat < 2 * grid.threadsPerBlock

instance : Decidable (InSharedGrid scratch grid address) :=
  inferInstanceAs (Decidable (_ ∧ _ ∧ _ ∧ _))

theorem writerShares_sum (positive : 0 < grid.threadsPerBlock) (address : Address) :
    ((List.finRange grid.blockCount).map (fun block =>
      ((List.finRange grid.threadsPerBlock).map (fun tid =>
        writerShares scratch grid.threadsPerBlock ⟨block.val, tid.val⟩ address)).sum)).sum =
      if InSharedGrid scratch grid address then scale.denominator else 0 := by
  simp only [writers_total positive]
  by_cases inside : InSharedGrid scratch grid address
  · let owner : Fin grid.blockCount := ⟨address.blockId, inside.2.2.1⟩
    have equivalent (block : Fin grid.blockCount) :
        InShared scratch grid.threadsPerBlock ⟨block.val, 0⟩ address ↔ block = owner := by
      constructor
      · intro held; exact Fin.ext held.2.2.1.symm
      · intro same; subst block; exact ⟨inside.1, inside.2.1, rfl, inside.2.2.2⟩
    simp only [equivalent]
    rw [sum_marked _ (List.finRange_nodup _)]
    simp [List.finRange, inside]
  · have outside (block : Fin grid.blockCount) :
        ¬ InShared scratch grid.threadsPerBlock ⟨block.val, 0⟩ address := by
      intro held
      apply inside
      exact ⟨held.1, held.2.1, by rw [held.2.2.1]; exact block.isLt, held.2.2.2⟩
    simp only [outside, ↓reduceIte, sum_zeros, inside]

def scratchCells (scratch : MemRef) (grid : Grid) : List Address :=
  (List.range grid.blockCount).flatMap fun block => (List.range (2 * grid.threadsPerBlock)).map
    fun index => ⟨.shared, scratch, BitVec.ofNat 64 index, block⟩

theorem scratchCells_member (bound : 2 * grid.threadsPerBlock < 2^64) :
    address ∈ scratchCells scratch grid ↔ InSharedGrid scratch grid address := by
  constructor
  · intro member
    obtain ⟨block, blockBound, member⟩ := List.mem_flatMap.mp member
    obtain ⟨index, indexBound, rfl⟩ := List.mem_map.mp member
    have small := Nat.lt_trans (List.mem_range.mp indexBound) bound
    exact ⟨rfl, rfl, List.mem_range.mp blockBound,
      by simpa [Nat.mod_eq_of_lt small] using List.mem_range.mp indexBound⟩
  · intro inside
    obtain ⟨space, name, block, index⟩ := inside
    apply List.mem_flatMap.mpr
    refine ⟨address.blockId, List.mem_range.mpr block, ?_⟩
    apply List.mem_map.mpr
    refine ⟨address.index.toNat, List.mem_range.mpr index, ?_⟩
    cases address
    simp_all

def threadShares (a b c scratch : MemRef) (m n k tile : Nat) (key : ThreadKey) (address : Address) : Nat :=
  matrixShares a b c m n k tile key address + writerShares scratch (tile * tile) key address

theorem globalCells_space (member : address ∈ globalCells a b c m n k) : address.space = .global := by
  have one (name : MemRef) (size : Nat) (member : address ∈ matrixCells name size) : address.space = .global := by
    obtain ⟨_, _, rfl⟩ := List.mem_map.mp member
    rfl
  rcases List.mem_append.mp member with left | right
  · rcases List.mem_append.mp left with left | right
    · exact one _ _ left
    · exact one _ _ right
  · exact one _ _ right

private theorem disjoint_allocation_amount (denominator : Nat) (left right : List Address)
    (disjoint : ∀ a, a ∈ right → a ∉ left) (bytes initial : Address → BitVec 8) (address : Address) :
    OwnedCell.amount (if address ∈ right then some ⟨initial address, denominator⟩ else
      if address ∈ left then some ⟨bytes address, denominator⟩ else none) =
    (if address ∈ left then denominator else 0) +
    (if address ∈ right then denominator else 0) := by
  by_cases hr : address ∈ right
  · have hl := disjoint address hr
    simp [hr, hl, OwnedCell.amount]
  · by_cases hl : address ∈ left <;> simp [hr, hl, OwnedCell.amount]

theorem allocation_amount (dimensions : ValidDimensions m n k tile)
    (bytes initial : Address → BitVec 8) (address : Address) :
    OwnedCell.amount (((initialResource a b c m n k tile bytes).allocate scale
      (scratchCells scratch (launchGrid m n tile)) initial).memory address) =
    (if address ∈ globalCells a b c m n k then scale.denominator else 0) +
    (if InSharedGrid scratch (launchGrid m n tile) address then scale.denominator else 0) := by
  have sizeBound : 2 * (launchGrid m n tile).threadsPerBlock < 2^64 := by
    simpa [launchGrid, Nat.mul_assoc] using dimensions.sharedBound
  have disjoint : ∀ address, address ∈ scratchCells scratch (launchGrid m n tile) →
      address ∉ globalCells a b c m n k := by
    intro address member global
    have hs := (scratchCells_member sizeBound).mp member
    have hg := globalCells_space global
    rw [hs.1] at hg
    cases hg
  have amount := disjoint_allocation_amount scale.denominator _ _ disjoint bytes initial address
  calc
    _ = _ := amount
    _ = _ := by simp only [scratchCells_member sizeBound]

/-- The launch's concrete allocation has exactly the sum of the thread footprints. -/
theorem allocated_shares (dimensions : ValidDimensions m n k tile)
    (bytes initial : Address → BitVec 8) (address : Address) :
    ((List.finRange (launchGrid m n tile).blockCount).map (fun block =>
      ((List.finRange (tile * tile)).map (fun tid =>
        threadShares a b c scratch m n k tile ⟨block.val, tid.val⟩ address)).sum)).sum =
    OwnedCell.amount (((initialResource a b c m n k tile bytes).allocate scale
      (scratchCells scratch (launchGrid m n tile)) initial).memory address) := by
  simp only [threadShares, sum_add]
  rw [matrixShares_sum dimensions]
  have sharedSum := writerShares_sum (grid := launchGrid m n tile) (scratch := scratch)
    (Nat.mul_pos dimensions.tilePositive dimensions.tilePositive) address
  simp only [launchGrid] at sharedSum
  simp only [launchGrid, sharedSum]
  exact (allocation_amount (a := a) (b := b) (c := c) (scratch := scratch)
    dimensions bytes initial address).symm


def familyResource (keys : List ThreadKey) (memory : OwnedMemory)
    (credits : Nat) (protocol : Protocol) : Resource :=
  ⟨memory, credits, familyTokens keys 0, familyTokens keys protocol⟩

theorem familyTokens_finite : (familyTokens keys value).Finite := by
  refine ⟨keys, ?_⟩
  intro key present
  by_cases member : key ∈ keys
  · exact member
  · exact False.elim (present (by simp [familyTokens, member]))

theorem familyTokens_uniform : (familyTokens keys value).Uniform := by
  intro a b x y _ ha hb
  simp only [familyTokens] at ha hb
  split at ha <;> split at hb <;> simp_all

theorem familyResource_valid {memory : OwnedMemory} (valid : memory.Valid scale) :
    (familyResource keys memory credits protocol).Valid scale :=
  ⟨valid, familyTokens_finite, familyTokens_finite, familyTokens_uniform, familyTokens_uniform⟩

theorem familyTokens_cons (absent : key ∉ keys) :
    TokenMap.Join (familyTokens [key] value) (familyTokens keys value) (familyTokens (key :: keys) value) := by
  constructor
  · intro other
    by_cases same : other = key
    · subst other; exact .inr (by simp [familyTokens, absent])
    · exact .inl (by simp [familyTokens, same])
  · funext other
    by_cases same : other = key <;> simp [familyTokens, TokenMap.union, same]

theorem familyResource_sum (distinct : keys.Nodup)
    (summed : OwnedMemory.Sum scale (keys.map memories) total) (valid : total.Valid scale) :
    Resource.Sum scale (keys.map (fun key => familyResource [key] (memories key) credits protocol))
      (familyResource keys total (keys.length * credits) protocol) := by
  induction keys generalizing total with
  | nil =>
    cases summed
    have emptyTokens {α : Type} (value : α) : familyTokens [] value = TokenMap.empty := by
      funext key
      simp [familyTokens, TokenMap.empty]
    simp only [List.map_nil, List.length_nil, Nat.zero_mul, familyResource, emptyTokens]
    exact Resource.Sum.nil
  | cons key keys ih =>
    cases summed with
    | cons joined rest =>
      have distinct' := List.nodup_cons.mp distinct
      have headValid := OwnedMemory.valid_left joined valid
      have restValid := OwnedMemory.valid_left (OwnedMemory.join_comm joined) valid
      refine .cons ?_ (ih distinct'.2 rest restValid)
      exact ⟨familyResource_valid headValid, familyResource_valid restValid,
        familyResource_valid valid, joined, by simp [familyResource, Nat.succ_mul, Nat.add_comm],
        familyTokens_cons distinct'.1, familyTokens_cons distinct'.1⟩

theorem familyResource_singleton : familyResource [key] mem credits protocol =
    ⟨mem, credits, TokenMap.singleton key 0, TokenMap.singleton key protocol⟩ := by
  unfold familyResource
  congr 1 <;> funext other <;> simp [familyTokens, TokenMap.singleton]


end CatenaLean.Stdlib.TiledMatmul
