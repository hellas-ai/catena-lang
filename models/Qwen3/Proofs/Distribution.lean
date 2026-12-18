import Qwen3.Proofs.Parallel

namespace CatenaLean.Models.Qwen3.Proofs
namespace Distribution
open Stdlib.TiledMatmul

/-- Full cells may be assigned to one writer or shared by every launch participant.
The remainder belongs to the first participant, so splitting is exact. -/
def shares (grid : Grid) (memory : OwnedMemory)
    (writer : Address → Option ThreadKey) (key : ThreadKey) (a : Address) : Nat :=
  if OwnedCell.amount (memory a) = 0 then 0 else
  match writer a with
  | some owner => if key = owner then scale.denominator else 0
  | none => (if key = ⟨0, 0⟩ then scale.denominator - grid.blockCount * grid.threadsPerBlock else 0) + 1

theorem balanced {memory : OwnedMemory} (bounds : grid.Bounded)
    (full : ∀ a, OwnedCell.amount (memory a) = 0 ∨ OwnedCell.amount (memory a) = scale.denominator)
    (owners : ∀ a key, writer a = some key → key ∈ gridKeys grid) :
    ∀ a, ((gridKeys grid).map fun key => shares grid memory writer key a).sum =
      OwnedCell.amount (memory a) := by
  have limits := bounds
  simp only [Grid.Bounded, Grid.valid, Bool.and_eq_true, decide_eq_true_eq] at limits
  intro a
  rcases full a with absent | present
  · simp only [shares, absent, ↓reduceIte]
    rw [sum_zeros]
  · have nonzero : OwnedCell.amount (memory a) ≠ 0 := by rw [present]; exact Nat.ne_of_gt scale.positive
    simp only [shares, nonzero, ↓reduceIte]
    cases hw : writer a with
    | some owner =>
      rw [sum_marked _ gridKeys_nodup]
      simp only [owners a owner hw, ↓reduceIte, present]
    | none =>
      rw [sum_add, sum_marked _ gridKeys_nodup, sum_ones, gridKeys_length]
      have first : ThreadKey.mk 0 0 ∈ gridKeys grid := gridKeys_member.mpr ⟨limits.1.1, limits.1.2⟩
      rw [ite_eq_left first, present]
      have bound : grid.blockCount * grid.threadsPerBlock ≤ scale.denominator := Nat.le_of_lt limits.2
      omega

theorem readable {memory : OwnedMemory} (present : OwnedCell.amount (memory a) ≠ 0) (readOnly : writer a = none) :
    0 < shares grid memory writer key a := by
  simp only [shares, present, ↓reduceIte, readOnly]
  omega

theorem writable {memory : OwnedMemory} (present : OwnedCell.amount (memory a) ≠ 0) (owner : writer a = some key) :
    shares grid memory writer key a = scale.denominator := by
  simp [shares, present, owner]

/-- Ownership of a contiguous output region, one word per global thread. -/
def wordWriter (grid : Grid) (memory : MemRef) (base count : Nat) (a : Address) : Option ThreadKey :=
  if a.space = .global ∧ a.memory = memory ∧ a.blockId = 0 ∧
      base * 4 ≤ a.index.toNat ∧ a.index.toNat < (base + count) * 4 then
    let item := (a.index.toNat - base * 4) / 4
    some ⟨item / grid.threadsPerBlock, item % grid.threadsPerBlock⟩
  else none

theorem wordWriter_member {memory : MemRef} (positive : 0 < grid.threadsPerBlock)
    (coverage : count ≤ grid.blockCount * grid.threadsPerBlock)
    (assigned : wordWriter grid memory base count a = some key) : key ∈ gridKeys grid := by
  unfold wordWriter at assigned
  split at assigned
  · rename_i inside
    have index : (a.index.toNat - base * 4) / 4 < count := by omega
    have block : (a.index.toNat - base * 4) / 4 / grid.threadsPerBlock < grid.blockCount :=
      (Nat.div_lt_iff_lt_mul positive).mpr (Nat.lt_of_lt_of_le index coverage)
    cases Option.some.inj assigned
    exact gridKeys_member.mpr ⟨block, Nat.mod_lt _ positive⟩
  · contradiction

theorem wordWriter_at {memory : MemRef} (inside : item < count) (byte : i < 4)
    (bounded : (base + count) * 4 < 2^64) :
    wordWriter grid memory base count ⟨.global, memory, BitVec.ofNat 64 ((base + item) * 4 + i), 0⟩ =
      some ⟨item / grid.threadsPerBlock, item % grid.threadsPerBlock⟩ := by
  have bound : (base + item) * 4 + i < 2^64 := by omega
  have offset : (((base + item) * 4 + i) - base * 4) / 4 = item := by omega
  simp only [wordWriter, BitVec.toNat_ofNat, Nat.mod_eq_of_lt bound]
  rw [ite_eq_left (by exact ⟨True.intro, True.intro, True.intro, by omega, by omega⟩), offset]

theorem wordWriter_outside {memory : MemRef} (separate : a.space ≠ .global ∨ a.memory ≠ memory ∨ a.blockId ≠ 0 ∨
    a.index.toNat < base * 4 ∨ (base + count) * 4 ≤ a.index.toNat) :
    wordWriter grid memory base count a = none := by
  unfold wordWriter
  rw [ite_eq_right]
  rcases separate with h | h | h | h | h <;> simp_all <;> omega

/-- One block owns a row; its 128 lanes own strided columns. This also permits
in-place normalization because each input element is read by its output owner. -/
def rowWriter (memory : MemRef) (base rows width : Nat) (a : Address) : Option ThreadKey :=
  if a.space = .global ∧ a.memory = memory ∧ a.blockId = 0 ∧
      base * 4 ≤ a.index.toNat ∧ a.index.toNat < (base + rows * width) * 4 then
    let item := (a.index.toNat - base * 4) / 4
    some ⟨item / width, item % width % 128⟩
  else none

theorem rowWriter_member {memory : MemRef} (positive : 0 < width)
    (lanes : grid.threadsPerBlock = 128)
    (assigned : rowWriter memory base grid.blockCount width a = some key) : key ∈ gridKeys grid := by
  unfold rowWriter at assigned
  split at assigned
  · rename_i inside
    have index : (a.index.toNat - base * 4) / 4 < grid.blockCount * width := by omega
    have block : (a.index.toNat - base * 4) / 4 / width < grid.blockCount :=
      (Nat.div_lt_iff_lt_mul positive).mpr index
    cases Option.some.inj assigned
    exact gridKeys_member.mpr ⟨block, by rw [lanes]; exact Nat.mod_lt _ (by decide)⟩
  · contradiction

theorem rowWriter_at {memory : MemRef} (rowBound : row < rows) (colBound : col < width)
    (byteBound : i < 4) (bounded : (base + rows * width) * 4 < 2^64) :
    rowWriter memory base rows width
      ⟨.global, memory, BitVec.ofNat 64 ((base + row * width + col) * 4 + i), 0⟩ =
      some ⟨row, col % 128⟩ := by
  have indexBound := matrix_index_bound rowBound colBound
  have bound : (base + row * width + col) * 4 + i < 2^64 := by omega
  have offset : (((base + row * width + col) * 4 + i) - base * 4) / 4 = row * width + col := by omega
  have div : (row * width + col) / width = row := by
    simp [Nat.add_comm, Nat.add_mul_div_right, Nat.div_eq_of_lt colBound, show 0 < width by omega]
  have mod : (row * width + col) % width = col := by simp [Nat.add_mod, Nat.mod_eq_of_lt colBound]
  simp only [rowWriter, BitVec.toNat_ofNat, Nat.mod_eq_of_lt bound]
  rw [ite_eq_left (by exact ⟨True.intro, True.intro, True.intro, by omega, by omega⟩), offset, div, mod]

theorem rowWriter_outside {memory : MemRef} (separate : a.space ≠ .global ∨ a.memory ≠ memory ∨ a.blockId ≠ 0 ∨
    a.index.toNat < base * 4 ∨ (base + rows * width) * 4 ≤ a.index.toNat) :
    rowWriter memory base rows width a = none := by
  unfold rowWriter
  rw [ite_eq_right]
  rcases separate with h | h | h | h | h <;> simp_all <;> omega

/-- RoPE assigns both half-head words to the same global participant. -/
def pairWriter (grid : Grid) (memory : MemRef) (base count : Nat) (a : Address) : Option ThreadKey :=
  if a.space = .global ∧ a.memory = memory ∧ a.blockId = 0 ∧
      base*4 ≤ a.index.toNat ∧ a.index.toNat < (base+count*2)*4 then
    let word := (a.index.toNat-base*4)/4
    let item := (word/128)*64+word%64
    some ⟨item/grid.threadsPerBlock, item%grid.threadsPerBlock⟩
  else none

theorem pairWriter_member {memory : MemRef} (positive : 0 < grid.threadsPerBlock)
    (aligned : count % 64 = 0) (coverage : count ≤ grid.blockCount * grid.threadsPerBlock)
    (assigned : pairWriter grid memory base count a = some key) : key ∈ gridKeys grid := by
  unfold pairWriter at assigned
  split at assigned
  · rename_i inside
    have wordBound : (a.index.toNat-base*4)/4 < count*2 := by omega
    have itemBound : (((a.index.toNat-base*4)/4)/128)*64+((a.index.toNat-base*4)/4)%64 < count := by omega
    cases Option.some.inj assigned
    exact gridKeys_member.mpr ⟨(Nat.div_lt_iff_lt_mul positive).mpr (Nat.lt_of_lt_of_le itemBound coverage), Nat.mod_lt _ positive⟩
  · contradiction

theorem pairWriter_at {memory : MemRef} (inside : item < count) (aligned : count % 64 = 0)
    (half : shift = 0 ∨ shift = 64) (byteBound : i < 4) (bounded : (base+count*2)*4 < 2^64) :
    pairWriter grid memory base count
      ⟨.global, memory, BitVec.ofNat 64 ((base+(item/64)*128+item%64+shift)*4+i), 0⟩ =
      some ⟨item/grid.threadsPerBlock, item%grid.threadsPerBlock⟩ := by
  have wordBound : (item/64)*128+item%64+shift < count*2 := by rcases half with rfl | rfl <;> omega
  have bound : (base+(item/64)*128+item%64+shift)*4+i < 2^64 := by omega
  have offset : (((base+(item/64)*128+item%64+shift)*4+i)-base*4)/4 = (item/64)*128+item%64+shift := by omega
  have owner : (((item/64)*128+item%64+shift)/128)*64+((item/64)*128+item%64+shift)%64 = item := by
    rcases half with rfl | rfl <;> omega
  simp only [pairWriter, BitVec.toNat_ofNat, Nat.mod_eq_of_lt bound]
  rw [ite_eq_left (by exact ⟨True.intro, True.intro, True.intro, by omega, by omega⟩), offset, owner]

end Distribution
end CatenaLean.Models.Qwen3.Proofs
