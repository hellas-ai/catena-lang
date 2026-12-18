import Qwen3.Proofs.Linear
import Qwen3.Proofs.Distribution

namespace CatenaLean.Models.Qwen3.Proofs
namespace Linear
open Stdlib.TiledMatmul

/-- Inverse of the 16×16 output tiling. The four bytes of each word have one writer. -/
def writer (memory : MemRef) (base rows width : Nat) (a : Address) : Option ThreadKey :=
  if a.space = .global ∧ a.memory = memory ∧ a.blockId = 0 ∧
      base*4 ≤ a.index.toNat ∧ a.index.toNat < (base+rows*width)*4 then
    let word := (a.index.toNat-base*4)/4
    let row := word/width
    let col := word%width
    some ⟨(row/16)*((width+15)/16)+col/16, row%16*16+col%16⟩
  else none

theorem writer_member {memory : MemRef} (positive : 0 < width)
    (blocks : grid.blockCount = ((rows+15)/16)*((width+15)/16)) (lanes : grid.threadsPerBlock = 256)
    (assigned : writer memory base rows width a = some key) : key ∈ gridKeys grid := by
  unfold writer at assigned
  split at assigned
  · rename_i inside
    have wordBound : (a.index.toNat-base*4)/4 < rows*width := by omega
    have rowBound : (a.index.toNat-base*4)/4/width < rows := (Nat.div_lt_iff_lt_mul positive).mpr wordBound
    have colBound := Nat.mod_lt ((a.index.toNat-base*4)/4) positive
    have rowTile : (a.index.toNat-base*4)/4/width/16 < (rows+15)/16 := by omega
    have colTile : ((a.index.toNat-base*4)/4%width)/16 < (width+15)/16 := by omega
    cases Option.some.inj assigned
    apply gridKeys_member.mpr
    constructor
    · rw [blocks]; exact matrix_index_bound rowTile colTile
    · rw [lanes]; dsimp; omega
  · contradiction

theorem writer_at {memory : MemRef} (rowBound : r < rows) (colBound : c < width)
    (byteBound : i < 4) (bounded : (base+rows*width)*4 < 2^64) :
    writer memory base rows width ⟨.global, memory, BitVec.ofNat 64 ((base+r*width+c)*4+i), 0⟩ =
      some ⟨(r/16)*((width+15)/16)+c/16, r%16*16+c%16⟩ := by
  have indexBound := matrix_index_bound rowBound colBound
  have bound : (base+r*width+c)*4+i < 2^64 := by omega
  have offset : (((base+r*width+c)*4+i)-base*4)/4 = r*width+c := by omega
  have div : (r*width+c)/width = r := by
    simp [Nat.add_comm, Nat.add_mul_div_right, Nat.div_eq_of_lt colBound, show 0 < width by omega]
  have mod : (r*width+c)%width = c := by simp [Nat.add_mod, Nat.mod_eq_of_lt colBound]
  simp only [writer, BitVec.toNat_ofNat, Nat.mod_eq_of_lt bound]
  rw [ite_eq_left (by exact ⟨True.intro, True.intro, True.intro, by omega, by omega⟩), offset, div, mod]

theorem writer_outside {memory : MemRef} (separate : a.space ≠ .global ∨ a.memory ≠ memory ∨ a.blockId ≠ 0 ∨
    a.index.toNat < base*4 ∨ (base+rows*width)*4 ≤ a.index.toNat) : writer memory base rows width a = none := by
  unfold writer
  rw [ite_eq_right]
  rcases separate with h | h | h | h | h <;> simp_all <;> omega

/-- Decoding and re-encoding a block/lane returns the original participant. -/
theorem owner_coordinates (positive : 0 < columns) (laneBound : key.thread < 256) :
    ((row columns key)/16)*columns+(column columns key)/16 = key.block ∧
      (row columns key)%16*16+(column columns key)%16 = key.thread := by
  have rowDiv : row columns key/16 = key.block/columns := by
    simp [row, Nat.add_comm, Nat.add_mul_div_right, Nat.div_eq_of_lt (show key.thread/16 < 16 by omega)]
  have rowMod : row columns key%16 = key.thread/16 := by
    simp [row, Nat.add_mod, Nat.mod_eq_of_lt (show key.thread/16 < 16 by omega)]
  have colDiv : column columns key/16 = key.block%columns := by
    simp [column, columnBase, Nat.add_comm, Nat.add_mul_div_right,
      Nat.div_eq_of_lt (Nat.mod_lt key.thread (by decide : 0 < 16))]
  have colMod : column columns key%16 = key.thread%16 := by simp [column, columnBase, Nat.add_mod]
  rw [rowDiv, colDiv, rowMod, colMod]
  constructor
  · simpa [Nat.mul_comm] using Nat.div_add_mod key.block columns
  · omega

end Linear
end CatenaLean.Models.Qwen3.Proofs
