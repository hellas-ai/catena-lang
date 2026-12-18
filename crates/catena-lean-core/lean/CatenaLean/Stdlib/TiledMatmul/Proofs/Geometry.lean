import CatenaLean.Stdlib.TiledMatmul.Proofs.Syntax
import CatenaLean.Stdlib.TiledMatmul.Proofs.Tiling

namespace CatenaLean.Stdlib.TiledMatmul

def launchGrid (m n tile : Nat) : Grid := ⟨(tileCount m tile) * (tileCount n tile), tile * tile⟩

def outputRow (n tile block thread : Nat) : Nat :=
  (block / (tileCount n tile)) * tile + thread / tile

def outputCol (n tile block thread : Nat) : Nat :=
  (block % (tileCount n tile)) * tile + thread % tile

theorem launchGrid_size (_dimensions : ValidDimensions m n k tile) :
    (launchGrid m n tile).blockCount * (launchGrid m n tile).threadsPerBlock = threadCount m n tile :=
  threadCount_eq.symm

theorem launchGrid_bounded (dimensions : ValidDimensions m n k tile) :
    (launchGrid m n tile).Bounded := by
  have blocks := Nat.mul_pos (tileCount_positive dimensions.rowsPositive dimensions.tilePositive)
    (tileCount_positive dimensions.colsPositive dimensions.tilePositive)
  have threads := Nat.mul_pos dimensions.tilePositive dimensions.tilePositive
  simp only [Grid.Bounded, Grid.valid, Bool.and_eq_true, decide_eq_true_eq]
  exact ⟨⟨blocks, threads⟩, by rw [launchGrid_size dimensions]; exact dimensions.gridBound⟩

theorem flatten_bound {row rows col cols : Nat} (rowBound : row < rows) (colBound : col < cols) :
    row * cols + col < rows * cols := by
  have h := Nat.mul_le_mul_right cols (Nat.succ_le_of_lt rowBound)
  rw [Nat.succ_mul] at h
  omega

theorem output_bounds (dimensions : ValidDimensions m n k tile)
    (block : Fin (launchGrid m n tile).blockCount)
    (thread : Fin (launchGrid m n tile).threadsPerBlock) :
    outputRow n tile block.val thread.val < paddedSize m tile ∧ outputCol n tile block.val thread.val < paddedSize n tile := by
  have ht := dimensions.tilePositive
  have columns := tileCount_positive dimensions.colsPositive ht
  have br : block.val / (tileCount n tile) < tileCount m tile :=
    (Nat.div_lt_iff_lt_mul columns).mpr block.isLt
  have bc := Nat.mod_lt block.val columns
  have tr : thread.val / tile < tile := (Nat.div_lt_iff_lt_mul ht).mpr thread.isLt
  have tc := Nat.mod_lt thread.val ht
  have row := flatten_bound br tr
  have col := flatten_bound bc tc
  exact ⟨row, col⟩

private theorem flatten_injective {row row' col col' width : Nat} (c : col < width) (c' : col' < width)
    (equal : row * width + col = row' * width + col') : row = row' ∧ col = col' := by
  have hd := congrArg (fun x => x / width) equal
  have hm := congrArg (fun x => x % width) equal
  have positive : 0 < width := by omega
  have division (r c : Nat) (bound : c < width) : (r * width + c) / width = r := by
    rw [Nat.add_comm, Nat.add_mul_div_right _ _ positive, Nat.div_eq_of_lt bound, Nat.zero_add]
  rw [division _ _ c, division _ _ c'] at hd
  simp [Nat.add_mod, Nat.mod_eq_of_lt c, Nat.mod_eq_of_lt c'] at hm
  exact ⟨hd, hm⟩

/-- Distinct threads own distinct output cells, including across blocks. -/
theorem output_injective (dimensions : ValidDimensions m n k tile)
    (b b' : Fin (launchGrid m n tile).blockCount)
    (t t' : Fin (launchGrid m n tile).threadsPerBlock)
    (col : outputCol n tile b.val t.val < n) (col' : outputCol n tile b'.val t'.val < n)
    (equal : outputRow n tile b.val t.val * n + outputCol n tile b.val t.val =
      outputRow n tile b'.val t'.val * n + outputCol n tile b'.val t'.val) :
    b = b' ∧ t = t' := by
  have coordinates := flatten_injective col col' equal
  have ht := dimensions.tilePositive
  have tr : t.val / tile < tile := (Nat.div_lt_iff_lt_mul ht).mpr t.isLt
  have tr' : t'.val / tile < tile := (Nat.div_lt_iff_lt_mul ht).mpr t'.isLt
  have rows := flatten_injective tr tr' coordinates.1
  have cols := flatten_injective (Nat.mod_lt t.val ht) (Nat.mod_lt t'.val ht) coordinates.2
  constructor
  · apply Fin.ext
    have h := Nat.mod_add_div b.val (tileCount n tile)
    have h' := Nat.mod_add_div b'.val (tileCount n tile)
    rw [rows.1, cols.1] at h
    omega
  · apply Fin.ext
    have h := Nat.mod_add_div t.val tile
    have h' := Nat.mod_add_div t'.val tile
    rw [rows.2, cols.2] at h
    omega

theorem shared_access_bounds (tilePositive : 0 < tile) (thread : Fin (tile * tile))
    (i : Nat) (iteration : i < tile) :
    thread.val < 2 * tile * tile ∧ tile * tile + thread.val < 2 * tile * tile ∧
    (thread.val / tile) * tile + i < tile * tile ∧
    tile * tile + (i * tile + thread.val % tile) < 2 * tile * tile := by
  have row : thread.val / tile < tile := (Nat.div_lt_iff_lt_mul tilePositive).mpr thread.isLt
  have col := Nat.mod_lt thread.val tilePositive
  have left := flatten_bound row iteration
  have right := flatten_bound iteration col
  have bound := thread.isLt
  rw [Nat.mul_assoc]
  omega

theorem ValidDimensions.rowsPaddedBound (d : ValidDimensions m n k tile) : paddedSize m tile < 2^64 := by
  have positive := Nat.lt_of_lt_of_le d.colsPositive (tileCount_covers d.tilePositive)
  exact Nat.lt_of_le_of_lt (by simpa [threadCount] using Nat.mul_le_mul_left (paddedSize m tile) positive) d.gridBound

theorem ValidDimensions.colsPaddedBound (d : ValidDimensions m n k tile) : paddedSize n tile < 2^64 := by
  have positive := Nat.lt_of_lt_of_le d.rowsPositive (tileCount_covers d.tilePositive)
  exact Nat.lt_of_le_of_lt (by simpa [threadCount] using Nat.mul_le_mul_right (paddedSize n tile) positive) d.gridBound

theorem output_offset_bound
    (row : outputRow n tile block tid < m) (col : outputCol n tile block tid < n) :
    outputRow n tile block tid * n + outputCol n tile block tid < m * n :=
  flatten_bound row col

/-- Every output cell has a thread, not just at most one thread. -/
theorem output_surjective (dimensions : ValidDimensions m n k tile)
    (index : Nat) (inside : index < m * n) :
    ∃ (block : Fin (launchGrid m n tile).blockCount) (tid : Fin (tile * tile)),
      outputRow n tile block.val tid.val < m ∧ outputCol n tile block.val tid.val < n ∧
      outputRow n tile block.val tid.val * n + outputCol n tile block.val tid.val = index := by
  have ht := dimensions.tilePositive
  have hn := dimensions.colsPositive
  have columns := tileCount_positive hn ht
  let row := index / n
  let col := index % n
  have rowBound : row < m := (Nat.div_lt_iff_lt_mul hn).mpr inside
  have colBound : col < n := Nat.mod_lt _ hn
  have tileRow : row / tile < tileCount m tile := by
    apply (Nat.div_lt_iff_lt_mul ht).mpr
    exact Nat.lt_of_lt_of_le rowBound (tileCount_covers ht)
  have tileCol : col / tile < tileCount n tile := by
    apply (Nat.div_lt_iff_lt_mul ht).mpr
    exact Nat.lt_of_lt_of_le colBound (tileCount_covers ht)
  let block : Fin (launchGrid m n tile).blockCount :=
    ⟨row / tile * (tileCount n tile) + col / tile, flatten_bound tileRow tileCol⟩
  let tid : Fin (tile * tile) :=
    ⟨row % tile * tile + col % tile, flatten_bound (Nat.mod_lt _ ht) (Nat.mod_lt _ ht)⟩
  have blockDiv : block.val / (tileCount n tile) = row / tile := by
    dsimp [block]
    rw [Nat.add_comm, Nat.add_mul_div_right _ _ columns, Nat.div_eq_of_lt tileCol, Nat.zero_add]
  have blockMod : block.val % (tileCount n tile) = col / tile := by
    simp [block, Nat.add_mod, Nat.mod_eq_of_lt tileCol]
  have tidDiv : tid.val / tile = row % tile := by
    dsimp [tid]
    rw [Nat.add_comm, Nat.add_mul_div_right _ _ ht, Nat.div_eq_of_lt (Nat.mod_lt _ ht), Nat.zero_add]
  have tidMod : tid.val % tile = col % tile := by simp [tid, Nat.add_mod]
  refine ⟨block, tid, ?_⟩
  simp only [outputRow, outputCol, blockDiv, blockMod, tidDiv, tidMod]
  have rowParts := Nat.mod_add_div row tile
  have colParts := Nat.mod_add_div col tile
  have indexParts := Nat.mod_add_div index n
  rw [Nat.add_comm, Nat.mul_comm tile] at rowParts colParts
  rw [rowParts, colParts]
  refine ⟨rowBound, colBound, ?_⟩
  dsimp [row, col]
  simpa [Nat.mul_comm, Nat.add_comm] using indexParts

end CatenaLean.Stdlib.TiledMatmul
