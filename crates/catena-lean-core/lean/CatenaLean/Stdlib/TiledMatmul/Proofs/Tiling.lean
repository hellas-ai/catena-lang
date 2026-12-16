import CatenaLean.Stdlib.TiledMatmul.Config

namespace CatenaLean.Stdlib.TiledMatmul

theorem tileCount_covers (positive : 0 < tile) : size ≤ paddedSize size tile := by
  have split := Nat.mod_add_div (size + (tile - 1)) tile
  have remainder := Nat.mod_lt (size + (tile - 1)) positive
  unfold paddedSize tileCount
  rw [Nat.mul_comm] at split
  omega

theorem tileCount_positive (sizePositive : 0 < size) (tilePositive : 0 < tile) :
    0 < tileCount size tile := by
  have covers := tileCount_covers (size := size) tilePositive
  unfold paddedSize at covers
  by_cases zero : tileCount size tile = 0
  · simp [zero] at covers; omega
  · omega

theorem tileCount_perfect (positive : 0 < tile) (perfect : size % tile = 0) :
    tileCount size tile = size / tile := by
  unfold tileCount
  rw [Nat.add_div]
  simp [perfect, Nat.div_eq_of_lt (show tile - 1 < tile by omega),
    Nat.mod_eq_of_lt (show tile - 1 < tile by omega)] <;> omega
  all_goals omega

theorem threadCount_eq : threadCount m n tile =
    (tileCount m tile * tileCount n tile) * (tile * tile) := by
  simp only [threadCount, paddedSize, Nat.mul_assoc, Nat.mul_left_comm, Nat.mul_comm]

end CatenaLean.Stdlib.TiledMatmul
