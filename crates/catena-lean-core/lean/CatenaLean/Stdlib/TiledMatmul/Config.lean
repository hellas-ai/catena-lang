import CatenaLean.Certification
import CatenaLean.Logic.Access
import CatenaLean.Validation

namespace CatenaLean.Stdlib.TiledMatmul

/-- Number of tiles needed to cover a dimension, including a partial final tile. -/
def tileCount (size tile : Nat) : Nat := (size + (tile - 1)) / tile

def paddedSize (size tile : Nat) : Nat := tileCount size tile * tile

def threadCount (m n tile : Nat) : Nat := paddedSize m tile * paddedSize n tile

/-- Positive dimensions and bounds for rounded-up machine arithmetic. -/
structure ValidDimensions (m n k tile : Nat) : Prop where
  rowsPositive : 0 < m
  colsPositive : 0 < n
  reductionPositive : 0 < k
  tilePositive : 0 < tile
  rowsRoundBound : m + (tile - 1) < 2^64
  colsRoundBound : n + (tile - 1) < 2^64
  reductionRoundBound : k + (tile - 1) < 2^64
  gridBound : threadCount m n tile < 2^64
  reductionPaddedBound : paddedSize k tile < 2^64
  inputABound : m * k < 2^64
  inputBBound : k * n < 2^64
  outputBound : m * n < 2^64
  sharedBound : 2 * tile * tile < 2^64

end CatenaLean.Stdlib.TiledMatmul
