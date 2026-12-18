import Qwen3.Proofs.ForwardState

namespace CatenaLean.Models.Qwen3.Proofs
namespace Forward
open Stdlib.TiledMatmul
variable {input output : Nat}
set_option maxRecDepth 8192

theorem linear_launch (b : Buffers env rows initial)
    (lengthEq : entry "n" = .u64 (BitVec.ofNat 64 rows))
    (inputBound : input ≤ 3072) (outputPositive : 0 < output) (outputBound : output ≤ vocabularySize)
    (source : Region env initial entry src (rows*input))
    (target : Region env initial entry dst (rows*output))
    (weight : Region env initial entry weights (output*input))
    (names : src.memory ≠ "shared" ∧ dst.memory ≠ "shared" ∧ weights.memory ≠ "shared")
    (separate : source.memory ≠ target.memory ∨ source.base+rows*input ≤ target.base ∨ target.base+rows*output ≤ source.base)
    (weightsSeparate : weight.memory ≠ target.memory) :
    CommandDerives scale Stdlib.functions env none (Ready initial entry (reserve+launchBudget))
      (linear (v "n") input output src dst weights) (Ready initial entry reserve) R := by
  let grid : Grid := ⟨((rows+15)/16)*((output+15)/16), 256⟩
  have rowsBound : rows ≤ 40960 := b.length.2
  have rowsPositive := b.length.1
  have outBound : output ≤ 151936 := outputBound
  have rowTiles : (rows+15)/16 ≤ 2560 := by omega
  have colTiles : (output+15)/16 ≤ 9496 := by omega
  have blocksBound : grid.blockCount ≤ 24309760 := Nat.mul_le_mul rowTiles colTiles
  have gridBound : grid.Bounded := by
    change (((decide (0 < ((rows+15)/16)*((output+15)/16)) && true) &&
      decide (((rows+15)/16)*((output+15)/16)*256 < 2^64)) = true)
    simp only [Bool.and_eq_true, decide_eq_true_eq, and_true]
    exact ⟨Nat.mul_pos (by omega) (by omega), by change grid.blockCount*256 < 2^64; omega⟩
  have tileBound : (input+15)/16 ≤ 192 := by omega
  have costBound : grid.blockCount*grid.threadsPerBlock*(((input+15)/16)*17) ≤ launchBudget := by
    have bound := Nat.mul_le_mul (Nat.mul_le_mul_right 256 blocksBound) (Nat.mul_le_mul_right 17 tileBound)
    change grid.blockCount*256*(((input+15)/16)*17) ≤ 2^64
    omega
  apply launch costBound
  intro caller original keep own enough
  have nEq : caller "n" = .u64 (BitVec.ofNat 64 rows) := (keep "n" (by decide)).trans lengthEq
  have countEval : (AExpr.mul (.div (.add (v "n") (lit 15)) (lit 16)) (lit ((output+15)/16))).eval caller none =
      some (.u64 (BitVec.ofNat 64 grid.blockCount)) := by
    simp [v, lit, AExpr.eval, nEq, Value.localValue, Value.arithmetic, ArithmeticOp.evalUInt,
      ← BitVec.ofNat_add, BitVec.udiv_def, Nat.mod_eq_of_lt (show rows+15 < 2^64 by omega), grid, BitVec.ofNat_mul]
  apply Linear.host gridBound rfl rfl (by change grid.blockCount < 2^32; omega) countEval names
    source.binding target.binding weight.binding inputBound outputPositive outputBound b.length.2
  · intro s kept ctx
    have allKeep : Unchanged Linear.hostLocals entry s :=
      keep.trans kept (by simp [Linear.hostLocals]) (fun _ h => h)
    refine ⟨?_, ?_, ?_, ?_⟩
    · simp [v, AExpr.eval, allKeep "n" (by decide), lengthEq, Value.localValue]
    · exact (source.expression.eval allKeep (by decide) (by decide)).trans source.evaluates
    · exact (target.expression.eval allKeep (by decide) (by decide)).trans target.evaluates
    · exact (weight.expression.eval allKeep (by decide) (by decide)).trans weight.evaluates
  · exact separate
  · exact weightsSeparate
  · exact source.bound
  · exact target.bound
  · exact weight.bound
  · exact own.1
  · exact own.full b.full
  · intro word hw i hi; exact own.present (source.present word hw i hi)
  · intro word hw i hi; exact own.present (weight.present word hw i hi)
  · intro word hw i hi; exact own.present (target.present word hw i hi)
  · exact own.2.1
  · omega

end Forward
end CatenaLean.Models.Qwen3.Proofs
