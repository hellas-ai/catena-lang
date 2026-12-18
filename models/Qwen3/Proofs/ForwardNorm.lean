import Qwen3.Proofs.ForwardState

namespace CatenaLean.Models.Qwen3.Proofs
namespace Forward
open Stdlib.TiledMatmul
set_option maxRecDepth 8192

theorem norm_launch (b : Buffers env rows initial)
    (widthPositive : 0 < width) (widthBound : width ≤ 1024)
    (countPositive : 0 < count) (countBound : count ≤ maxPositions*16)
    (countExpr : ParameterExpr rowExpr)
    (countEval : rowExpr.eval entry none = some (.u64 (BitVec.ofNat 64 count)))
    (source : Region env initial entry src (count*width))
    (target : Region env initial entry dst (count*width))
    (weight : Region env initial entry weights width)
    (names : src.memory ≠ "shared" ∧ dst.memory ≠ "shared" ∧ weights.memory ≠ "shared")
    (separate : (source.memory = target.memory ∧ source.base = target.base) ∨
      source.memory ≠ target.memory ∨ source.base+count*width ≤ target.base ∨ target.base+count*width ≤ source.base)
    (weightsSeparate : weight.memory ≠ target.memory) :
    CommandDerives scale Stdlib.functions env none (Ready initial entry (reserve+launchBudget))
      (rmsNorm rowExpr width src dst weights) (Ready initial entry reserve) R := by
  let grid : Grid := ⟨count, 128⟩
  have gridBound : grid.Bounded := by
    change (((decide (0 < count) && true) && decide (count*128 < 2^64)) = true)
    simp only [Bool.and_eq_true, decide_eq_true_eq, and_true]
    simp only [maxPositions] at countBound
    exact ⟨countPositive, by omega⟩
  have costBound : grid.blockCount*grid.threadsPerBlock*(2*((width+127)/128)) ≤ launchBudget := by
    have chunks : (width+127)/128 ≤ 8 := by omega
    have bound := Nat.mul_le_mul (Nat.mul_le_mul_right 128 countBound) (Nat.mul_le_mul_left 2 chunks)
    change count*128*(2*((width+127)/128)) ≤ 2^64
    simp only [maxPositions] at bound
    omega
  apply launch costBound
  intro caller original keep own enough
  have countEval' := (countExpr.eval keep (by decide) (by decide) (ctx := none)).trans countEval
  apply Norm.host (src := src) (dst := dst) (weights := weights) widthPositive widthBound gridBound rfl countEval' (by simpa using names.1) (by simpa using names.2.1) (by simpa using names.2.2)
    ((source.expression.eval keep (by decide) (by decide)).trans source.evaluates)
    ((target.expression.eval keep (by decide) (by decide)).trans target.evaluates)
    ((weight.expression.eval keep (by decide) (by decide)).trans weight.evaluates)
    source.expression.uniform target.expression.uniform weight.expression.uniform
    (source.reads (by decide) (by decide)) (target.reads (by decide) (by decide)) (weight.reads (by decide) (by decide))
    source.binding target.binding weight.binding source.bound target.bound weightsSeparate separate
    original own.1 (own.full b.full) own.2.1 (by omega)
  · intro row hr col hc i hi; exact own.present (source.present _ (matrix_index_bound hr hc) i hi)
  · intro row hr col hc i hi; exact own.present (target.present _ (matrix_index_bound hr hc) i hi)
  · intro col hc i hi; exact own.present (weight.present col hc i hi)

end Forward
end CatenaLean.Models.Qwen3.Proofs
