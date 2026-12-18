import Qwen3.Proofs.ForwardState

namespace CatenaLean.Models.Qwen3.Proofs
namespace Forward
open Stdlib.TiledMatmul
set_option maxRecDepth 8192

theorem attention_launch (b : Buffers env rows initial)
    (lengthEq : entry "n" = .u64 (BitVec.ofNat 64 rows)) :
    CommandDerives scale Stdlib.functions env none (Ready initial entry (reserve+launchBudget))
      (attention (v "n") (runtimeLayout (v "n"))) (Ready initial entry reserve) R := by
  let grid : Grid := ⟨rows*16, 128⟩
  have rowsBound : rows ≤ 40960 := b.length.2
  have rowsPositive := b.length.1
  have gridBound : grid.Bounded := by
    change (((decide (0 < rows*16) && true) && decide (rows*16*128 < 2^64)) = true)
    simp only [Bool.and_eq_true, decide_eq_true_eq, and_true]
    constructor <;> omega
  have costBound : grid.blockCount*grid.threadsPerBlock*rows ≤ launchBudget := by
    have bound := Nat.mul_le_mul (Nat.mul_le_mul_right (16*128) rowsBound) rowsBound
    change rows*16*128*rows ≤ 2^64
    rw [← Nat.mul_assoc] at bound
    omega
  apply launch costBound
  intro caller original keep own enough
  have nEq := (keep "n" (by decide)).trans lengthEq
  apply Attention.host (rows := rows) (words := (layout rows).words)
    (queryBase := (layout rows).query) (keyBase := (layout rows).key)
    (valueBase := (layout rows).value) (targetBase := (layout rows).attended)
    gridBound rfl rfl
    (by simp [v, lit, AExpr.eval, nEq, Value.localValue, Value.arithmetic, ArithmeticOp.evalUInt, BitVec.ofNat_mul, grid, queryHeads])
    b.workspaceBinding
  · intro s kept ctx
    have nEq' := (kept "n" (by decide)).trans nEq
    simp [runtimeLayout, layout, v, lit, AExpr.eval, nEq', Value.localValue,
      Value.arithmetic, ArithmeticOp.evalUInt, BitVec.ofNat_add, BitVec.ofNat_mul]
  · simp [layout, hiddenSize, querySize, queryHeads, headDim, kvSize, kvHeads, intermediateSize]
    omega
  · have bound := (sizes_bounded b.length).2.2.1
    simpa [workspaceBytes, Nat.mul_comm] using bound
  · exact own.1
  · exact own.full b.full
  · intro word hw i hi; exact own.present (b.workspacePresent word hw i hi)
  · exact own.2.1
  · omega

end Forward
end CatenaLean.Models.Qwen3.Proofs
