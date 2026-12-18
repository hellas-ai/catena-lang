import Qwen3.Proofs.ForwardState

namespace CatenaLean.Models.Qwen3.Proofs
namespace Forward
open Stdlib.TiledMatmul
set_option maxRecDepth 8192

theorem residual_launch (b : Buffers env rows initial)
    (lengthEq : entry "n" = .u64 (BitVec.ofNat 64 rows))
    (source : Region env initial entry src (rows*hiddenSize))
    (target : Region env initial entry dst (rows*hiddenSize))
    (separate : source.memory ≠ target.memory ∨ source.base+rows*hiddenSize ≤ target.base ∨ target.base+rows*hiddenSize ≤ source.base) :
    CommandDerives scale Stdlib.functions env none (Ready initial entry (reserve+launchBudget))
      (residual (v "n") src dst) (Ready initial entry reserve) R := by
  have positive := b.length.1
  have bounded := b.length.2
  simp only [maxPositions] at bounded
  apply launch (cost := 0) (by simp [launchBudget])
  intro caller original keep own _
  have nEq := (keep "n" (by decide)).trans lengthEq
  apply Residual.host (count := rows*hiddenSize) (by simp [hiddenSize]; omega) (by simp [hiddenSize]; omega)
    (by simp [v, lit, AExpr.eval, nEq, Value.localValue, Value.arithmetic, ArithmeticOp.evalUInt, BitVec.ofNat_mul])
    (fun _ _ => rfl) (by intro x hx; simp [v, AExpr.reads] at hx; subst x; decide)
    ((source.expression.eval keep (by decide) (by decide)).trans source.evaluates)
    ((target.expression.eval keep (by decide) (by decide)).trans target.evaluates)
    source.expression.uniform target.expression.uniform
    (source.reads (by decide) (by decide)) (target.reads (by decide) (by decide))
    source.binding target.binding source.bound target.bound separate original own.1 own.2.1 (own.full b.full)
  · intro word hw i hi; exact own.present (source.present word hw i hi)
  · intro word hw i hi; exact own.present (target.present word hw i hi)

theorem gate_launch (b : Buffers env rows initial)
    (lengthEq : entry "n" = .u64 (BitVec.ofNat 64 rows))
    (source : Region env initial entry (scratch l.up) (rows*intermediateSize))
    (target : Region env initial entry (scratch l.gate) (rows*intermediateSize))
    (separate : source.memory ≠ target.memory ∨ source.base+rows*intermediateSize ≤ target.base ∨ target.base+rows*intermediateSize ≤ source.base) :
    CommandDerives scale Stdlib.functions env none (Ready initial entry (reserve+launchBudget))
      (feedForwardGate (v "n") l) (Ready initial entry reserve) R := by
  have positive := b.length.1
  have bounded := b.length.2
  simp only [maxPositions] at bounded
  apply launch (cost := 0) (by simp [launchBudget])
  intro caller original keep own _
  have nEq := (keep "n" (by decide)).trans lengthEq
  apply Gate.host (count := rows*intermediateSize) (by simp [intermediateSize]; omega) (by simp [intermediateSize]; omega)
    (by simp [v, lit, AExpr.eval, nEq, Value.localValue, Value.arithmetic, ArithmeticOp.evalUInt, BitVec.ofNat_mul])
    (fun _ _ => rfl) (by intro x hx; simp [v, AExpr.reads] at hx; subst x; decide)
    ((source.expression.eval keep (by decide) (by decide)).trans source.evaluates)
    ((target.expression.eval keep (by decide) (by decide)).trans target.evaluates)
    source.expression.uniform target.expression.uniform
    (source.reads (by decide) (by decide)) (target.reads (by decide) (by decide))
    source.binding target.binding source.bound target.bound separate original own.1 own.2.1 (own.full b.full)
  · intro word hw i hi; exact own.present (source.present word hw i hi)
  · intro word hw i hi; exact own.present (target.present word hw i hi)

theorem rope_launch (b : Buffers env rows initial)
    (lengthEq : entry "n" = .u64 (BitVec.ofNat 64 rows))
    (headsPositive : 0 < heads) (headsBound : heads ≤ 16)
    (target : Region env initial entry dst (rows*(heads*64)*2)) :
    CommandDerives scale Stdlib.functions env none (Ready initial entry (reserve+launchBudget))
      (rope (v "n") heads dst) (Ready initial entry reserve) R := by
  have positive := b.length.1
  have bounded := b.length.2
  simp only [maxPositions] at bounded
  have countPositive : 0 < rows*(heads*64) := Nat.mul_pos positive (Nat.mul_pos headsPositive (by decide))
  have countBound : rows*(heads*64)+127 < 2^64 := by
    have bound := Nat.mul_le_mul bounded (Nat.mul_le_mul_right 64 headsBound)
    omega
  apply launch (cost := 0) (by simp [launchBudget])
  intro caller original keep own _
  have nEq := (keep "n" (by decide)).trans lengthEq
  apply Rope.host (count := rows*(heads*64)) countPositive countBound headsPositive headsBound
    (by simp [Nat.mul_mod])
    (by simp [v, lit, AExpr.eval, nEq, Value.localValue, Value.arithmetic, ArithmeticOp.evalUInt, BitVec.ofNat_mul])
    (fun _ _ => rfl) (by intro x hx; simp [v, AExpr.reads] at hx; subst x; decide)
    ((target.expression.eval keep (by decide) (by decide)).trans target.evaluates)
    target.expression.uniform (target.reads (by decide) (by decide)) target.binding target.bound
    original own.1 own.2.1 (own.full b.full)
  intro word hw i hi; exact own.present (target.present word hw i hi)

end Forward
end CatenaLean.Models.Qwen3.Proofs
