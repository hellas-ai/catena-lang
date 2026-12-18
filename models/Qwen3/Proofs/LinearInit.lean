import Qwen3.Proofs.LinearCore
import Qwen3.Proofs.TileShared

namespace CatenaLean.Models.Qwen3.Proofs
namespace Linear
open TileCooperative
variable {scratch : MemRef} {protocol : Protocol}
set_option maxRecDepth 4096

def initialization (columns : Nat) (tail : Stmt) : Stmt :=
  .seq (.assign "lane" (.thread .inBlockThreadId)) (
  .seq (.assign "tileRow" (.div (v "lane") (lit 16))) (
  .seq (.assign "tileCol" (.mod (v "lane") (lit 16))) (
  .seq (.assign "row" (.add (.mul (.div (.thread .blockId) (lit columns)) (lit 16)) (v "tileRow"))) (
  .seq (.assign "columnBase" (.mul (.mod (.thread .blockId) (lit columns)) (lit 16))) (
  .seq (.assign "col" (.add (v "columnBase") (v "tileCol"))) (
  .seq (.assign "acc" (fbits 0)) (
  tail)))))))

def initialized (columns : Nat) (ctx : ThreadContext) (entry : State) : State :=
  (((((((entry.update "lane" (.u64 (BitVec.ofNat 64 (ctx.2.inBlockThreadId.val)))).update "tileRow" (.u64 (BitVec.ofNat 64 (ctx.2.inBlockThreadId.val/16)))).update "tileCol" (.u64 (BitVec.ofNat 64 (ctx.2.inBlockThreadId.val%16)))).update "row" (.u64 (BitVec.ofNat 64 ((ctx.2.blockId.val/columns)*16+ctx.2.inBlockThreadId.val/16)))).update "columnBase" (.u64 (BitVec.ofNat 64 ((ctx.2.blockId.val%columns)*16)))).update "col" (.u64 (BitVec.ofNat 64 ((ctx.2.blockId.val%columns)*16+ctx.2.inBlockThreadId.val%16)))).update "acc" (.f32 ⟨0⟩))

theorem initialize_then
    (laneBound : ctx.2.inBlockThreadId.val < 256) (blockBound : ctx.2.blockId.val < 2^64)
    (columnsPositive : 0 < columns) (columnsBound : columns < 2^64)
    (continuation : Derives scale (TileMemory.table scale scratch) key Stdlib.functions env (some ctx)
      (fun s r => s = initialized columns ctx entry ∧ Held scale scratch key label protocol globalShares credits s r)
      tail Q R) :
    Derives scale (TileMemory.table scale scratch) key Stdlib.functions env (some ctx)
      (fun s r => s = entry ∧ Held scale scratch key label protocol globalShares credits s r)
      (initialization columns tail) Q R := by
  have laneSmall : ctx.2.inBlockThreadId.val < 2^64 := by omega
  have nonzero : BitVec.ofNat 64 columns ≠ 0 := by
    intro h
    have eq := congrArg BitVec.toNat h
    simp [Nat.mod_eq_of_lt columnsBound] at eq
    omega
  let s0 := entry.update "lane" (.u64 (BitVec.ofNat 64 (ctx.2.inBlockThreadId.val)))
  let s1 := s0.update "tileRow" (.u64 (BitVec.ofNat 64 (ctx.2.inBlockThreadId.val/16)))
  let s2 := s1.update "tileCol" (.u64 (BitVec.ofNat 64 (ctx.2.inBlockThreadId.val%16)))
  let s3 := s2.update "row" (.u64 (BitVec.ofNat 64 ((ctx.2.blockId.val/columns)*16+ctx.2.inBlockThreadId.val/16)))
  let s4 := s3.update "columnBase" (.u64 (BitVec.ofNat 64 ((ctx.2.blockId.val%columns)*16)))
  let s5 := s4.update "col" (.u64 (BitVec.ofNat 64 ((ctx.2.blockId.val%columns)*16+ctx.2.inBlockThreadId.val%16)))
  let s6 := s5.update "acc" (.f32 ⟨0⟩)
  apply Derives.seq (Q := fun s r => s = s0 ∧ Held scale scratch key label protocol globalShares credits s r)
  · apply Derives.pre Derives.assign
    rintro s r ⟨rfl, own⟩
    refine ⟨.u64 (BitVec.ofNat 64 (ctx.2.inBlockThreadId.val)), ?_, rfl, own.state⟩
    simp [v, lit, fbits, AExpr.eval, Value.localValue, Value.arithmetic, ArithmeticOp.evalUInt, ThreadContext.get,
      BitVec.udiv_def, BitVec.umod_def, Nat.mod_eq_of_lt laneSmall, Nat.mod_eq_of_lt blockBound,
      Nat.mod_eq_of_lt columnsBound, nonzero, BitVec.ofNat_add, BitVec.ofNat_mul]
    <;> split <;> simp_all
  apply Derives.seq (Q := fun s r => s = s1 ∧ Held scale scratch key label protocol globalShares credits s r)
  · apply Derives.pre Derives.assign
    rintro s r ⟨rfl, own⟩
    refine ⟨.u64 (BitVec.ofNat 64 (ctx.2.inBlockThreadId.val/16)), ?_, rfl, own.state⟩
    simp [s0, v, lit, fbits, AExpr.eval, Value.localValue, Value.arithmetic, ArithmeticOp.evalUInt, ThreadContext.get,
      BitVec.udiv_def, BitVec.umod_def, Nat.mod_eq_of_lt laneSmall, Nat.mod_eq_of_lt blockBound,
      Nat.mod_eq_of_lt columnsBound, nonzero, BitVec.ofNat_add, BitVec.ofNat_mul]
    <;> split <;> simp_all
  apply Derives.seq (Q := fun s r => s = s2 ∧ Held scale scratch key label protocol globalShares credits s r)
  · apply Derives.pre Derives.assign
    rintro s r ⟨rfl, own⟩
    refine ⟨.u64 (BitVec.ofNat 64 (ctx.2.inBlockThreadId.val%16)), ?_, rfl, own.state⟩
    simp [s0, s1, v, lit, fbits, AExpr.eval, Value.localValue, Value.arithmetic, ArithmeticOp.evalUInt, ThreadContext.get,
      BitVec.udiv_def, BitVec.umod_def, Nat.mod_eq_of_lt laneSmall, Nat.mod_eq_of_lt blockBound,
      Nat.mod_eq_of_lt columnsBound, nonzero, BitVec.ofNat_add, BitVec.ofNat_mul]
    <;> split <;> simp_all
  apply Derives.seq (Q := fun s r => s = s3 ∧ Held scale scratch key label protocol globalShares credits s r)
  · apply Derives.pre Derives.assign
    rintro s r ⟨rfl, own⟩
    refine ⟨.u64 (BitVec.ofNat 64 ((ctx.2.blockId.val/columns)*16+ctx.2.inBlockThreadId.val/16)), ?_, rfl, own.state⟩
    simp [s0, s1, s2, v, lit, fbits, AExpr.eval, Value.localValue, Value.arithmetic, ArithmeticOp.evalUInt, ThreadContext.get,
      BitVec.udiv_def, BitVec.umod_def, Nat.mod_eq_of_lt laneSmall, Nat.mod_eq_of_lt blockBound,
      Nat.mod_eq_of_lt columnsBound, nonzero, BitVec.ofNat_add, BitVec.ofNat_mul]
    <;> split <;> simp_all
  apply Derives.seq (Q := fun s r => s = s4 ∧ Held scale scratch key label protocol globalShares credits s r)
  · apply Derives.pre Derives.assign
    rintro s r ⟨rfl, own⟩
    refine ⟨.u64 (BitVec.ofNat 64 ((ctx.2.blockId.val%columns)*16)), ?_, rfl, own.state⟩
    simp [s0, s1, s2, s3, v, lit, fbits, AExpr.eval, Value.localValue, Value.arithmetic, ArithmeticOp.evalUInt, ThreadContext.get,
      BitVec.udiv_def, BitVec.umod_def, Nat.mod_eq_of_lt laneSmall, Nat.mod_eq_of_lt blockBound,
      Nat.mod_eq_of_lt columnsBound, nonzero, BitVec.ofNat_add, BitVec.ofNat_mul]
    <;> split <;> simp_all
  apply Derives.seq (Q := fun s r => s = s5 ∧ Held scale scratch key label protocol globalShares credits s r)
  · apply Derives.pre Derives.assign
    rintro s r ⟨rfl, own⟩
    refine ⟨.u64 (BitVec.ofNat 64 ((ctx.2.blockId.val%columns)*16+ctx.2.inBlockThreadId.val%16)), ?_, rfl, own.state⟩
    simp [s0, s1, s2, s3, s4, v, lit, fbits, AExpr.eval, Value.localValue, Value.arithmetic, ArithmeticOp.evalUInt, ThreadContext.get,
      BitVec.udiv_def, BitVec.umod_def, Nat.mod_eq_of_lt laneSmall, Nat.mod_eq_of_lt blockBound,
      Nat.mod_eq_of_lt columnsBound, nonzero, BitVec.ofNat_add, BitVec.ofNat_mul]
    <;> split <;> simp_all
  apply Derives.seq (Q := fun s r => s = s6 ∧ Held scale scratch key label protocol globalShares credits s r)
  · apply Derives.pre Derives.assign
    rintro s r ⟨rfl, own⟩
    refine ⟨.f32 ⟨0⟩, ?_, rfl, own.state⟩
    simp [s0, s1, s2, s3, s4, s5, v, lit, fbits, AExpr.eval, Value.localValue, Value.arithmetic, ArithmeticOp.evalUInt, ThreadContext.get,
      BitVec.udiv_def, BitVec.umod_def, Nat.mod_eq_of_lt laneSmall, Nat.mod_eq_of_lt blockBound,
      Nat.mod_eq_of_lt columnsBound, nonzero, BitVec.ofNat_add, BitVec.ofNat_mul]
    <;> split <;> simp_all
  exact continuation

def body (n : AExpr) (input output : Nat) (src dst weights : Tensor) : Stmt :=
  initialization ((output+15)/16) (core n input output src dst weights)

theorem program_body : linear n input output src dst weights = sequence [
    .call ["g"] "grid.make" [.mul (.div (.add n (lit 15)) (lit 16)) (lit ((output+15)/16)), lit 256],
    .parallelFor "g" (body n input output src dst weights) [⟨"shared", lit 2048⟩]] := rfl

end Linear
end CatenaLean.Models.Qwen3.Proofs
