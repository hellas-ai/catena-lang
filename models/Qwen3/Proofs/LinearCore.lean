import Qwen3.Proofs.LinearLoop

namespace CatenaLean.Models.Qwen3.Proofs
namespace Linear
open TileCooperative
variable {scratch : MemRef}
set_option maxRecDepth 4096

def outputGuard (n : AExpr) (output : Nat) : BExpr :=
  .and (lt (v "row") n) (lt (v "col") (lit output))

def core (n : AExpr) (input output : Nat) (src dst weights : Tensor) : Stmt := sequence [
  forLoop "kTile" (lit ((input+15)/16)) (tileStep n input output src weights),
  .ifThenElse (outputGuard n output)
    (write dst (matrixIndex (v "row") output (v "col")) (v "acc")) .skip]

theorem core_derivation {source weight : Nat → Nat → Address} {target : Nat → Address}
    (binding : env "shared" = some (.shared, scratch))
    (laneEq : entry "lane" = .u64 (BitVec.ofNat 64 lane)) (laneBound : lane < 256)
    (rowEq : entry "tileRow" = .u64 (BitVec.ofNat 64 tileRow)) (rowBound : tileRow < 16)
    (colEq : entry "tileCol" = .u64 (BitVec.ofNat 64 tileCol)) (colBound : tileCol < 16)
    (countBound : (input+15)/16 < 2^64) (accEq : entry "acc" = .f32 accumulator)
    (acceptA acceptB : Nat → Bool)
    (checks : ∀ k, k < (input+15)/16 → ∀ s, Unchanged loopLocals entry s →
      s "inner" = .u64 (BitVec.ofNat 64 (k*16+tileCol)) →
      (aGuard n input).eval s (some ctx) = some (acceptA k) ∧
      (bGuard input output).eval s (some ctx) = some (acceptB k))
    (sourceRead : ∀ k, k < (input+15)/16 → acceptA k = true → ∀ i, i < 4 → 0 < globalShares (source k i))
    (weightRead : ∀ k, k < (input+15)/16 → acceptB k = true → ∀ i, i < 4 → 0 < globalShares (weight k i))
    (sourceLoc : ∀ k, k < (input+15)/16 → acceptA k = true → ∀ s, Unchanged loopLocals entry s →
      s "inner" = .u64 (BitVec.ofNat 64 (k*16+tileCol)) → ∀ i, i < 4 →
      (address src (aIndex input) i).eval env s (some ctx) = some (source k i))
    (weightLoc : ∀ k, k < (input+15)/16 → acceptB k = true → ∀ s, Unchanged loopLocals entry s →
      s "inner" = .u64 (BitVec.ofNat 64 (k*16+tileCol)) → ∀ i, i < 4 →
      (address weights (bIndex input) i).eval env s (some ctx) = some (weight k i))
    (outputEval : ∀ s, Unchanged loopLocals entry s → (outputGuard n output).eval s (some ctx) = some accepted)
    (targetWrite : accepted = true → ∀ i, i < 4 → globalShares (target i) = scale.denominator)
    (targetLoc : accepted = true → ∀ s, Unchanged loopLocals entry s → ∀ i, i < 4 →
      (address dst (matrixIndex (v "row") output (v "col")) i).eval env s (some ctx) = some (target i)) :
    Derives scale (TileMemory.table scale scratch) ⟨ctx.2.blockId.val, lane⟩ Stdlib.functions env (some ctx)
      (fun s r => s = entry ∧ Held scale scratch ⟨ctx.2.blockId.val, lane⟩ 0 (cycles ((input+15)/16)) globalShares (((input+15)/16)*17+reserve) s r)
      (core n input output src dst weights)
      (fun s r => Held scale scratch ⟨ctx.2.blockId.val, lane⟩ 0 [] globalShares reserve s r ∧ Unchanged loopLocals entry s) R := by
  apply Derives.seq (tile_loop binding laneEq laneBound rowEq rowBound colEq colBound countBound accEq
    acceptA acceptB checks sourceRead weightRead sourceLoc weightLoc)
  apply Derives.seq (Q := fun s r => Held scale scratch ⟨ctx.2.blockId.val, lane⟩ 0 [] globalShares reserve s r ∧ Unchanged loopLocals entry s)
  · apply Derives.branch
    · rintro s r ⟨_, _, keep⟩; exact ⟨accepted, outputEval s keep⟩
    · apply Derives.pointwise
      rintro s r ⟨⟨⟨acc, typed⟩, own, keep⟩, active⟩
      change (outputGuard n output).eval s (some ctx) = some true at active
      have yes : accepted = true := Option.some.inj ((outputEval s keep).symm.trans active)
      have checked := write_global (scale := scale) (scratch := scratch) (key := ⟨ctx.2.blockId.val, lane⟩)
        (label := 0) (protocol := []) (globalShares := globalShares) (credits := reserve) (R := R)
        (expression := v "acc") (value := acc)
        (by simp [v, AExpr.eval, typed, Value.localValue]) (targetWrite yes)
        (fun s' kept => targetLoc yes s' (keep.trans kept (fun _ h => h) (by decide)))
      refine Derives.consequence ?_ checked ?_ (fun _ _ h => h)
      · rintro s' r' ⟨rfl, rfl⟩; exact ⟨rfl, own⟩
      · rintro s' r' ⟨kept, own'⟩
        exact ⟨own', keep.trans kept (fun _ h => h) (by decide)⟩
    · apply Derives.pre Derives.skip
      rintro s r ⟨⟨_, own, keep⟩, _⟩; exact ⟨own, keep⟩
  · exact .skip

end Linear
end CatenaLean.Models.Qwen3.Proofs
