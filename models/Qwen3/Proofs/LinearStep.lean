import Qwen3.Proofs.LinearLoad

namespace CatenaLean.Models.Qwen3.Proofs
namespace Linear
open TileCooperative
variable {scratch : MemRef} {protocol : Protocol}
set_option maxRecDepth 4096

def stepLocals : List Var := "inner" :: tileLocals

def tileStep (n : AExpr) (input output : Nat) (src weights : Tensor) : Stmt :=
  .seq (.assign "inner" (.add (.mul (v "kTile") (lit 16)) (v "tileCol")))
  (.seq (.assign "a" (fbits 0)) (.seq (.assign "b" (fbits 0))
  (.seq (.ifThenElse (aGuard n input) (read "a" src (aIndex input)) .skip)
  (.seq (.ifThenElse (bGuard input output) (read "b" weights (bIndex input)) .skip) tileCompute))))

/-- One complete K tile, including guarded loads and both synchronization points. -/
theorem tile_step {source weight : Nat → Address}
    (binding : env "shared" = some (.shared, scratch))
    (laneEq : entry "lane" = .u64 (BitVec.ofNat 64 lane)) (laneBound : lane < 256)
    (rowEq : entry "tileRow" = .u64 (BitVec.ofNat 64 tileRow)) (rowBound : tileRow < 16)
    (colEq : entry "tileCol" = .u64 (BitVec.ofNat 64 tileCol)) (colBound : tileCol < 16)
    (tileEq : entry "kTile" = .u64 (BitVec.ofNat 64 tile))
    (accEq : entry "acc" = .f32 accumulator)
    (checks : ∀ s, Unchanged stepLocals entry s → s "inner" = .u64 (BitVec.ofNat 64 (tile*16+tileCol)) →
      (aGuard n input).eval s (some ctx) = some acceptA ∧ (bGuard input output).eval s (some ctx) = some acceptB)
    (sourceRead : acceptA = true → ∀ i, i < 4 → 0 < globalShares (source i))
    (weightRead : acceptB = true → ∀ i, i < 4 → 0 < globalShares (weight i))
    (sourceLoc : acceptA = true → ∀ s, Unchanged stepLocals entry s →
      s "inner" = .u64 (BitVec.ofNat 64 (tile*16+tileCol)) → ∀ i, i < 4 →
      (address src (aIndex input) i).eval env s (some ctx) = some (source i))
    (weightLoc : acceptB = true → ∀ s, Unchanged stepLocals entry s →
      s "inner" = .u64 (BitVec.ofNat 64 (tile*16+tileCol)) → ∀ i, i < 4 →
      (address weights (bIndex input) i).eval env s (some ctx) = some (weight i)) :
    Derives scale (TileMemory.table scale scratch) ⟨ctx.2.blockId.val, lane⟩ Stdlib.functions env (some ctx)
      (fun s r => s = entry ∧ Held scale scratch ⟨ctx.2.blockId.val, lane⟩ 0 (0::1::protocol) globalShares (16+reserve) s r)
      (tileStep n input output src weights)
      (fun s r => (∃ value, s "acc" = .f32 value) ∧
        Held scale scratch ⟨ctx.2.blockId.val, lane⟩ 0 protocol globalShares reserve s r ∧ Unchanged stepLocals entry s) R := by
  let inner := BitVec.ofNat 64 (tile*16+tileCol)
  let indexed := entry.update "inner" (.u64 inner)
  let first := indexed.update "a" (.f32 ⟨0⟩)
  let ready := first.update "b" (.f32 ⟨0⟩)
  have kept : Unchanged stepLocals entry ready :=
    Unchanged.update (Unchanged.update (Unchanged.update Unchanged.refl (by decide)) (by decide)) (by decide)
  apply Derives.seq (Q := fun s r => s = indexed ∧ Held scale scratch ⟨ctx.2.blockId.val, lane⟩ 0 (0::1::protocol) globalShares (16+reserve) s r)
  · apply Derives.pre Derives.assign
    rintro s r ⟨rfl, own⟩
    refine ⟨.u64 inner, ?_, rfl, own.state⟩
    simp [inner, v, lit, AExpr.eval, tileEq, colEq, Value.localValue, Value.arithmetic,
      ArithmeticOp.evalUInt, BitVec.ofNat_add, BitVec.ofNat_mul]
  · apply Derives.seq (Q := fun s r => s = first ∧ Held scale scratch ⟨ctx.2.blockId.val, lane⟩ 0 (0::1::protocol) globalShares (16+reserve) s r)
    · apply Derives.pre Derives.assign
      rintro s r ⟨rfl, own⟩; exact ⟨.f32 ⟨0⟩, rfl, rfl, own.state⟩
    · apply Derives.seq (Q := fun s r => s = ready ∧ Held scale scratch ⟨ctx.2.blockId.val, lane⟩ 0 (0::1::protocol) globalShares (16+reserve) s r)
      · apply Derives.pre Derives.assign
        rintro s r ⟨rfl, own⟩; exact ⟨.f32 ⟨0⟩, rfl, rfl, own.state⟩
      · apply load_tiles_then (aTyped := ⟨⟨0⟩, by simp [ready, first]⟩) (bTyped := ⟨⟨0⟩, by simp [ready]⟩)
          (checks ready kept (by simp [ready, first, indexed, inner])).1
          (fun s keep => (checks s (kept.trans keep (fun _ h => h) (by decide))
            (by simpa [ready, first, indexed, inner] using keep "inner" (by decide))).2)
          sourceRead weightRead
          (fun accepted s keep => sourceLoc accepted s (kept.trans keep (fun _ h => h) (by decide))
            (by simpa [ready, first, indexed, inner] using keep "inner" (by decide)))
          (fun accepted s keep => weightLoc accepted s (kept.trans keep (fun _ h => h) (by decide))
            (by simpa [ready, first, indexed, inner] using keep "inner" (by decide)))
        apply Derives.pointwise
        rintro s r ⟨⟨a, aEq⟩, ⟨b, bEq⟩, own, keep⟩
        have allKeep : Unchanged stepLocals entry s := kept.trans keep (fun _ h => h) (by decide)
        have accEq' : s "acc" = .f32 accumulator := by
          simpa [ready, first, indexed, accEq] using keep "acc" (by decide)
        have checked := tile_compute (scale := scale) (ctx := ctx) (globalShares := globalShares)
          (protocol := protocol) (reserve := reserve) (R := R) binding
          ((allKeep "lane" (by decide)).trans laneEq) laneBound
          ((allKeep "tileRow" (by decide)).trans rowEq) rowBound
          ((allKeep "tileCol" (by decide)).trans colEq) colBound aEq bEq accEq'
        refine Derives.consequence ?_ checked ?_ (fun _ _ h => h)
        · rintro s' r' ⟨rfl, rfl⟩; exact ⟨rfl, own⟩
        · rintro s' r' ⟨typed, own', keep'⟩
          exact ⟨typed, own', allKeep.trans keep' (fun _ h => h) (by simp [stepLocals])⟩

end Linear
end CatenaLean.Models.Qwen3.Proofs
