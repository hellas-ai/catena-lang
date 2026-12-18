import Qwen3.Proofs.LinearInner

namespace CatenaLean.Models.Qwen3.Proofs
namespace Linear
open TileCooperative
variable {scratch : MemRef} {protocol : Protocol}
set_option maxRecDepth 4096

def tileLocals : List Var := innerLoopLocals

def tileCompute : Stmt := sequence [
  write (tensor "shared") (v "lane") (v "a"),
  write (tensor "shared" (lit 256)) (v "lane") (v "b"),
  .barrier 0,
  forLoop "k" (lit 16) innerStep,
  .barrier 1]

/-- Both tiles are filled before readers are released; their next writers wait
until every lane has completed all sixteen products. -/
theorem tile_compute
    (binding : env "shared" = some (.shared, scratch))
    (laneEq : entry "lane" = .u64 (BitVec.ofNat 64 lane)) (laneBound : lane < 256)
    (rowEq : entry "tileRow" = .u64 (BitVec.ofNat 64 tileRow)) (rowBound : tileRow < 16)
    (colEq : entry "tileCol" = .u64 (BitVec.ofNat 64 tileCol)) (colBound : tileCol < 16)
    (aEq : entry "a" = .f32 a) (bEq : entry "b" = .f32 b)
    (accEq : entry "acc" = .f32 accumulator) :
    Derives scale (TileMemory.table scale scratch) ⟨ctx.2.blockId.val, lane⟩ Stdlib.functions env (some ctx)
      (fun s r => s = entry ∧ Held scale scratch ⟨ctx.2.blockId.val, lane⟩ 0 (0::1::protocol) globalShares (16+reserve) s r)
      tileCompute
      (fun s r => (∃ value, s "acc" = .f32 value) ∧
        Held scale scratch ⟨ctx.2.blockId.val, lane⟩ 0 protocol globalShares reserve s r ∧ Unchanged tileLocals entry s) R := by
  have addrA (s : State) (keep : Unchanged tileLocals entry s) (i : Nat) :
      (address (tensor "shared") (v "lane") i).eval env s (some ctx) =
        some (TileMemory.addressAt scratch ctx.2.blockId.val lane i) := by
    apply TileMemory.shared_address binding
    simp [v, AExpr.eval, keep "lane" (by decide), laneEq, Value.localValue]
  have addrB (s : State) (keep : Unchanged tileLocals entry s) (i : Nat) :
      (address (tensor "shared" (lit 256)) (v "lane") i).eval env s (some ctx) =
        some (TileMemory.addressAt scratch ctx.2.blockId.val (256+lane) i) := by
    simp [address, tensor, v, lit, Location.eval, AExpr.eval, binding,
      keep "lane" (by decide), laneEq, Value.localValue, Value.arithmetic, ArithmeticOp.evalUInt,
      TileMemory.addressAt, BitVec.ofNat_add, BitVec.ofNat_mul]
  have fullA (i : Nat) (hi : i < 4) := TileMemory.lane_writable (scale := scale)
    (scratch := scratch) (block := ctx.2.blockId.val) laneBound (by decide : 0 < 2) hi
  have fullB (i : Nat) (hi : i < 4) := TileMemory.lane_writable (scale := scale)
    (scratch := scratch) (block := ctx.2.blockId.val) laneBound (by decide : 1 < 2) hi
  apply Derives.seq (write_shared (expression := v "a") (value := a)
    (by simp [v, AExpr.eval, aEq, Value.localValue]) fullA
    (fun s keep i _ => by simpa using addrA s (keep.weaken (by decide)) i))
  apply Derives.pointwise
  rintro s r ⟨keepA, held⟩
  have keptA : Unchanged tileLocals entry s := keepA.weaken (by decide)
  have bEq' := (keepA "b" (by decide)).trans bEq
  apply Derives.seq (Q := fun s' r' => Unchanged ["bits", "byte"] s s' ∧
    Held scale scratch ⟨ctx.2.blockId.val, lane⟩ 0 (0::1::protocol) globalShares (16+reserve) s' r')
  · apply (write_shared (expression := v "b") (value := b)
      (by simp [v, AExpr.eval, bEq', Value.localValue]) fullB
      (fun s' keep i _ => addrB s' (keptA.trans keep (fun _ h => h) (by decide)) i)).pre
    rintro s' r' ⟨rfl, rfl⟩; exact ⟨rfl, held⟩
  · apply Derives.pointwise
    rintro s' r' ⟨keepB, heldB⟩
    have keptB : Unchanged tileLocals entry s' := keptA.trans keepB (fun _ h => h) (by decide)
    have accEq' := ((keepB "acc" (by decide)).trans (keepA "acc" (by decide))).trans accEq
    apply Derives.seq (Q := fun s r => Held scale scratch ⟨ctx.2.blockId.val, lane⟩ 1 (1::protocol) globalShares (16+reserve) s r ∧ s = s')
    · apply (barrier (label := 0) (B := fun s => s = s')).pre
      rintro s'' r'' ⟨rfl, rfl⟩; exact ⟨heldB, rfl⟩
    · apply Derives.seq (Q := fun s r => (∃ value, s "acc" = .f32 value) ∧
        Held scale scratch ⟨ctx.2.blockId.val, lane⟩ 1 (1::protocol) globalShares reserve s r ∧
        Unchanged tileLocals entry s)
      · refine Derives.consequence ?_ (inner_loop (globalShares := globalShares) (protocol := 1::protocol) (reserve := reserve)
          binding ((keptB "tileRow" (by decide)).trans rowEq) rowBound
          ((keptB "tileCol" (by decide)).trans colEq) colBound accEq') ?_ (fun _ _ h => h)
        · rintro s'' r'' ⟨own, rfl⟩; exact ⟨rfl, own⟩
        · rintro s'' r'' ⟨typed, own, keep⟩
          exact ⟨typed, own, keptB.trans keep (fun _ h => h) (fun _ h => h)⟩
      · apply Derives.seq (Q := fun s r => (∃ value, s "acc" = .f32 value) ∧
          Held scale scratch ⟨ctx.2.blockId.val, lane⟩ 0 protocol globalShares reserve s r ∧ Unchanged tileLocals entry s)
        · refine Derives.consequence ?_ (barrier (label := 1) (rest := protocol) (globalShares := globalShares) (credits := reserve)
            (B := fun s => (∃ value, s "acc" = .f32 value) ∧ Unchanged tileLocals entry s)) ?_ (fun _ _ h => h)
          · rintro s r ⟨typed, own, keep⟩; exact ⟨own, typed, keep⟩
          · rintro s r ⟨own, typed, keep⟩; exact ⟨typed, own, keep⟩
        · exact .skip

end Linear
end CatenaLean.Models.Qwen3.Proofs
