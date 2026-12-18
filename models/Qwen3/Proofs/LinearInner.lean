import Qwen3.Proofs.TileCooperative

namespace CatenaLean.Models.Qwen3.Proofs
namespace Linear
open TileCooperative
variable {scratch : MemRef} {protocol : Protocol}
set_option maxRecDepth 4096

def innerLocals : List Var := ["a", "b", "acc", "bits", "byte", "temp"]

def innerStep : Stmt := sequence [
  read "a" (tensor "shared") (matrixIndex (v "tileRow") 16 (v "k")),
  read "b" (tensor "shared" (lit 256)) (matrixIndex (v "tileCol") 16 (v "k")),
  .assign "acc" (.add (v "acc") (.mul (v "a") (v "b")))]

/-- One multiply-add reads both loaded tiles without changing their permissions. -/
theorem inner_step
    (binding : env "shared" = some (.shared, scratch))
    (rowEq : entry "tileRow" = .u64 (BitVec.ofNat 64 tileRow)) (rowBound : tileRow < 16)
    (colEq : entry "tileCol" = .u64 (BitVec.ofNat 64 tileCol)) (colBound : tileCol < 16)
    (kEq : entry "k" = .u64 (BitVec.ofNat 64 k)) (kBound : k < 16)
    (accEq : entry "acc" = .f32 accumulator) :
    Derives scale (TileMemory.table scale scratch) ⟨ctx.2.blockId.val, lane⟩ Stdlib.functions env (some ctx)
      (fun s r => s = entry ∧ Held scale scratch ⟨ctx.2.blockId.val, lane⟩ 1 protocol globalShares credits s r)
      innerStep
      (fun s r => (∃ value, s "acc" = .f32 value) ∧
        Held scale scratch ⟨ctx.2.blockId.val, lane⟩ 1 protocol globalShares credits s r ∧ Unchanged innerLocals entry s) R := by
  have addrA (s : State) (keep : Unchanged innerLocals entry s) (i : Nat) :
      (address (tensor "shared") (matrixIndex (v "tileRow") 16 (v "k")) i).eval env s (some ctx) =
        some (TileMemory.addressAt scratch ctx.2.blockId.val (tileRow*16+k) i) := by
    apply TileMemory.shared_address binding
    simp [matrixIndex, v, lit, AExpr.eval, keep "tileRow" (by decide), keep "k" (by decide),
      rowEq, kEq, Value.localValue, Value.arithmetic, ArithmeticOp.evalUInt, BitVec.ofNat_add, BitVec.ofNat_mul]
  have addrB (s : State) (keep : Unchanged innerLocals entry s) (i : Nat) :
      (address (tensor "shared" (lit 256)) (matrixIndex (v "tileCol") 16 (v "k")) i).eval env s (some ctx) =
        some (TileMemory.addressAt scratch ctx.2.blockId.val (256+tileCol*16+k) i) := by
    simp [address, tensor, matrixIndex, v, lit, Location.eval, AExpr.eval, binding,
      keep "tileCol" (by decide), keep "k" (by decide), colEq, kEq, Value.localValue,
      Value.arithmetic, ArithmeticOp.evalUInt, TileMemory.addressAt,
      BitVec.ofNat_add, BitVec.ofNat_mul, BitVec.add_assoc]
  have readA (i : Nat) (hi : i < 4) := TileMemory.tile_readable (scale := scale)
    (scratch := scratch) (block := ctx.2.blockId.val) (lane := lane)
    (show tileRow*16+k < 512 by omega) hi
  have readB (i : Nat) (hi : i < 4) := TileMemory.tile_readable (scale := scale)
    (scratch := scratch) (block := ctx.2.blockId.val) (lane := lane)
    (show 256+tileCol*16+k < 512 by omega) hi
  apply Derives.seq (read_shared (out := "a") readA (fun s keep i _ => addrA s (keep.weaken (by decide)) i))
  apply Derives.pointwise
  rintro s r ⟨⟨a, aEq⟩, keepA, held⟩
  have keptA : Unchanged innerLocals entry s := keepA.weaken (by decide)
  apply Derives.seq (Q := fun s' r' => (∃ b, s' "b" = .f32 b) ∧
    Unchanged ["b", "bits", "byte", "temp"] s s' ∧
    Held scale scratch ⟨ctx.2.blockId.val, lane⟩ 1 protocol globalShares credits s' r')
  · apply (read_shared readB (fun s' keep i _ => addrB s' (keptA.trans keep (fun _ h => h) (by decide)) i)).pre
    rintro s' r' ⟨rfl, rfl⟩; exact ⟨rfl, held⟩
  · apply Derives.pointwise
    rintro s' r' ⟨⟨b, bEq⟩, keepB, heldB⟩
    have keptB : Unchanged innerLocals entry s' := keptA.trans keepB (fun _ h => h) (by decide)
    have aEq' := (keepB "a" (by decide)).trans aEq
    have accEq' := ((keepB "acc" (by decide)).trans (keepA "acc" (by decide))).trans accEq
    let result := accumulator.map₂ (· + ·) (a.map₂ (· * ·) b)
    apply Derives.seq (Q := fun s r => (∃ value, s "acc" = .f32 value) ∧
      Held scale scratch ⟨ctx.2.blockId.val, lane⟩ 1 protocol globalShares credits s r ∧ Unchanged innerLocals entry s)
    · apply Derives.pre Derives.assign
      rintro s'' r'' ⟨rfl, rfl⟩
      refine ⟨.f32 result, ?_, ⟨result, by simp⟩, heldB.state, Unchanged.update keptB (by decide)⟩
      simp [result, v, AExpr.eval, aEq', bEq, accEq', Value.localValue, Value.arithmetic, ArithmeticOp.evalF32]
    · exact .skip

def innerLoopLocals : List Var := "k" :: innerLocals

/-- The sixteen contracted products are sequential within each output lane. -/
theorem inner_loop
    (binding : env "shared" = some (.shared, scratch))
    (rowEq : entry "tileRow" = .u64 (BitVec.ofNat 64 tileRow)) (rowBound : tileRow < 16)
    (colEq : entry "tileCol" = .u64 (BitVec.ofNat 64 tileCol)) (colBound : tileCol < 16)
    (accEq : entry "acc" = .f32 accumulator) :
    Derives scale (TileMemory.table scale scratch) ⟨ctx.2.blockId.val, lane⟩ Stdlib.functions env (some ctx)
      (fun s r => s = entry ∧ Held scale scratch ⟨ctx.2.blockId.val, lane⟩ 1 protocol globalShares (16+reserve) s r)
      (forLoop "k" (lit 16) innerStep)
      (fun s r => (∃ value, s "acc" = .f32 value) ∧
        Held scale scratch ⟨ctx.2.blockId.val, lane⟩ 1 protocol globalShares reserve s r ∧ Unchanged innerLoopLocals entry s) R := by
  let I (k : Nat) : Assertion := fun s r =>
    s "k" = .u64 (BitVec.ofNat 64 k) ∧ (∃ value, s "acc" = .f32 value) ∧
    Unchanged innerLoopLocals entry s ∧
    Held scale scratch ⟨ctx.2.blockId.val, lane⟩ 1 protocol globalShares (16-k+reserve) s r
  let P (k : Nat) : Assertion := fun s r =>
    s "k" = .u64 (BitVec.ofNat 64 k) ∧ (∃ value, s "acc" = .f32 value) ∧
    Unchanged innerLoopLocals entry s ∧
    Held scale scratch ⟨ctx.2.blockId.val, lane⟩ 1 protocol globalShares (16-k+reserve-1) s r
  have loop := counted_loop (x := "k") (bound := lit 16) (body := innerStep)
    (scale := scale) (table := TileMemory.table scale scratch) (thread := ⟨ctx.2.blockId.val, lane⟩)
    (env := env) (ctx := some ctx) (R := R) (by decide : 16 < 2^64) I P
    (fun _ _ _ _ h => h.1) (fun _ _ _ _ _ => rfl)
    (fun _ _ _ _ h => h.2.2.2.valid)
    (fun k s r hk h => by rw [h.2.2.2.credits_eq]; omega)
    (fun _ _ _ _ h => ⟨h.1, h.2.1, h.2.2.1, h.2.2.2.spend⟩)
    (fun k hk => by
      apply Derives.pointwise
      rintro s r ⟨counter, ⟨acc, accEq'⟩, keep, own⟩
      have checked := inner_step (scale := scale) (ctx := ctx) (lane := lane)
        (protocol := protocol) (globalShares := globalShares) (credits := 16-k+reserve-1) (R := R) binding
        ((keep "tileRow" (by decide)).trans rowEq) rowBound
        ((keep "tileCol" (by decide)).trans colEq) colBound counter hk accEq'
      refine Derives.consequence ?_ checked ?_ (fun _ _ h => h)
      · rintro s' r' ⟨rfl, rfl⟩; exact ⟨rfl, own⟩
      · rintro s' r' ⟨⟨value, valueEq⟩, own', kept⟩
        refine ⟨(kept "k" (by decide)).trans counter, by simp, ⟨value, by simpa using valueEq⟩,
          Unchanged.update (keep.trans kept (fun _ h => h) (by simp [innerLoopLocals])) (by simp [innerLoopLocals]), ?_⟩
        have budget : 16-k+reserve-1 = 16-(k+1)+reserve := by omega
        rw [budget] at own'
        exact own'.state)
  refine Derives.consequence ?_ loop ?_ (fun _ _ h => h)
  · rintro s r ⟨rfl, own⟩
    exact ⟨by simp, ⟨accumulator, by simpa using accEq⟩,
      Unchanged.update Unchanged.refl (by simp [innerLoopLocals]), by simpa using own.state⟩
  · rintro s r ⟨_, typed, keep, own⟩
    exact ⟨typed, by simpa using own, keep⟩

end Linear
end CatenaLean.Models.Qwen3.Proofs
