import Qwen3.Proofs.LinearStep

namespace CatenaLean.Models.Qwen3.Proofs
namespace Linear
open TileCooperative
variable {scratch : MemRef}
set_option maxRecDepth 4096

def cycles : Nat → Protocol
  | 0 => []
  | n+1 => 0 :: 1 :: cycles n

def loopLocals : List Var := "kTile" :: stepLocals

/-- The K tiles reuse the same shared allocation only after the previous
iteration's reuse barrier. The budget includes both actual nested loops. -/
theorem tile_loop {source weight : Nat → Nat → Address}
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
      (address weights (bIndex input) i).eval env s (some ctx) = some (weight k i)) :
    Derives scale (TileMemory.table scale scratch) ⟨ctx.2.blockId.val, lane⟩ Stdlib.functions env (some ctx)
      (fun s r => s = entry ∧ Held scale scratch ⟨ctx.2.blockId.val, lane⟩ 0 (cycles ((input+15)/16)) globalShares (((input+15)/16)*17+reserve) s r)
      (forLoop "kTile" (lit ((input+15)/16)) (tileStep n input output src weights))
      (fun s r => (∃ value, s "acc" = .f32 value) ∧
        Held scale scratch ⟨ctx.2.blockId.val, lane⟩ 0 [] globalShares reserve s r ∧ Unchanged loopLocals entry s) R := by
  let count := (input+15)/16
  let I (k : Nat) : Assertion := fun s r =>
    s "kTile" = .u64 (BitVec.ofNat 64 k) ∧ (∃ value, s "acc" = .f32 value) ∧
    Unchanged loopLocals entry s ∧
    Held scale scratch ⟨ctx.2.blockId.val, lane⟩ 0 (cycles (count-k)) globalShares ((count-k)*17+reserve) s r
  let P (k : Nat) : Assertion := fun s r =>
    s "kTile" = .u64 (BitVec.ofNat 64 k) ∧ (∃ value, s "acc" = .f32 value) ∧
    Unchanged loopLocals entry s ∧
    Held scale scratch ⟨ctx.2.blockId.val, lane⟩ 0 (cycles (count-k)) globalShares ((count-k)*17+reserve-1) s r
  have loop := counted_loop (x := "kTile") (bound := lit count) (body := tileStep n input output src weights)
    (scale := scale) (table := TileMemory.table scale scratch) (thread := ⟨ctx.2.blockId.val, lane⟩)
    (env := env) (ctx := some ctx) (R := R) countBound I P
    (fun _ _ _ _ h => h.1) (fun _ _ _ _ _ => rfl)
    (fun _ _ _ _ h => h.2.2.2.valid)
    (fun k s r hk h => by rw [h.2.2.2.credits_eq]; omega)
    (fun _ _ _ _ h => ⟨h.1, h.2.1, h.2.2.1, h.2.2.2.spend⟩)
    (fun k hk => by
      apply Derives.pointwise
      rintro s r ⟨counter, ⟨acc, accEq'⟩, keep, own⟩
      have remaining : count-k = (count-(k+1))+1 := by omega
      have budget : (count-k)*17+reserve-1 = 16+((count-(k+1))*17+reserve) := by omega
      have checked := tile_step (scale := scale) (ctx := ctx) (lane := lane)
        (protocol := cycles (count-(k+1))) (globalShares := globalShares)
        (reserve := (count-(k+1))*17+reserve) (R := R) binding
        ((keep "lane" (by decide)).trans laneEq) laneBound
        ((keep "tileRow" (by decide)).trans rowEq) rowBound
        ((keep "tileCol" (by decide)).trans colEq) colBound counter accEq'
        (fun s' kept => checks k hk s' (keep.trans kept (fun _ h => h) (by simp [loopLocals])))
        (sourceRead k hk) (weightRead k hk)
        (fun yes s' kept => sourceLoc k hk yes s' (keep.trans kept (fun _ h => h) (by simp [loopLocals])))
        (fun yes s' kept => weightLoc k hk yes s' (keep.trans kept (fun _ h => h) (by simp [loopLocals])))
      refine Derives.consequence ?_ checked ?_ (fun _ _ h => h)
      · rintro s' r' ⟨rfl, rfl⟩
        rw [budget] at own
        exact ⟨rfl, by simpa only [remaining, cycles] using own⟩
      · rintro s' r' ⟨⟨value, valueEq⟩, own', kept⟩
        refine ⟨(kept "kTile" (by decide)).trans counter, by simp, ⟨value, by simpa using valueEq⟩,
          Unchanged.update (keep.trans kept (fun _ h => h) (by simp [loopLocals])) (by simp [loopLocals]), own'.state⟩)
  refine Derives.consequence ?_ loop ?_ (fun _ _ h => h)
  · rintro s r ⟨rfl, own⟩
    exact ⟨by simp, ⟨accumulator, by simpa using accEq⟩,
      Unchanged.update Unchanged.refl (by simp [loopLocals]), by simpa [count] using own.state⟩
  · rintro s r ⟨_, typed, keep, own⟩
    exact ⟨typed, by simpa [cycles, count] using own, keep⟩

end Linear
end CatenaLean.Models.Qwen3.Proofs
