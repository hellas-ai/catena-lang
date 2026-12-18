import Qwen3.Proofs.LinearTile

namespace CatenaLean.Models.Qwen3.Proofs
namespace Linear
open TileCooperative
variable {scratch : MemRef} {protocol : Protocol}
set_option maxRecDepth 4096

def loadLocals : List Var := ["a", "b", "bits", "byte", "temp"]

/-- Padded lanes retain their zero value and still participate in both barriers. -/
theorem guarded_read {addresses : Nat → Address}
    (typed : ∃ value, entry out = .f32 value)
    (guard : condition.eval entry ctx = some accepted)
    (readable : accepted = true → ∀ i, i < 4 → 0 < globalShares (addresses i))
    (locations : accepted = true → ∀ s, Unchanged ["bits", "byte", "temp"] entry s →
      ∀ i, i < 4 → (address src index i).eval env s ctx = some (addresses i)) :
    Derives scale (TileMemory.table scale scratch) key Stdlib.functions env ctx
      (fun s r => s = entry ∧ Held scale scratch key label protocol globalShares credits s r)
      (.ifThenElse condition (read out src index) .skip)
      (fun s r => (∃ value, s out = .f32 value) ∧
        Unchanged [out, "bits", "byte", "temp"] entry s ∧
        Held scale scratch key label protocol globalShares credits s r) R := by
  apply Derives.branch
  · rintro s r ⟨rfl, _⟩; exact ⟨accepted, guard⟩
  · apply Derives.pointwise
    rintro s r ⟨⟨rfl, held⟩, active⟩
    change condition.eval s ctx = some true at active
    have yes : accepted = true := Option.some.inj (guard.symm.trans active)
    apply (read_global (readable yes) (locations yes)).pre
    rintro s' r' ⟨rfl, rfl⟩; exact ⟨rfl, held⟩
  · apply Derives.pre Derives.skip
    rintro s r ⟨⟨rfl, held⟩, _⟩
    exact ⟨typed, Unchanged.refl, held⟩

def aGuard (n : AExpr) (input : Nat) : BExpr :=
  .and (lt (v "row") n) (lt (v "inner") (lit input))
def bGuard (input output : Nat) : BExpr :=
  .and (lt (.add (v "columnBase") (v "tileRow")) (lit output)) (lt (v "inner") (lit input))
def aIndex (input : Nat) := matrixIndex (v "row") input (v "inner")
def bIndex (input : Nat) := matrixIndex (.add (v "columnBase") (v "tileRow")) input (v "inner")

def loadTiles (n : AExpr) (input output : Nat) (src weights : Tensor) : Stmt := sequence [
  .ifThenElse (aGuard n input) (read "a" src (aIndex input)) .skip,
  .ifThenElse (bGuard input output) (read "b" weights (bIndex input)) .skip]

/-- Global reads are required only for in-range rows and columns. -/
theorem load_tiles {source weight : Nat → Address}
    (aTyped : ∃ value, entry "a" = .f32 value) (bTyped : ∃ value, entry "b" = .f32 value)
    (aEval : (aGuard n input).eval entry ctx = some acceptA)
    (bEval : ∀ s, Unchanged loadLocals entry s → (bGuard input output).eval s ctx = some acceptB)
    (sourceRead : acceptA = true → ∀ i, i < 4 → 0 < globalShares (source i))
    (weightRead : acceptB = true → ∀ i, i < 4 → 0 < globalShares (weight i))
    (sourceLoc : acceptA = true → ∀ s, Unchanged loadLocals entry s → ∀ i, i < 4 →
      (address src (aIndex input) i).eval env s ctx = some (source i))
    (weightLoc : acceptB = true → ∀ s, Unchanged loadLocals entry s → ∀ i, i < 4 →
      (address weights (bIndex input) i).eval env s ctx = some (weight i)) :
    Derives scale (TileMemory.table scale scratch) key Stdlib.functions env ctx
      (fun s r => s = entry ∧ Held scale scratch key label protocol globalShares credits s r)
      (loadTiles n input output src weights)
      (fun s r => (∃ value, s "a" = .f32 value) ∧ (∃ value, s "b" = .f32 value) ∧
        Held scale scratch key label protocol globalShares credits s r ∧ Unchanged loadLocals entry s) R := by
  apply Derives.seq (guarded_read aTyped aEval sourceRead
    (fun h s keep => sourceLoc h s (keep.weaken (by decide))))
  apply Derives.pointwise
  rintro s r ⟨⟨a, aEq⟩, keepA, held⟩
  have keptA : Unchanged loadLocals entry s := keepA.weaken (by decide)
  have typedB : ∃ value, s "b" = .f32 value := by rw [keepA "b" (by decide)]; exact bTyped
  apply Derives.seq (Q := fun s' r' => (∃ value, s' "b" = .f32 value) ∧
    Unchanged ["b", "bits", "byte", "temp"] s s' ∧ Held scale scratch key label protocol globalShares credits s' r')
  · apply (guarded_read typedB (bEval s keptA) weightRead
      (fun h s' keep => weightLoc h s' (keptA.trans keep (fun _ h => h) (by decide)))).pre
    rintro s' r' ⟨rfl, rfl⟩; exact ⟨rfl, held⟩
  · apply Derives.pre Derives.skip
    rintro s' r' ⟨typedB', keepB, own⟩
    exact ⟨⟨a, (keepB "a" (by decide)).trans aEq⟩, typedB', own,
      keptA.trans keepB (fun _ h => h) (by decide)⟩

/-- Global reads are required only for in-range rows and columns. -/
theorem load_tiles_then {source weight : Nat → Address}
    (aTyped : ∃ value, entry "a" = .f32 value) (bTyped : ∃ value, entry "b" = .f32 value)
    (aEval : (aGuard n input).eval entry ctx = some acceptA)
    (bEval : ∀ s, Unchanged loadLocals entry s → (bGuard input output).eval s ctx = some acceptB)
    (sourceRead : acceptA = true → ∀ i, i < 4 → 0 < globalShares (source i))
    (weightRead : acceptB = true → ∀ i, i < 4 → 0 < globalShares (weight i))
    (sourceLoc : acceptA = true → ∀ s, Unchanged loadLocals entry s → ∀ i, i < 4 →
      (address src (aIndex input) i).eval env s ctx = some (source i))
    (weightLoc : acceptB = true → ∀ s, Unchanged loadLocals entry s → ∀ i, i < 4 →
      (address weights (bIndex input) i).eval env s ctx = some (weight i))
    (continuation : Derives scale (TileMemory.table scale scratch) key Stdlib.functions env ctx
      (fun s r => (∃ value, s "a" = .f32 value) ∧ (∃ value, s "b" = .f32 value) ∧
        Held scale scratch key label protocol globalShares credits s r ∧ Unchanged loadLocals entry s)
      tail Q R) :
    Derives scale (TileMemory.table scale scratch) key Stdlib.functions env ctx
      (fun s r => s = entry ∧ Held scale scratch key label protocol globalShares credits s r)
      (.seq (.ifThenElse (aGuard n input) (read "a" src (aIndex input)) .skip)
        (.seq (.ifThenElse (bGuard input output) (read "b" weights (bIndex input)) .skip) tail)) Q R := by
  apply Derives.seq (guarded_read aTyped aEval sourceRead
    (fun h s keep => sourceLoc h s (keep.weaken (by decide))))
  apply Derives.pointwise
  rintro s r ⟨⟨a, aEq⟩, keepA, held⟩
  have keptA : Unchanged loadLocals entry s := keepA.weaken (by decide)
  have typedB : ∃ value, s "b" = .f32 value := by rw [keepA "b" (by decide)]; exact bTyped
  apply Derives.seq (Q := fun s' r' => (∃ value, s' "b" = .f32 value) ∧
    Unchanged ["b", "bits", "byte", "temp"] s s' ∧ Held scale scratch key label protocol globalShares credits s' r')
  · apply (guarded_read typedB (bEval s keptA) weightRead
      (fun h s' keep => weightLoc h s' (keptA.trans keep (fun _ h => h) (by decide)))).pre
    rintro s' r' ⟨rfl, rfl⟩; exact ⟨rfl, held⟩
  · apply Derives.pre continuation
    rintro s' r' ⟨typedB', keepB, own⟩
    exact ⟨⟨a, (keepB "a" (by decide)).trans aEq⟩, typedB', own,
      keptA.trans keepB (fun _ h => h) (by decide)⟩

end Linear
end CatenaLean.Models.Qwen3.Proofs
