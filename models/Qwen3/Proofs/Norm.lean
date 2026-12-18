import Qwen3.Proofs.Cooperative
import Qwen3.Proofs.CooperativeLaunch

namespace CatenaLean.Models.Qwen3.Proofs
namespace Norm
open Cooperative
variable {scratch : MemRef} {protocol : Protocol}

def sumLocals : List Var := ["col", "a", "acc", "bits", "byte", "temp"]

def sumStep (width : Nat) (src : Tensor) : Stmt := sequence [
  .assign "col" (.add (.mul (v "chunk") (lit 128)) (v "lane")),
  .ifThenElse (lt (v "col") (lit width)) (sequence [
    read "a" src (matrixIndex (v "row") width (v "col")),
    .assign "acc" (.add (v "acc") (.mul (v "a") (v "a")))]) .skip]

theorem sum_step {addresses : Nat → Address}
    (chunkEq : entry "chunk" = .u64 (BitVec.ofNat 64 chunk))
    (laneEq : entry "lane" = .u64 (BitVec.ofNat 64 lane))
    (colBound : chunk * 128 + lane < 2^64) (widthBound : width < 2^64)
    (accTyped : ∃ value, entry "acc" = .f32 value)
    (readable : chunk * 128 + lane < width → ∀ i, i < 4 → 0 < globalShares (addresses i))
    (locations : ∀ s, Unchanged sumLocals entry s →
      s "col" = .u64 (BitVec.ofNat 64 (chunk * 128 + lane)) → ∀ i, i < 4 →
        (address src (matrixIndex (v "row") width (v "col")) i).eval env s ctx = some (addresses i)) :
    Derives scale (Reduction.table scale scratch) key Stdlib.functions env ctx
      (fun s r => s = entry ∧ Held scale scratch key label protocol globalShares credits s r)
      (sumStep width src)
      (fun s r => (∃ value, s "acc" = .f32 value) ∧
        Held scale scratch key label protocol globalShares credits s r ∧ Unchanged sumLocals entry s) R := by
  let initialized := entry.update "col" (.u64 (BitVec.ofNat 64 (chunk * 128 + lane)))
  have kept : Unchanged sumLocals entry initialized := Unchanged.update Unchanged.refl (by decide)
  have typed : ∃ value, initialized "acc" = .f32 value := by simpa [initialized] using accTyped
  have guard : (lt (v "col") (lit width)).eval initialized ctx = some (decide (chunk * 128 + lane < width)) := by
    simp [lt, v, lit, BExpr.eval, AExpr.eval, initialized, Value.localValue, Value.le,
      Nat.mod_eq_of_lt colBound, Nat.mod_eq_of_lt widthBound, ← Nat.not_le]
  apply Derives.seq (Q := fun s r => s = initialized ∧ Held scale scratch key label protocol globalShares credits s r)
  · apply Derives.pre Derives.assign
    rintro s r ⟨rfl, held⟩
    refine ⟨_, ?_, rfl, held.state⟩
    simp [v, lit, AExpr.eval, chunkEq, laneEq, Value.localValue,
      Value.arithmetic, ArithmeticOp.evalUInt, BitVec.ofNat_add, BitVec.ofNat_mul]
  · apply Derives.seq (Q := fun s r => (∃ value, s "acc" = .f32 value) ∧
      Held scale scratch key label protocol globalShares credits s r ∧ Unchanged sumLocals entry s)
    · apply Derives.branch
      · rintro s r ⟨rfl, _⟩; exact ⟨_, guard⟩
      · apply Derives.pointwise
        rintro s r ⟨⟨rfl, held⟩, active⟩
        change (lt (v "col") (lit width)).eval initialized ctx = some true at active
        rw [guard] at active
        have inside := of_decide_eq_true (Option.some.inj active)
        apply Derives.seq (Q := fun s r => (∃ value, s "a" = .f32 value) ∧
          Unchanged ["a", "bits", "byte", "temp"] initialized s ∧
          Held scale scratch key label protocol globalShares credits s r)
        · apply (read_global (readable inside) (fun s keep i hi =>
            locations s (kept.trans keep (fun _ h => h) (by decide))
              (by simpa [initialized] using keep "col" (by decide)) i hi)).pre
          rintro s' r' ⟨rfl, rfl⟩; exact ⟨rfl, held⟩
        · apply Derives.seq (Q := fun s r => (∃ value, s "acc" = .f32 value) ∧
            Held scale scratch key label protocol globalShares credits s r ∧ Unchanged sumLocals entry s)
          · apply Derives.pre Derives.assign
            rintro s' r' ⟨⟨a, aEq⟩, keep, own⟩
            obtain ⟨acc, accEq⟩ := typed
            have accEq' := (keep "acc" (by decide)).trans accEq
            refine ⟨.f32 (acc.map₂ (· + ·) (a.map₂ (· * ·) a)), ?_, ⟨acc.map₂ (· + ·) (a.map₂ (· * ·) a), by simp⟩, own.state, ?_⟩
            · simp [v, AExpr.eval, accEq', aEq, Value.localValue, Value.arithmetic, ArithmeticOp.evalF32]
            · exact Unchanged.update (kept.trans keep (fun _ h => h) (by decide)) (by decide)
          · exact Derives.skip
      · apply Derives.pre Derives.skip
        rintro s r ⟨⟨rfl, own⟩, _⟩; exact ⟨typed, own, kept⟩
    · exact Derives.skip

def sumLoopLocals : List Var := "chunk" :: sumLocals

/-- RMSNorm's complete strided sum-of-squares loop, including padded columns
and the work credit consumed by each iteration. -/
theorem sum_loop {addresses : Nat → Nat → Address}
    (widthBound : width ≤ 1024) (laneBound : lane < 128)
    (laneEq : entry "lane" = .u64 (BitVec.ofNat 64 lane))
    (accTyped : ∃ value, entry "acc" = .f32 value)
    (readable : ∀ chunk, chunk < (width+127)/128 → chunk * 128 + lane < width →
      ∀ i, i < 4 → 0 < globalShares (addresses chunk i))
    (locations : ∀ chunk, chunk < (width+127)/128 → ∀ s, Unchanged sumLoopLocals entry s →
      s "col" = .u64 (BitVec.ofNat 64 (chunk * 128 + lane)) → ∀ i, i < 4 →
        (address src (matrixIndex (v "row") width (v "col")) i).eval env s ctx = some (addresses chunk i)) :
    Derives scale (Reduction.table scale scratch) key Stdlib.functions env ctx
      (fun s r => s = entry ∧ Held scale scratch key label protocol globalShares ((width+127)/128 + reserve) s r)
      (forLoop "chunk" (lit ((width+127)/128)) (sumStep width src))
      (fun s r => (∃ value, s "acc" = .f32 value) ∧
        Held scale scratch key label protocol globalShares reserve s r ∧ Unchanged sumLoopLocals entry s) R := by
  let count := (width+127)/128
  let I (k : Nat) : Assertion := fun s r =>
    s "chunk" = .u64 (BitVec.ofNat 64 k) ∧ (∃ value, s "acc" = .f32 value) ∧
    Unchanged sumLoopLocals entry s ∧ Held scale scratch key label protocol globalShares (count-k+reserve) s r
  let P (k : Nat) : Assertion := fun s r =>
    s "chunk" = .u64 (BitVec.ofNat 64 k) ∧ (∃ value, s "acc" = .f32 value) ∧
    Unchanged sumLoopLocals entry s ∧ Held scale scratch key label protocol globalShares (count-k+reserve-1) s r
  have loop := counted_loop (x := "chunk") (bound := lit count) (body := sumStep width src)
    (scale := scale) (table := Reduction.table scale scratch) (thread := key) (env := env) (ctx := ctx) (R := R)
    (count := count) (by dsimp [count]; omega) I P
    (fun _ _ _ _ h => h.1) (fun _ _ _ _ _ => rfl)
    (fun _ _ _ _ h => h.2.2.2.valid)
    (fun k s r hk h => by rw [h.2.2.2.credits_eq]; omega)
    (fun _ _ _ _ h => ⟨h.1, h.2.1, h.2.2.1, h.2.2.2.spend⟩)
    (fun k hk => by
      apply Derives.pointwise
      rintro s r ⟨counter, acc, keep, held⟩
      have laneEq' := (keep "lane" (by decide)).trans laneEq
      have step := sum_step (scale := scale) (scratch := scratch) (key := key)
        (label := label) (protocol := protocol) (globalShares := globalShares)
        (credits := count-k+reserve-1) (R := R) counter laneEq'
        (by dsimp [count] at hk; omega) (by omega) acc (readable k hk)
        (fun s' kept col i hi => locations k hk s' (keep.trans kept (fun _ h => h) (by simp [sumLoopLocals])) col i hi)
      refine Derives.consequence ?_ step ?_ (fun _ _ h => h)
      · rintro s' r' ⟨rfl, rfl⟩; exact ⟨rfl, held⟩
      · rintro s' r' ⟨typed, own, kept⟩
        have counter' := (kept "chunk" (by decide)).trans counter
        refine ⟨counter', ?_⟩
        refine ⟨by simp, ?_, ?_, ?_⟩
        · simpa only [State.update, show ("acc" : Var) ≠ "chunk" by decide, ↓reduceIte] using typed
        · exact Unchanged.update (keep.trans kept (fun _ h => h) (by simp [sumLoopLocals])) (by simp [sumLoopLocals])
        · have budget : count-k+reserve-1 = count-(k+1)+reserve := by omega
          rw [budget] at own
          exact own.state)
  refine Derives.consequence ?_ loop ?_ (fun _ _ h => h)
  · rintro s r ⟨rfl, held⟩
    exact ⟨by simp, by simpa using accTyped,
      Unchanged.update Unchanged.refl (by simp [sumLoopLocals]), by simpa [count] using held.state⟩
  · rintro s r ⟨_, typed, keep, held⟩
    exact ⟨typed, by simpa using held, keep⟩

def outputLocals : List Var := ["col", "a", "b", "bits", "byte", "temp"]

def outputStep (width : Nat) (src dst weights : Tensor) : Stmt := sequence [
  .assign "col" (.add (.mul (v "chunk") (lit 128)) (v "lane")),
  .ifThenElse (lt (v "col") (lit width)) (sequence [
    read "a" src (matrixIndex (v "row") width (v "col")),
    read "b" weights (v "col"),
    write dst (matrixIndex (v "row") width (v "col"))
      (.mul (.mul (v "a") (v "factor")) (v "b"))]) .skip]

theorem output_step {source weight target : Nat → Address}
    (chunkEq : entry "chunk" = .u64 (BitVec.ofNat 64 chunk))
    (laneEq : entry "lane" = .u64 (BitVec.ofNat 64 lane))
    (colBound : chunk * 128 + lane < 2^64) (widthBound : width < 2^64)
    (factorTyped : ∃ value, entry "factor" = .f32 value)
    (sourceRead : chunk * 128 + lane < width → ∀ i, i < 4 → 0 < globalShares (source i))
    (weightRead : chunk * 128 + lane < width → ∀ i, i < 4 → 0 < globalShares (weight i))
    (targetWrite : chunk * 128 + lane < width → ∀ i, i < 4 → globalShares (target i) = scale.denominator)
    (locations : ∀ s, Unchanged outputLocals entry s →
      s "col" = .u64 (BitVec.ofNat 64 (chunk * 128 + lane)) → ∀ i, i < 4 →
        (address src (matrixIndex (v "row") width (v "col")) i).eval env s ctx = some (source i) ∧
        (address weights (v "col") i).eval env s ctx = some (weight i) ∧
        (address dst (matrixIndex (v "row") width (v "col")) i).eval env s ctx = some (target i)) :
    Derives scale (Reduction.table scale scratch) key Stdlib.functions env ctx
      (fun s r => s = entry ∧ Held scale scratch key label protocol globalShares credits s r)
      (outputStep width src dst weights)
      (fun s r => Held scale scratch key label protocol globalShares credits s r ∧ Unchanged outputLocals entry s) R := by
  let initialized := entry.update "col" (.u64 (BitVec.ofNat 64 (chunk * 128 + lane)))
  have kept : Unchanged outputLocals entry initialized := Unchanged.update Unchanged.refl (by decide)
  have guard : (lt (v "col") (lit width)).eval initialized ctx = some (decide (chunk * 128 + lane < width)) := by
    simp [lt, v, lit, BExpr.eval, AExpr.eval, initialized, Value.localValue, Value.le,
      Nat.mod_eq_of_lt colBound, Nat.mod_eq_of_lt widthBound, ← Nat.not_le]
  apply Derives.seq (Q := fun s r => s = initialized ∧ Held scale scratch key label protocol globalShares credits s r)
  · apply Derives.pre Derives.assign
    rintro s r ⟨rfl, held⟩
    refine ⟨_, ?_, rfl, held.state⟩
    simp [v, lit, AExpr.eval, chunkEq, laneEq, Value.localValue,
      Value.arithmetic, ArithmeticOp.evalUInt, BitVec.ofNat_add, BitVec.ofNat_mul]
  · apply Derives.seq (Q := fun s r => Held scale scratch key label protocol globalShares credits s r ∧ Unchanged outputLocals entry s)
    · apply Derives.branch
      · rintro s r ⟨rfl, _⟩; exact ⟨_, guard⟩
      · apply Derives.pointwise
        rintro s r ⟨⟨rfl, held⟩, active⟩
        change (lt (v "col") (lit width)).eval initialized ctx = some true at active
        rw [guard] at active
        have inside := of_decide_eq_true (Option.some.inj active)
        apply Derives.seq (Q := fun s r => (∃ value, s "a" = .f32 value) ∧
          Unchanged ["a", "bits", "byte", "temp"] initialized s ∧
          Held scale scratch key label protocol globalShares credits s r)
        · apply (read_global (sourceRead inside) (fun s keep i hi =>
            (locations s (kept.trans keep (fun _ h => h) (by decide))
              (by simpa [initialized] using keep "col" (by decide)) i hi).1)).pre
          rintro s' r' ⟨rfl, rfl⟩; exact ⟨rfl, held⟩
        · apply Derives.pointwise
          rintro s' r' ⟨⟨a, aEq⟩, keepA, ownA⟩
          have keptA : Unchanged outputLocals entry s' := kept.trans keepA (fun _ h => h) (by decide)
          have colA : s' "col" = .u64 (BitVec.ofNat 64 (chunk*128+lane)) := by
            simpa [initialized] using keepA "col" (by decide)
          apply Derives.seq (Q := fun s r => (∃ value, s "b" = .f32 value) ∧
            Unchanged ["b", "bits", "byte", "temp"] s' s ∧
            Held scale scratch key label protocol globalShares credits s r)
          · apply (read_global (weightRead inside) (fun s keep i hi =>
              (locations s (keptA.trans keep (fun _ h => h) (by decide))
                ((keep "col" (by decide)).trans colA) i hi).2.1)).pre
            rintro s'' r'' ⟨rfl, rfl⟩; exact ⟨rfl, ownA⟩
          · apply Derives.pointwise
            rintro s'' r'' ⟨⟨b, bEq⟩, keepB, ownB⟩
            have keptB : Unchanged outputLocals entry s'' := keptA.trans keepB (fun _ h => h) (by decide)
            have aEq' := (keepB "a" (by decide)).trans aEq
            obtain ⟨factor, factorEq⟩ := factorTyped
            have factorEq' := (keptB "factor" (by decide)).trans factorEq
            apply Derives.seq (Q := fun s r => Held scale scratch key label protocol globalShares credits s r ∧
              Unchanged outputLocals entry s)
            · have store := write_global (scratch := scratch) (key := key) (label := label)
                (protocol := protocol) (credits := credits) (R := R)
                (expression := .mul (.mul (v "a") (v "factor")) (v "b"))
                (value := (a.map₂ (· * ·) factor).map₂ (· * ·) b)
                (by simp [v, AExpr.eval, aEq', bEq, factorEq', Value.localValue, Value.arithmetic, ArithmeticOp.evalF32])
                (targetWrite inside) (fun s keep i hi =>
                  (locations s (keptB.trans keep (fun _ h => h) (by decide))
                    ((keep "col" (by decide)).trans ((keepB "col" (by decide)).trans colA)) i hi).2.2)
              refine Derives.consequence ?_ store ?_ (fun _ _ h => h)
              · rintro s''' r''' ⟨rfl, rfl⟩; exact ⟨rfl, ownB⟩
              · rintro s''' r''' ⟨keep, own⟩
                exact ⟨own, keptB.trans keep (fun _ h => h) (by decide)⟩
            · exact Derives.skip
      · apply Derives.pre Derives.skip
        rintro s r ⟨⟨rfl, own⟩, _⟩; exact ⟨own, kept⟩
    · exact Derives.skip

def outputLoopLocals : List Var := "chunk" :: outputLocals

theorem output_loop {source weight target : Nat → Nat → Address}
    (widthBound : width ≤ 1024) (laneBound : lane < 128)
    (laneEq : entry "lane" = .u64 (BitVec.ofNat 64 lane))
    (factorTyped : ∃ value, entry "factor" = .f32 value)
    (sourceRead : ∀ chunk, chunk < (width+127)/128 → chunk * 128 + lane < width →
      ∀ i, i < 4 → 0 < globalShares (source chunk i))
    (weightRead : ∀ chunk, chunk < (width+127)/128 → chunk * 128 + lane < width →
      ∀ i, i < 4 → 0 < globalShares (weight chunk i))
    (targetWrite : ∀ chunk, chunk < (width+127)/128 → chunk * 128 + lane < width →
      ∀ i, i < 4 → globalShares (target chunk i) = scale.denominator)
    (locations : ∀ chunk, chunk < (width+127)/128 → ∀ s, Unchanged outputLoopLocals entry s →
      s "col" = .u64 (BitVec.ofNat 64 (chunk * 128 + lane)) → ∀ i, i < 4 →
        (address src (matrixIndex (v "row") width (v "col")) i).eval env s ctx = some (source chunk i) ∧
        (address weights (v "col") i).eval env s ctx = some (weight chunk i) ∧
        (address dst (matrixIndex (v "row") width (v "col")) i).eval env s ctx = some (target chunk i)) :
    Derives scale (Reduction.table scale scratch) key Stdlib.functions env ctx
      (fun s r => s = entry ∧ Held scale scratch key label protocol globalShares ((width+127)/128 + reserve) s r)
      (forLoop "chunk" (lit ((width+127)/128)) (outputStep width src dst weights))
      (fun s r => Held scale scratch key label protocol globalShares reserve s r ∧ Unchanged outputLoopLocals entry s) R := by
  let count := (width+127)/128
  let I (k : Nat) : Assertion := fun s r =>
    s "chunk" = .u64 (BitVec.ofNat 64 k) ∧ Unchanged outputLoopLocals entry s ∧
    Held scale scratch key label protocol globalShares (count-k+reserve) s r
  let P (k : Nat) : Assertion := fun s r =>
    s "chunk" = .u64 (BitVec.ofNat 64 k) ∧ Unchanged outputLoopLocals entry s ∧
    Held scale scratch key label protocol globalShares (count-k+reserve-1) s r
  have loop := counted_loop (x := "chunk") (bound := lit count) (body := outputStep width src dst weights)
    (scale := scale) (table := Reduction.table scale scratch) (thread := key) (env := env) (ctx := ctx) (R := R)
    (count := count) (by dsimp [count]; omega) I P
    (fun _ _ _ _ h => h.1) (fun _ _ _ _ _ => rfl)
    (fun _ _ _ _ h => h.2.2.valid)
    (fun k s r hk h => by rw [h.2.2.credits_eq]; omega)
    (fun _ _ _ _ h => ⟨h.1, h.2.1, h.2.2.spend⟩)
    (fun k hk => by
      apply Derives.pointwise
      rintro s r ⟨counter, keep, held⟩
      have laneEq' := (keep "lane" (by decide)).trans laneEq
      have factorTyped' : ∃ value, s "factor" = .f32 value := by
        rw [keep "factor" (by decide)]; exact factorTyped
      have step := output_step (scale := scale) (scratch := scratch) (key := key)
        (label := label) (protocol := protocol) (globalShares := globalShares)
        (credits := count-k+reserve-1) (R := R) counter laneEq'
        (by dsimp [count] at hk; omega) (by omega) factorTyped'
        (sourceRead k hk) (weightRead k hk) (targetWrite k hk)
        (fun s' kept col i hi => locations k hk s' (keep.trans kept (fun _ h => h) (by simp [outputLoopLocals])) col i hi)
      refine Derives.consequence ?_ step ?_ (fun _ _ h => h)
      · rintro s' r' ⟨rfl, rfl⟩; exact ⟨rfl, held⟩
      · rintro s' r' ⟨own, kept⟩
        have counter' := (kept "chunk" (by decide)).trans counter
        refine ⟨counter', by simp, ?_, ?_⟩
        · exact Unchanged.update (keep.trans kept (fun _ h => h) (by simp [outputLoopLocals])) (by simp [outputLoopLocals])
        · have budget : count-k+reserve-1 = count-(k+1)+reserve := by omega
          rw [budget] at own
          exact own.state)
  refine Derives.consequence ?_ loop ?_ (fun _ _ h => h)
  · rintro s r ⟨rfl, held⟩
    exact ⟨by simp, Unchanged.update Unchanged.refl (by simp [outputLoopLocals]), by simpa [count] using held.state⟩
  · rintro s r ⟨_, keep, held⟩
    exact ⟨by simpa using held, keep⟩

def coreLocals : List Var :=
  ["chunk", "col", "a", "b", "acc", "bits", "byte", "temp", "reduceA", "reduceB", "sumSquares", "factor"]

def core (width : Nat) (src dst weights : Tensor) : Stmt := sequence [
  forLoop "chunk" (lit ((width+127)/128)) (sumStep width src),
  write (tensor "shared") (v "lane") (v "acc"), reduceSum,
  read "sumSquares" (tensor "shared") (lit 0),
  .call ["factor"] "f32.sqrt" [.add (.div (v "sumSquares") (fnat width)) (fbits epsilonBits)],
  .assign "factor" (.div (fnat 1) (v "factor")),
  forLoop "chunk" (lit ((width+127)/128)) (outputStep width src dst weights)]

/-- Exact RMSNorm computation after the three lane/row/accumulator assignments. -/
theorem core_derivation {source weight target : Nat → Nat → Address}
    (widthBound : width ≤ 1024) (laneBound : lane < 128)
    (binding : env "shared" = some (.shared, scratch))
    (laneEq : entry "lane" = .u64 (BitVec.ofNat 64 lane))
    (accTyped : ∃ value, entry "acc" = .f32 value)
    (sourceRead : ∀ chunk, chunk < (width+127)/128 → chunk * 128 + lane < width →
      ∀ i, i < 4 → 0 < globalShares (source chunk i))
    (weightRead : ∀ chunk, chunk < (width+127)/128 → chunk * 128 + lane < width →
      ∀ i, i < 4 → 0 < globalShares (weight chunk i))
    (targetWrite : ∀ chunk, chunk < (width+127)/128 → chunk * 128 + lane < width →
      ∀ i, i < 4 → globalShares (target chunk i) = scale.denominator)
    (locations : ∀ chunk, chunk < (width+127)/128 → ∀ s, Unchanged coreLocals entry s →
      s "col" = .u64 (BitVec.ofNat 64 (chunk * 128 + lane)) → ∀ i, i < 4 →
        (address src (matrixIndex (v "row") width (v "col")) i).eval env s (some ctx) = some (source chunk i) ∧
        (address weights (v "col") i).eval env s (some ctx) = some (weight chunk i) ∧
        (address dst (matrixIndex (v "row") width (v "col")) i).eval env s (some ctx) = some (target chunk i)) :
    Derives scale (Reduction.table scale scratch) ⟨ctx.2.blockId.val, lane⟩ Stdlib.functions env (some ctx)
      (fun s r => s = entry ∧ Held scale scratch ⟨ctx.2.blockId.val, lane⟩ 0 Reduction.protocol
        globalShares (2*((width+127)/128)+reserve) s r)
      (core width src dst weights)
      (fun s r => Held scale scratch ⟨ctx.2.blockId.val, lane⟩ 2 [] globalShares reserve s r ∧
        Unchanged coreLocals entry s) R := by
  let count := (width+127)/128
  have initBudget : 2*count+reserve = count+(count+reserve) := by omega
  apply Derives.seq (Q := fun s r => (∃ value, s "acc" = .f32 value) ∧
    Held scale scratch ⟨ctx.2.blockId.val, lane⟩ 0 Reduction.protocol globalShares (count+reserve) s r ∧
    Unchanged sumLoopLocals entry s)
  · rw [show 2*((width+127)/128)+reserve = count+(count+reserve) from initBudget]
    exact sum_loop widthBound laneBound laneEq accTyped sourceRead
      (fun chunk hk s keep col i hi => (locations chunk hk s (keep.weaken (by decide)) col i hi).1)
  · apply Derives.pointwise
    rintro s r ⟨⟨acc, accEq⟩, own, keepSum⟩
    have kept : Unchanged coreLocals entry s := keepSum.weaken (by decide)
    have laneEq' := (kept "lane" (by decide)).trans laneEq
    apply (Cooperative.sum_word_then (rest := []) (credits := count+reserve) binding laneEq' laneBound
      (expression := v "acc") (value := acc) (by simp [v, AExpr.eval, accEq, Value.localValue]) ?_).pre
    · rintro s' r' ⟨rfl, rfl⟩; exact ⟨rfl, own⟩
    · apply Derives.pointwise
      rintro s' r' ⟨⟨squares, squaresEq⟩, own', keepReduction⟩
      have kept' : Unchanged coreLocals entry s' := kept.trans keepReduction (fun _ h => h) (by decide)
      apply Derives.seq (sqrt_float own'.valid
        (value := (squares.map₂ (· / ·) ⟨BitVec.ofNat 32 (UInt64.ofNat width).toFloat32.toBits.toNat⟩).map₂ (· + ·) ⟨BitVec.ofNat 32 epsilonBits⟩)
        (by simp [v, fnat, fbits, AExpr.eval, squaresEq, Value.localValue, Value.arithmetic, ArithmeticOp.evalF32]))
      apply Derives.pointwise
      rintro s'' r'' ⟨⟨factor, factorEq⟩, keepFactor, resourceEq⟩
      subst r''
      have kept'' : Unchanged coreLocals entry s'' := kept'.trans keepFactor (fun _ h => h) (by decide)
      let factorValue : F32 := (⟨BitVec.ofNat 32 (UInt64.ofNat 1).toFloat32.toBits.toNat⟩ : F32).map₂ (· / ·) factor
      let normalized := s''.update "factor" (.f32 factorValue)
      have keepNorm : Unchanged coreLocals entry normalized := Unchanged.update kept'' (by decide)
      apply Derives.seq (Q := fun s r => s = normalized ∧ r = r')
      · apply Derives.pre Derives.assign
        rintro s''' r''' ⟨rfl, rfl⟩
        refine ⟨.f32 factorValue, ?_, rfl, rfl⟩
        simp [factorValue, v, fnat, fbits, AExpr.eval, factorEq, Value.localValue, Value.arithmetic, ArithmeticOp.evalF32]
      · apply Derives.seq (Q := fun s r => Held scale scratch ⟨ctx.2.blockId.val, lane⟩ 2 [] globalShares reserve s r ∧
          Unchanged coreLocals entry s)
        · have output := output_loop (scale := scale) (scratch := scratch) (key := ⟨ctx.2.blockId.val, lane⟩)
            (label := 2) (protocol := []) (reserve := reserve) (R := R)
            widthBound laneBound ((keepNorm "lane" (by decide)).trans laneEq)
            (show ∃ value, normalized "factor" = .f32 value from ⟨factorValue, by simp [normalized]⟩)
            sourceRead weightRead targetWrite
            (fun chunk hk s keep col i hi => locations chunk hk s (keepNorm.trans keep (fun _ h => h) (by decide)) col i hi)
          refine Derives.consequence ?_ output ?_ (fun _ _ h => h)
          · rintro s''' r''' ⟨rfl, rfl⟩; exact ⟨rfl, own'.state⟩
          · rintro s''' r''' ⟨held, keep⟩
            exact ⟨held, keepNorm.trans keep (fun _ h => h) (by decide)⟩
        · exact Derives.skip

def locals : List Var := "lane" :: "row" :: coreLocals

def body (width : Nat) (src dst weights : Tensor) : Stmt :=
  .seq (.assign "lane" (.thread .inBlockThreadId))
    (.seq (.assign "row" (.thread .blockId))
      (.seq (.assign "acc" (fbits 0)) (core width src dst weights)))

theorem program_body : rmsNorm rows width src dst weights = sequence [
    .call ["g"] "grid.make" [rows, lit 128],
    .parallelFor "g" (body width src dst weights) [⟨"shared", lit 512⟩]] := rfl

/-- Complete derivation of the exact 128-lane RMSNorm thread body. -/
theorem thread_body {source weight target : Nat → Nat → Address}
    (widthBound : width ≤ 1024) (lanes : ctx.1.threadsPerBlock = 128)
    (binding : env "shared" = some (.shared, scratch))
    (sourceRead : ∀ chunk, chunk < (width+127)/128 → chunk * 128 + ctx.2.inBlockThreadId.val < width →
      ∀ i, i < 4 → 0 < globalShares (source chunk i))
    (weightRead : ∀ chunk, chunk < (width+127)/128 → chunk * 128 + ctx.2.inBlockThreadId.val < width →
      ∀ i, i < 4 → 0 < globalShares (weight chunk i))
    (targetWrite : ∀ chunk, chunk < (width+127)/128 → chunk * 128 + ctx.2.inBlockThreadId.val < width →
      ∀ i, i < 4 → globalShares (target chunk i) = scale.denominator)
    (locations : ∀ chunk, chunk < (width+127)/128 → ∀ s, Unchanged locals entry s →
      s "row" = .u64 (BitVec.ofNat 64 ctx.2.blockId.val) →
      s "col" = .u64 (BitVec.ofNat 64 (chunk * 128 + ctx.2.inBlockThreadId.val)) → ∀ i, i < 4 →
        (address src (matrixIndex (v "row") width (v "col")) i).eval env s (some ctx) = some (source chunk i) ∧
        (address weights (v "col") i).eval env s (some ctx) = some (weight chunk i) ∧
        (address dst (matrixIndex (v "row") width (v "col")) i).eval env s (some ctx) = some (target chunk i)) :
    Derives scale (Reduction.table scale scratch) ⟨ctx.2.blockId.val, ctx.2.inBlockThreadId.val⟩ Stdlib.functions env (some ctx)
      (fun s r => s = entry ∧ Held scale scratch ⟨ctx.2.blockId.val, ctx.2.inBlockThreadId.val⟩ 0 Reduction.protocol
        globalShares (2*((width+127)/128)+reserve) s r)
      (body width src dst weights)
      (fun s r => Held scale scratch ⟨ctx.2.blockId.val, ctx.2.inBlockThreadId.val⟩ 2 [] globalShares reserve s r ∧
        Unchanged locals entry s) R := by
  let laneState := entry.update "lane" (.u64 (BitVec.ofNat 64 ctx.2.inBlockThreadId.val))
  let rowState := laneState.update "row" (.u64 (BitVec.ofNat 64 ctx.2.blockId.val))
  let initialized := rowState.update "acc" (.f32 ⟨0⟩)
  have kept : Unchanged locals entry initialized :=
    Unchanged.update (Unchanged.update (Unchanged.update Unchanged.refl (by simp [locals]))
      (by simp [locals])) (by decide)
  apply Derives.seq (Q := fun s r => s = laneState ∧ Held scale scratch ⟨ctx.2.blockId.val, ctx.2.inBlockThreadId.val⟩ 0
    Reduction.protocol globalShares (2*((width+127)/128)+reserve) s r)
  · apply Derives.pre Derives.assign
    rintro s r ⟨rfl, own⟩; exact ⟨_, rfl, rfl, own.state⟩
  · apply Derives.seq (Q := fun s r => s = rowState ∧ Held scale scratch ⟨ctx.2.blockId.val, ctx.2.inBlockThreadId.val⟩ 0
      Reduction.protocol globalShares (2*((width+127)/128)+reserve) s r)
    · apply Derives.pre Derives.assign
      rintro s r ⟨rfl, own⟩; exact ⟨_, rfl, rfl, own.state⟩
    · apply Derives.seq (Q := fun s r => s = initialized ∧ Held scale scratch ⟨ctx.2.blockId.val, ctx.2.inBlockThreadId.val⟩ 0
        Reduction.protocol globalShares (2*((width+127)/128)+reserve) s r)
      · apply Derives.pre Derives.assign
        rintro s r ⟨rfl, own⟩; exact ⟨_, rfl, rfl, own.state⟩
      · have checked := core_derivation (entry := initialized) (reserve := reserve) (R := R) widthBound
          (by simpa [lanes] using ctx.2.inBlockThreadId.isLt) binding
          (by simp [initialized, rowState, laneState]) ⟨⟨0⟩, by simp [initialized]⟩
          sourceRead weightRead targetWrite
          (fun chunk hk s keep col i hi => locations chunk hk s (kept.trans keep (fun _ h => h) (by simp [locals]))
            (by simpa [initialized, rowState] using keep "row" (by decide)) col i hi)
        refine Derives.consequence (fun _ _ h => h) checked ?_ (fun _ _ h => h)
        rintro s r ⟨own, keep⟩
        exact ⟨own, kept.trans keep (fun _ h => h) (by simp [locals])⟩

set_option maxRecDepth 8192 in
theorem fragment : KernelFragment (body width src dst weights) Stdlib.functions := by
  unfold body core sumStep outputStep forLoop reduceSum sequence read write loadWord
  dsimp only [List.map, sequence]
  repeat first
    | exact ⟨Stdlib.u8ToU64, _, rfl, rfl, Stdlib.u8ToU64_contract⟩
    | exact ⟨Stdlib.u64BitsToF32, _, rfl, rfl, Stdlib.u64BitsToF32_contract⟩
    | exact ⟨Stdlib.f32BitsToU64, _, rfl, rfl, Stdlib.f32BitsToU64_contract⟩
    | exact ⟨Stdlib.u64ToU8, _, rfl, rfl, Stdlib.u64ToU8_contract⟩
    | exact ⟨Stdlib.f32Sqrt, _, rfl, rfl, Stdlib.f32Sqrt_contract⟩
    | constructor

theorem certificate
    (widthBound : width ≤ 1024) (lanes : grid.threadsPerBlock = 128)
    (binding : env "shared" = some (.shared, scratch))
    (memory : OwnedMemory) (valid : memory.Valid Stdlib.TiledMatmul.scale)
    (globalShares : ThreadKey → Address → Nat)
    (balanced : ∀ label a, ((Stdlib.TiledMatmul.gridKeys grid).map fun key =>
      globalShares key a + Reduction.shares Stdlib.TiledMatmul.scale scratch label key a).sum = OwnedCell.amount (memory a))
    (source weight target : ThreadKey → Nat → Nat → Address)
    (sourceRead : ∀ (b : Fin grid.blockCount) (tid : Fin grid.threadsPerBlock) chunk,
      chunk < (width+127)/128 → chunk*128+tid.val < width → ∀ i, i < 4 →
        0 < globalShares ⟨b.val, tid.val⟩ (source ⟨b.val, tid.val⟩ chunk i))
    (weightRead : ∀ (b : Fin grid.blockCount) (tid : Fin grid.threadsPerBlock) chunk,
      chunk < (width+127)/128 → chunk*128+tid.val < width → ∀ i, i < 4 →
        0 < globalShares ⟨b.val, tid.val⟩ (weight ⟨b.val, tid.val⟩ chunk i))
    (targetWrite : ∀ (b : Fin grid.blockCount) (tid : Fin grid.threadsPerBlock) chunk,
      chunk < (width+127)/128 → chunk*128+tid.val < width → ∀ i, i < 4 →
        globalShares ⟨b.val, tid.val⟩ (target ⟨b.val, tid.val⟩ chunk i) = Stdlib.TiledMatmul.scale.denominator)
    (locations : ∀ (b : Fin grid.blockCount) (tid : Fin grid.threadsPerBlock) chunk,
      chunk < (width+127)/128 → ∀ s, Unchanged locals caller s →
      s "row" = .u64 (BitVec.ofNat 64 b.val) →
      s "col" = .u64 (BitVec.ofNat 64 (chunk*128+tid.val)) → ∀ i, i < 4 →
        (address src (matrixIndex (v "row") width (v "col")) i).eval env s (some ⟨grid, ⟨b, tid⟩⟩) = some (source ⟨b.val, tid.val⟩ chunk i) ∧
        (address weights (v "col") i).eval env s (some ⟨grid, ⟨b, tid⟩⟩) = some (weight ⟨b.val, tid.val⟩ chunk i) ∧
        (address dst (matrixIndex (v "row") width (v "col")) i).eval env s (some ⟨grid, ⟨b, tid⟩⟩) = some (target ⟨b.val, tid.val⟩ chunk i)) :
    Nonempty (KernelCertificate Stdlib.TiledMatmul.scale Stdlib.functions env grid (body width src dst weights) caller
      ⟨memory, grid.blockCount * grid.threadsPerBlock * (2*((width+127)/128)), TokenMap.empty, TokenMap.empty⟩
      (fun s r => s = caller ∧ r.TokenFree ∧
        OwnedMemory.HasShares (fun a => OwnedCell.amount (memory a)) r.memory)) := by
  apply CooperativeLaunch.certificate lanes memory valid globalShares _ balanced fragment
  intro b tid
  have checked := thread_body (ctx := ⟨grid, ⟨b, tid⟩⟩) (entry := caller)
    (reserve := 0) (R := fun _ _ => False) widthBound lanes binding
    (sourceRead b tid) (weightRead b tid) (targetWrite b tid) (locations b tid)
  exact Derives.consequence (by intro s r h; simpa only [Nat.add_zero] using h)
    checked (fun _ _ h => h.1) (fun _ _ h => h)

end Norm
end CatenaLean.Models.Qwen3.Proofs
