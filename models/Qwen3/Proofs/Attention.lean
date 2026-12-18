import Qwen3.Proofs.Cooperative
import Qwen3.Proofs.VaryingLaunch

namespace CatenaLean.Models.Qwen3.Proofs
namespace Attention
open Cooperative
variable {scratch : MemRef} {protocol : Protocol}

structure Running (s : State) : Prop where
  query : ∃ value, s "queryValue" = .f32 value
  scale : ∃ value, s "scale" = .f32 value
  maximum : ∃ value, s "maximum" = .f32 value
  denominator : ∃ value, s "denominator" = .f32 value
  accumulator : ∃ value, s "outputAcc" = .f32 value

theorem Running.keep (running : Running entry) (keep : Unchanged names entry s)
    (apart : ∀ x, x ∈ (["queryValue", "scale", "maximum", "denominator", "outputAcc"] : List Var) → x ∉ names) :
    Running s := by
  refine ⟨?_, ?_, ?_, ?_, ?_⟩
  · rw [keep "queryValue" (apart _ (by decide))]; exact running.query
  · rw [keep "scale" (apart _ (by decide))]; exact running.scale
  · rw [keep "maximum" (apart _ (by decide))]; exact running.maximum
  · rw [keep "denominator" (apart _ (by decide))]; exact running.denominator
  · rw [keep "outputAcc" (apart _ (by decide))]; exact running.accumulator

def stepLocals : List Var := ["keyValue", "reduceA", "reduceB", "bits", "byte", "temp", "score",
  "nextMaximum", "alpha", "probability", "denominator", "value", "outputAcc", "maximum"]

def keyIndex : AExpr := matrixIndex (v "keyPos") kvSize
  (.add (.mul (v "kvHead") (lit headDim)) (v "lane"))

def update (src : Tensor) : Stmt := sequence [
  .assign "score" (.div (v "score") (v "scale")),
  .call ["nextMaximum"] "f32.max" [v "maximum", v "score"],
  .call ["alpha"] "f32.exp" [.sub (v "maximum") (v "nextMaximum")],
  .call ["probability"] "f32.exp" [.sub (v "score") (v "nextMaximum")],
  .assign "denominator" (.add (.mul (v "alpha") (v "denominator")) (v "probability")),
  read "value" src keyIndex,
  .assign "outputAcc" (.add (.mul (v "alpha") (v "outputAcc")) (.mul (v "probability") (v "value"))),
  .assign "maximum" (v "nextMaximum")]

/-- Online softmax updates keep their floating-point state well typed and retain
the global and shared ownership needed by the next causal iteration. -/
theorem update_derivation {addresses : Nat → Address}
    (running : Running entry) (scoreEq : entry "score" = .f32 score)
    (readable : ∀ i, i < 4 → 0 < globalShares (addresses i))
    (locations : ∀ s, Unchanged stepLocals entry s → ∀ i, i < 4 →
      (address src keyIndex i).eval env s ctx = some (addresses i)) :
    Derives scale (Reduction.table scale scratch) key Stdlib.functions env ctx
      (fun s r => s = entry ∧ Held scale scratch key 0 protocol globalShares credits s r)
      (update src)
      (fun s r => Running s ∧ Held scale scratch key 0 protocol globalShares credits s r ∧
        Unchanged stepLocals entry s) R := by
  obtain ⟨query, queryEq⟩ := running.query
  obtain ⟨factor, factorEq⟩ := running.scale
  obtain ⟨maximum, maximumEq⟩ := running.maximum
  obtain ⟨denominator, denominatorEq⟩ := running.denominator
  obtain ⟨accumulator, accumulatorEq⟩ := running.accumulator
  let scoreValue := score.map₂ (· / ·) factor
  let scoreState := entry.update "score" (.f32 scoreValue)
  have kept : Unchanged stepLocals entry scoreState := Unchanged.update Unchanged.refl (by decide)
  apply Derives.seq (Q := fun s r => s = scoreState ∧ Held scale scratch key 0 protocol globalShares credits s r)
  · apply Derives.pre Derives.assign
    rintro s r ⟨rfl, own⟩
    refine ⟨.f32 scoreValue, ?_, rfl, own.state⟩
    simp [scoreValue, v, AExpr.eval, scoreEq, factorEq, Value.localValue, Value.arithmetic, ArithmeticOp.evalF32]
  · apply Derives.pointwise
    rintro s r ⟨rfl, own⟩
    apply Derives.seq (max_float own.valid (a := maximum) (b := scoreValue)
      (by simp [v, AExpr.eval, scoreState, maximumEq, Value.localValue])
      (by simp [v, AExpr.eval, scoreState, Value.localValue]))
    apply Derives.pointwise
    rintro s' r' ⟨⟨nextMaximum, nextEq⟩, keepNext, resourceEq⟩
    subst r'
    have keptNext : Unchanged stepLocals entry s' := kept.trans keepNext (fun _ h => h) (by decide)
    have maxEq : s' "maximum" = .f32 maximum := by simpa [scoreState, maximumEq] using keepNext "maximum" (by decide)
    apply Derives.seq (exp_float own.valid (value := maximum.map₂ (· - ·) nextMaximum)
      (by simp [v, AExpr.eval, maxEq, nextEq, Value.localValue, Value.arithmetic, ArithmeticOp.evalF32]))
    apply Derives.pointwise
    rintro s'' r' ⟨⟨alpha, alphaEq⟩, keepAlpha, resourceEq⟩
    subst r'
    have keptAlpha : Unchanged stepLocals entry s'' := keptNext.trans keepAlpha (fun _ h => h) (by decide)
    have nextEq' := (keepAlpha "nextMaximum" (by decide)).trans nextEq
    have scoreEq' : s'' "score" = .f32 scoreValue := by
      simpa [scoreState] using (keepAlpha "score" (by decide)).trans (keepNext "score" (by decide))
    apply Derives.seq (exp_float own.valid (value := scoreValue.map₂ (· - ·) nextMaximum)
      (by simp [v, AExpr.eval, scoreEq', nextEq', Value.localValue, Value.arithmetic, ArithmeticOp.evalF32]))
    apply Derives.pointwise
    rintro s''' r' ⟨⟨probability, probabilityEq⟩, keepProbability, resourceEq⟩
    subst r'
    have keptProbability : Unchanged stepLocals entry s''' := keptAlpha.trans keepProbability (fun _ h => h) (by decide)
    have alphaEq' := (keepProbability "alpha" (by decide)).trans alphaEq
    have denominatorEq' : s''' "denominator" = .f32 denominator := by
      simpa [scoreState, denominatorEq] using (keepProbability "denominator" (by decide)).trans
        ((keepAlpha "denominator" (by decide)).trans (keepNext "denominator" (by decide)))
    let denomValue := (alpha.map₂ (· * ·) denominator).map₂ (· + ·) probability
    let denomState := s'''.update "denominator" (.f32 denomValue)
    have keptDenom : Unchanged stepLocals entry denomState := Unchanged.update keptProbability (by decide)
    apply Derives.seq (Q := fun s r' => s = denomState ∧ r' = r)
    · apply Derives.pre Derives.assign
      rintro s r' ⟨rfl, rfl⟩
      refine ⟨.f32 denomValue, ?_, rfl, rfl⟩
      simp [denomValue, v, AExpr.eval, alphaEq', denominatorEq', probabilityEq, Value.localValue, Value.arithmetic, ArithmeticOp.evalF32]
    · apply Derives.seq (Q := fun s r' => (∃ value, s "value" = .f32 value) ∧
        Unchanged ["value", "bits", "byte", "temp"] denomState s ∧ Held scale scratch key 0 protocol globalShares credits s r')
      · apply (read_global readable (fun s keep i hi => locations s (keptDenom.trans keep (fun _ h => h) (by decide)) i hi)).pre
        rintro s r' ⟨rfl, rfl⟩; exact ⟨rfl, own.state⟩
      · apply Derives.pointwise
        rintro s₄ r₄ ⟨⟨value, valueEq⟩, keepValue, ownValue⟩
        have keptValue : Unchanged stepLocals entry s₄ := keptDenom.trans keepValue (fun _ h => h) (by decide)
        have alphaEq'' : s₄ "alpha" = .f32 alpha := by simpa [denomState, alphaEq'] using keepValue "alpha" (by decide)
        have probabilityEq' : s₄ "probability" = .f32 probability := by simpa [denomState, probabilityEq] using keepValue "probability" (by decide)
        have accumulatorEq' : s₄ "outputAcc" = .f32 accumulator := by
          have h := (keepValue "outputAcc" (by decide)).trans (show denomState "outputAcc" = s''' "outputAcc" by simp [denomState])
          simpa [scoreState, accumulatorEq] using h.trans ((keepProbability "outputAcc" (by decide)).trans
            ((keepAlpha "outputAcc" (by decide)).trans (keepNext "outputAcc" (by decide))))
        have nextEq'' : s₄ "nextMaximum" = .f32 nextMaximum := by
          simpa [denomState] using (keepValue "nextMaximum" (by decide)).trans
            ((keepProbability "nextMaximum" (by decide)).trans nextEq')
        let accValue := (alpha.map₂ (· * ·) accumulator).map₂ (· + ·) (probability.map₂ (· * ·) value)
        let accState := s₄.update "outputAcc" (.f32 accValue)
        apply Derives.seq (Q := fun s r => s = accState ∧ Held scale scratch key 0 protocol globalShares credits s r)
        · apply Derives.pre Derives.assign
          rintro s r ⟨rfl, rfl⟩
          refine ⟨.f32 accValue, ?_, rfl, ownValue.state⟩
          simp [accValue, v, AExpr.eval, alphaEq'', accumulatorEq', probabilityEq', valueEq,
            Value.localValue, Value.arithmetic, ArithmeticOp.evalF32]
        · apply Derives.seq (Q := fun s r => Running s ∧ Held scale scratch key 0 protocol globalShares credits s r ∧ Unchanged stepLocals entry s)
          · apply Derives.pre Derives.assign
            rintro s r ⟨rfl, held⟩
            have finalKeep : Unchanged stepLocals entry (accState.update "maximum" (.f32 nextMaximum)) :=
              Unchanged.update (Unchanged.update keptValue (by decide)) (by decide)
            refine ⟨.f32 nextMaximum, ?_, ?_, held.state, finalKeep⟩
            · simp [v, AExpr.eval, accState, nextEq'', Value.localValue]
            · refine ⟨⟨query, (finalKeep "queryValue" (by decide)).trans queryEq⟩,
                ⟨factor, (finalKeep "scale" (by decide)).trans factorEq⟩,
                ⟨nextMaximum, by simp⟩, ⟨denomValue, ?_⟩, ⟨accValue, by simp [accState]⟩⟩
              simpa [accState, denomState] using keepValue "denominator" (by decide)
          · exact Derives.skip

def cycle : Protocol := Reduction.protocol ++ [2]

def keyStep (l : Layout AExpr) : Stmt :=
  .seq (read "keyValue" (Qwen3.scratch l.key) keyIndex)
  (.seq (write (tensor "shared") (v "lane") (.mul (v "queryValue") (v "keyValue")))
  (.seq reduceSum (.seq (read "score" (tensor "shared") (lit 0))
  (.seq (.barrier 2) (update (Qwen3.scratch l.value))))))

theorem key_step {keyAddresses valueAddresses : Nat → Address}
    (binding : env "shared" = some (.shared, scratch))
    (laneEq : entry "lane" = .u64 (BitVec.ofNat 64 lane)) (laneBound : lane < 128)
    (running : Running entry)
    (keyRead : ∀ i, i < 4 → 0 < globalShares (keyAddresses i))
    (valueRead : ∀ i, i < 4 → 0 < globalShares (valueAddresses i))
    (locations : ∀ s, Unchanged stepLocals entry s → ∀ i, i < 4 →
      (address (Qwen3.scratch l.key) keyIndex i).eval env s (some ctx) = some (keyAddresses i) ∧
      (address (Qwen3.scratch l.value) keyIndex i).eval env s (some ctx) = some (valueAddresses i)) :
    Derives scale (Reduction.table scale scratch) ⟨ctx.2.blockId.val, lane⟩ Stdlib.functions env (some ctx)
      (fun s r => s = entry ∧ Held scale scratch ⟨ctx.2.blockId.val, lane⟩ 0 (cycle++rest) globalShares credits s r)
      (keyStep l)
      (fun s r => Running s ∧ Held scale scratch ⟨ctx.2.blockId.val, lane⟩ 0 rest globalShares credits s r ∧
        Unchanged stepLocals entry s) R := by
  apply Derives.seq (read_global (out := "keyValue") keyRead
    (fun s keep i hi => (locations s (keep.weaken (by decide)) i hi).1))
  apply Derives.pointwise
  rintro s r ⟨⟨keyValue, keyEq⟩, keepKey, own⟩
  have keptKey : Unchanged stepLocals entry s := keepKey.weaken (by decide)
  have runningKey : Running s := running.keep keepKey (by decide)
  obtain ⟨queryValue, queryEq⟩ := runningKey.query
  apply (Cooperative.sum_word_then (rest := 2::rest) (credits := credits) binding
    ((keepKey "lane" (by decide)).trans laneEq) laneBound
    (value := queryValue.map₂ (· * ·) keyValue)
    (by simp [v, AExpr.eval, queryEq, keyEq, Value.localValue, Value.arithmetic, ArithmeticOp.evalF32]) ?_).pre
  · rintro s' r' ⟨rfl, rfl⟩
    exact ⟨rfl, by simpa [cycle, List.append_assoc] using own⟩
  · apply Derives.pointwise
    rintro s' r' ⟨⟨score, scoreEq⟩, own', keepReduction⟩
    have keptReduction : Unchanged stepLocals entry s' := keptKey.trans keepReduction (fun _ h => h) (by decide)
    have runningReduction := runningKey.keep keepReduction (by decide)
    apply Derives.seq (Q := fun s r => Held scale scratch ⟨ctx.2.blockId.val, lane⟩ 0 rest globalShares credits s r ∧ s = s')
    · apply (Cooperative.barrier (label := 2) (B := fun s => s = s')).pre
      rintro s'' r'' ⟨rfl, rfl⟩; exact ⟨own', rfl⟩
    · apply Derives.pointwise
      rintro s'' r'' ⟨own'', rfl⟩
      have checked := update_derivation (scratch := scratch) (scale := scale) (key := ⟨ctx.2.blockId.val, lane⟩)
        (protocol := rest) (credits := credits) (R := R) runningReduction scoreEq valueRead
        (fun s keep i hi => (locations s (keptReduction.trans keep (fun _ h => h) (fun _ h => h)) i hi).2)
      refine Derives.consequence ?_ checked ?_ (fun _ _ h => h)
      · rintro s''' r''' ⟨rfl, rfl⟩; exact ⟨rfl, own''⟩
      · rintro s''' r''' ⟨running', held, keep⟩
        exact ⟨running', held, keptReduction.trans keep (fun _ h => h) (fun _ h => h)⟩

def cycles : Nat → Protocol
  | 0 => []
  | k+1 => cycle ++ cycles k

def loopLocals : List Var := "keyPos" :: stepLocals

/-- Every causal iteration consumes the same block-uniform reduction cycle.
The number of cycles is the query position plus one. -/
theorem key_loop {keyAddresses valueAddresses : Nat → Nat → Address}
    (binding : env "shared" = some (.shared, scratch))
    (rowEq : entry "row" = .u64 (BitVec.ofNat 64 row)) (rowBound : row+1 < 2^64)
    (laneEq : entry "lane" = .u64 (BitVec.ofNat 64 lane)) (laneBound : lane < 128)
    (running : Running entry)
    (keyRead : ∀ k, k < row+1 → ∀ i, i < 4 → 0 < globalShares (keyAddresses k i))
    (valueRead : ∀ k, k < row+1 → ∀ i, i < 4 → 0 < globalShares (valueAddresses k i))
    (locations : ∀ k, k < row+1 → ∀ s, Unchanged loopLocals entry s →
      s "keyPos" = .u64 (BitVec.ofNat 64 k) → ∀ i, i < 4 →
      (address (Qwen3.scratch l.key) keyIndex i).eval env s (some ctx) = some (keyAddresses k i) ∧
      (address (Qwen3.scratch l.value) keyIndex i).eval env s (some ctx) = some (valueAddresses k i)) :
    Derives scale (Reduction.table scale scratch) ⟨ctx.2.blockId.val, lane⟩ Stdlib.functions env (some ctx)
      (fun s r => s = entry ∧ Held scale scratch ⟨ctx.2.blockId.val, lane⟩ 0 (cycles (row+1)) globalShares (row+1+reserve) s r)
      (forLoop "keyPos" (.add (v "row") (lit 1)) (keyStep l))
      (fun s r => Running s ∧ Held scale scratch ⟨ctx.2.blockId.val, lane⟩ 0 [] globalShares reserve s r ∧
        Unchanged loopLocals entry s) R := by
  let count := row+1
  let I (k : Nat) : Assertion := fun s r =>
    s "keyPos" = .u64 (BitVec.ofNat 64 k) ∧ Running s ∧ Unchanged loopLocals entry s ∧
    Held scale scratch ⟨ctx.2.blockId.val, lane⟩ 0 (cycles (count-k)) globalShares (count-k+reserve) s r
  let P (k : Nat) : Assertion := fun s r =>
    s "keyPos" = .u64 (BitVec.ofNat 64 k) ∧ Running s ∧ Unchanged loopLocals entry s ∧
    Held scale scratch ⟨ctx.2.blockId.val, lane⟩ 0 (cycles (count-k)) globalShares (count-k+reserve-1) s r
  have loop := counted_loop (x := "keyPos") (bound := .add (v "row") (lit 1)) (body := keyStep l)
    (scale := scale) (table := Reduction.table scale scratch) (thread := ⟨ctx.2.blockId.val, lane⟩)
    (env := env) (ctx := some ctx) (R := R) rowBound I P
    (fun _ _ _ _ h => h.1)
    (fun k s r _ h => by
      have rowEq' := (h.2.2.1 "row" (by decide)).trans rowEq
      simp [v, lit, AExpr.eval, rowEq', Value.localValue, Value.arithmetic, ArithmeticOp.evalUInt, BitVec.ofNat_add])
    (fun _ _ _ _ h => h.2.2.2.valid)
    (fun k s r hk h => by rw [h.2.2.2.credits_eq]; omega)
    (fun _ _ _ _ h => ⟨h.1, h.2.1, h.2.2.1, h.2.2.2.spend⟩)
    (fun k hk => by
      apply Derives.pointwise
      rintro s r ⟨counter, running', keep, own⟩
      have remaining : count-k = (count-(k+1))+1 := by omega
      have checked := key_step (scale := scale) (rest := cycles (count-(k+1))) (credits := count-k+reserve-1) (R := R) binding
        ((keep "lane" (by decide)).trans laneEq) laneBound running' (keyRead k hk) (valueRead k hk)
        (fun s' kept i hi => locations k hk s' (keep.trans kept (fun _ h => h) (by simp [loopLocals]))
          ((kept "keyPos" (by decide)).trans counter) i hi)
      refine Derives.consequence ?_ checked ?_ (fun _ _ h => h)
      · rintro s' r' ⟨rfl, rfl⟩
        exact ⟨rfl, by simpa only [remaining, cycles] using own⟩
      · rintro s' r' ⟨running'', own', kept⟩
        refine ⟨(kept "keyPos" (by decide)).trans counter, by simp, ?_, ?_, ?_⟩
        · exact running''.keep (Unchanged.update Unchanged.refl (scratch := ["keyPos"]) (by simp)) (by decide)
        · exact Unchanged.update (keep.trans kept (fun _ h => h) (by simp [loopLocals])) (by simp [loopLocals])
        · have budget : count-k+reserve-1 = count-(k+1)+reserve := by omega
          rw [budget] at own'
          exact own'.state)
  refine Derives.consequence ?_ loop ?_ (fun _ _ h => h)
  · rintro s r ⟨rfl, own⟩
    exact ⟨by simp, running.keep (Unchanged.update Unchanged.refl (scratch := ["keyPos"]) (by simp)) (by decide),
      Unchanged.update Unchanged.refl (by simp [loopLocals]), by simpa [count] using own.state⟩
  · rintro s r ⟨_, running', keep, own⟩
    exact ⟨running', by simpa [cycles, count] using own, keep⟩

def queryIndex : AExpr := matrixIndex (v "row") querySize
  (.add (.mul (v "head") (lit headDim)) (v "lane"))

def core (l : Layout AExpr) : Stmt := sequence [
  forLoop "keyPos" (.add (v "row") (lit 1)) (keyStep l),
  write (Qwen3.scratch l.attended) queryIndex (.div (v "outputAcc") (v "denominator"))]

theorem core_derivation {keyAddresses valueAddresses : Nat → Nat → Address} {target : Nat → Address}
    (binding : env "shared" = some (.shared, scratch))
    (rowEq : entry "row" = .u64 (BitVec.ofNat 64 row)) (rowBound : row+1 < 2^64)
    (laneEq : entry "lane" = .u64 (BitVec.ofNat 64 lane)) (laneBound : lane < 128)
    (running : Running entry)
    (keyRead : ∀ k, k < row+1 → ∀ i, i < 4 → 0 < globalShares (keyAddresses k i))
    (valueRead : ∀ k, k < row+1 → ∀ i, i < 4 → 0 < globalShares (valueAddresses k i))
    (targetWrite : ∀ i, i < 4 → globalShares (target i) = scale.denominator)
    (locations : ∀ k, k < row+1 → ∀ s, Unchanged loopLocals entry s →
      s "keyPos" = .u64 (BitVec.ofNat 64 k) → ∀ i, i < 4 →
      (address (Qwen3.scratch l.key) keyIndex i).eval env s (some ctx) = some (keyAddresses k i) ∧
      (address (Qwen3.scratch l.value) keyIndex i).eval env s (some ctx) = some (valueAddresses k i))
    (targetLocation : ∀ s, Unchanged loopLocals entry s → ∀ i, i < 4 →
      (address (Qwen3.scratch l.attended) queryIndex i).eval env s (some ctx) = some (target i)) :
    Derives scale (Reduction.table scale scratch) ⟨ctx.2.blockId.val, lane⟩ Stdlib.functions env (some ctx)
      (fun s r => s = entry ∧ Held scale scratch ⟨ctx.2.blockId.val, lane⟩ 0 (cycles (row+1)) globalShares (row+1+reserve) s r)
      (core l)
      (fun s r => Held scale scratch ⟨ctx.2.blockId.val, lane⟩ 0 [] globalShares reserve s r ∧ Unchanged loopLocals entry s) R := by
  apply Derives.seq (key_loop binding rowEq rowBound laneEq laneBound running keyRead valueRead locations)
  apply Derives.pointwise
  rintro s r ⟨running', own, keep⟩
  obtain ⟨acc, accEq⟩ := running'.accumulator
  obtain ⟨denom, denomEq⟩ := running'.denominator
  apply Derives.seq (Q := fun s r => Held scale scratch ⟨ctx.2.blockId.val, lane⟩ 0 [] globalShares reserve s r ∧ Unchanged loopLocals entry s)
  · have checked := write_global (scratch := scratch) (key := ⟨ctx.2.blockId.val, lane⟩)
      (label := 0) (protocol := []) (credits := reserve) (R := R)
      (expression := .div (v "outputAcc") (v "denominator")) (value := acc.map₂ (· / ·) denom)
      (by simp [v, AExpr.eval, accEq, denomEq, Value.localValue, Value.arithmetic, ArithmeticOp.evalF32])
      targetWrite (fun s' kept i hi => targetLocation s' (keep.trans kept (fun _ h => h) (by decide)) i hi)
    refine Derives.consequence ?_ checked ?_ (fun _ _ h => h)
    · rintro s' r' ⟨rfl, rfl⟩; exact ⟨rfl, own⟩
    · rintro s' r' ⟨kept, held⟩; exact ⟨held, keep.trans kept (fun _ h => h) (by decide)⟩
  · exact Derives.skip

def Coordinates (ctx : ThreadContext) (s : State) : Prop :=
  s "lane" = .u64 (BitVec.ofNat 64 ctx.2.inBlockThreadId.val) ∧
  s "row" = .u64 (BitVec.ofNat 64 (ctx.2.blockId.val/16)) ∧
  s "head" = .u64 (BitVec.ofNat 64 (ctx.2.blockId.val%16)) ∧
  s "kvHead" = .u64 (BitVec.ofNat 64 ((ctx.2.blockId.val%16)/2))

theorem Coordinates.keep (coords : Coordinates ctx entry) (keep : Unchanged names entry s)
    (apart : ∀ x, x ∈ (["lane", "row", "head", "kvHead"] : List Var) → x ∉ names) : Coordinates ctx s := by
  refine ⟨?_, ?_, ?_, ?_⟩
  · exact (keep "lane" (apart _ (by decide))).trans coords.1
  · exact (keep "row" (apart _ (by decide))).trans coords.2.1
  · exact (keep "head" (apart _ (by decide))).trans coords.2.2.1
  · exact (keep "kvHead" (apart _ (by decide))).trans coords.2.2.2

def locals : List Var := ["lane", "row", "head", "kvHead", "queryValue", "scale"] ++ loopLocals

def body (l : Layout AExpr) : Stmt :=
  .seq (.assign "lane" (.thread .inBlockThreadId))
  (.seq (.assign "row" (.div (.thread .blockId) (lit 16)))
  (.seq (.assign "head" (.mod (.thread .blockId) (lit 16)))
  (.seq (.assign "kvHead" (.div (v "head") (lit 2)))
  (.seq (read "queryValue" (Qwen3.scratch l.query) queryIndex)
  (.seq (.call ["scale"] "f32.sqrt" [fnat headDim])
  (.seq (.assign "maximum" (fbits 0xff800000))
  (.seq (.assign "denominator" (fbits 0))
  (.seq (.assign "outputAcc" (fbits 0)) (core l)))))))))

theorem program_body : attention n l = sequence [
    .call ["g"] "grid.make" [.mul n (lit queryHeads), lit headDim],
    .parallelFor "g" (body l) [⟨"shared", lit 512⟩]] := rfl

theorem thread_body {keyAddresses valueAddresses : Nat → Nat → Address} {query target : Nat → Address}
    (binding : env "shared" = some (.shared, scratch))
    (lanes : ctx.1.threadsPerBlock = 128) (blockBound : ctx.2.blockId.val < 2^64)
    (queryRead : ∀ i, i < 4 → 0 < globalShares (query i))
    (keyRead : ∀ k, k < ctx.2.blockId.val/16+1 → ∀ i, i < 4 → 0 < globalShares (keyAddresses k i))
    (valueRead : ∀ k, k < ctx.2.blockId.val/16+1 → ∀ i, i < 4 → 0 < globalShares (valueAddresses k i))
    (targetWrite : ∀ i, i < 4 → globalShares (target i) = scale.denominator)
    (queryLocations : ∀ s, Unchanged locals caller s → Coordinates ctx s → ∀ i, i < 4 →
      (address (Qwen3.scratch l.query) queryIndex i).eval env s (some ctx) = some (query i) ∧
      (address (Qwen3.scratch l.attended) queryIndex i).eval env s (some ctx) = some (target i))
    (keyLocations : ∀ k, k < ctx.2.blockId.val/16+1 → ∀ s, Unchanged locals caller s → Coordinates ctx s →
      s "keyPos" = .u64 (BitVec.ofNat 64 k) → ∀ i, i < 4 →
      (address (Qwen3.scratch l.key) keyIndex i).eval env s (some ctx) = some (keyAddresses k i) ∧
      (address (Qwen3.scratch l.value) keyIndex i).eval env s (some ctx) = some (valueAddresses k i)) :
    Derives scale (Reduction.table scale scratch) ⟨ctx.2.blockId.val, ctx.2.inBlockThreadId.val⟩ Stdlib.functions env (some ctx)
      (fun s r => s = caller ∧ Held scale scratch ⟨ctx.2.blockId.val, ctx.2.inBlockThreadId.val⟩ 0
        (cycles (ctx.2.blockId.val/16+1)) globalShares (ctx.2.blockId.val/16+1+reserve) s r)
      (body l)
      (fun s r => Held scale scratch ⟨ctx.2.blockId.val, ctx.2.inBlockThreadId.val⟩ 0 [] globalShares reserve s r ∧
        Unchanged locals caller s) R := by
  let laneState := caller.update "lane" (.u64 (BitVec.ofNat 64 ctx.2.inBlockThreadId.val))
  let rowState := laneState.update "row" (.u64 (BitVec.ofNat 64 (ctx.2.blockId.val/16)))
  let headState := rowState.update "head" (.u64 (BitVec.ofNat 64 (ctx.2.blockId.val%16)))
  let coordsState := headState.update "kvHead" (.u64 (BitVec.ofNat 64 ((ctx.2.blockId.val%16)/2)))
  let own := Held scale scratch ⟨ctx.2.blockId.val, ctx.2.inBlockThreadId.val⟩ 0
    (cycles (ctx.2.blockId.val/16+1)) globalShares (ctx.2.blockId.val/16+1+reserve)
  have kept : Unchanged locals caller coordsState :=
    Unchanged.update (Unchanged.update (Unchanged.update (Unchanged.update Unchanged.refl (by decide))
      (by decide)) (by decide)) (by decide)
  have coordinates : Coordinates ctx coordsState := by simp [Coordinates, coordsState, headState, rowState, laneState]
  apply Derives.seq (Q := fun s r => s = laneState ∧ own s r)
  · apply Derives.pre Derives.assign
    rintro s r ⟨rfl, h⟩; exact ⟨_, rfl, rfl, h.state⟩
  · apply Derives.seq (Q := fun s r => s = rowState ∧ own s r)
    · apply Derives.pre Derives.assign
      rintro s r ⟨rfl, h⟩
      refine ⟨.u64 (BitVec.ofNat 64 (ctx.2.blockId.val/16)), ?_, rfl, h.state⟩
      simp [lit, AExpr.eval, ThreadContext.get, Value.arithmetic, ArithmeticOp.evalUInt, BitVec.udiv_def, Nat.mod_eq_of_lt blockBound]
    · apply Derives.seq (Q := fun s r => s = headState ∧ own s r)
      · apply Derives.pre Derives.assign
        rintro s r ⟨rfl, h⟩
        refine ⟨.u64 (BitVec.ofNat 64 (ctx.2.blockId.val%16)), ?_, rfl, h.state⟩
        simp [lit, AExpr.eval, ThreadContext.get, Value.arithmetic, ArithmeticOp.evalUInt, BitVec.umod_def, Nat.mod_eq_of_lt blockBound]
      · apply Derives.seq (Q := fun s r => s = coordsState ∧ own s r)
        · apply Derives.pre Derives.assign
          rintro s r ⟨rfl, h⟩
          refine ⟨.u64 (BitVec.ofNat 64 ((ctx.2.blockId.val%16)/2)), ?_, rfl, h.state⟩
          simp [v, lit, AExpr.eval, headState, Value.localValue, Value.arithmetic, ArithmeticOp.evalUInt,
            BitVec.udiv_def, Nat.mod_eq_of_lt (show ctx.2.blockId.val%16 < 2^64 by omega)]
        · apply Derives.seq (Q := fun s r => (∃ value, s "queryValue" = .f32 value) ∧
            Unchanged ["queryValue", "bits", "byte", "temp"] coordsState s ∧ own s r)
          · exact read_global queryRead (fun s keep i hi => (queryLocations s
              (kept.trans keep (fun _ h => h) (by decide)) (coordinates.keep keep (by decide)) i hi).1)
          · apply Derives.pointwise
            rintro s r ⟨⟨queryValue, queryEq⟩, keepQuery, held⟩
            have keptQuery : Unchanged locals caller s := kept.trans keepQuery (fun _ h => h) (by decide)
            have coordsQuery := coordinates.keep keepQuery (by decide)
            apply Derives.seq (sqrt_float held.valid (value := ⟨BitVec.ofNat 32 (UInt64.ofNat headDim).toFloat32.toBits.toNat⟩) rfl)
            apply Derives.pointwise
            rintro s' r' ⟨⟨factor, factorEq⟩, keepFactor, rEq⟩
            subst r'
            have keptFactor : Unchanged locals caller s' := keptQuery.trans keepFactor (fun _ h => h) (by decide)
            have coordsFactor := coordsQuery.keep keepFactor (by decide)
            let maxState := s'.update "maximum" (.f32 ⟨BitVec.ofNat 32 0xff800000⟩)
            let denomState := maxState.update "denominator" (.f32 ⟨0⟩)
            let initialized := denomState.update "outputAcc" (.f32 ⟨0⟩)
            have initialKeep : Unchanged locals caller initialized :=
              Unchanged.update (Unchanged.update (Unchanged.update keptFactor (by decide)) (by decide)) (by decide)
            have initChanges : Unchanged ["maximum", "denominator", "outputAcc"] s' initialized :=
              Unchanged.update (Unchanged.update (Unchanged.update Unchanged.refl (by decide)) (by decide)) (by decide)
            have coordsInit := coordsFactor.keep initChanges (by decide)
            have running : Running initialized := by
              refine ⟨⟨queryValue, ?_⟩, ⟨factor, ?_⟩, ⟨⟨BitVec.ofNat 32 0xff800000⟩, ?_⟩, ⟨⟨0⟩, ?_⟩, ⟨⟨0⟩, ?_⟩⟩
              · exact (initChanges "queryValue" (by decide)).trans ((keepFactor "queryValue" (by decide)).trans queryEq)
              · exact (initChanges "scale" (by decide)).trans factorEq
              · simp [initialized, denomState, maxState]
              · simp [initialized, denomState]
              · simp [initialized]
            apply Derives.seq (Q := fun s r => s = maxState ∧ own s r)
            · apply Derives.pre Derives.assign
              rintro s r' ⟨rfl, rfl⟩; exact ⟨_, rfl, rfl, held.state⟩
            · apply Derives.seq (Q := fun s r => s = denomState ∧ own s r)
              · apply Derives.pre Derives.assign
                rintro s r' ⟨rfl, h⟩; exact ⟨_, rfl, rfl, h.state⟩
              · apply Derives.seq (Q := fun s r => s = initialized ∧ own s r)
                · apply Derives.pre Derives.assign
                  rintro s r' ⟨rfl, h⟩; exact ⟨_, rfl, rfl, h.state⟩
                · have checked := core_derivation (reserve := reserve) (R := R) binding coordsInit.2.1
                    (by omega) coordsInit.1 (by simpa [lanes] using ctx.2.inBlockThreadId.isLt)
                    running keyRead valueRead targetWrite
                    (fun k hk s keep => keyLocations k hk s (initialKeep.trans keep (fun _ h => h) (by decide))
                      (coordsInit.keep keep (by decide)))
                    (fun s keep i hi => (queryLocations s (initialKeep.trans keep (fun _ h => h) (by decide))
                      (coordsInit.keep keep (by decide)) i hi).2)
                  refine Derives.consequence (fun _ _ h => h) checked ?_ (fun _ _ h => h)
                  rintro s r ⟨h, keep⟩
                  exact ⟨h, initialKeep.trans keep (fun _ h => h) (by decide)⟩

set_option maxRecDepth 8192 in
theorem fragment : KernelFragment (body l) Stdlib.functions := by
  unfold body core keyStep update forLoop reduceSum sequence read write loadWord
  dsimp only [List.map, sequence]
  repeat first
    | exact ⟨Stdlib.u8ToU64, _, rfl, rfl, Stdlib.u8ToU64_contract⟩
    | exact ⟨Stdlib.u64BitsToF32, _, rfl, rfl, Stdlib.u64BitsToF32_contract⟩
    | exact ⟨Stdlib.f32BitsToU64, _, rfl, rfl, Stdlib.f32BitsToU64_contract⟩
    | exact ⟨Stdlib.u64ToU8, _, rfl, rfl, Stdlib.u64ToU8_contract⟩
    | exact ⟨Stdlib.f32Sqrt, _, rfl, rfl, Stdlib.f32Sqrt_contract⟩
    | exact ⟨Stdlib.f32Max, _, rfl, rfl, Stdlib.f32Max_contract⟩
    | exact ⟨Stdlib.f32Exp, _, rfl, rfl, Stdlib.f32Exp_contract⟩
    | constructor

theorem certificate
    (gridBound : grid.Bounded) (lanes : grid.threadsPerBlock = 128)
    (binding : env "shared" = some (.shared, scratch))
    (memory : OwnedMemory) (valid : memory.Valid Stdlib.TiledMatmul.scale)
    (globalShares : ThreadKey → Address → Nat) (budget : Nat)
    (budgetBound : ∀ b, b < grid.blockCount → b/16+1 ≤ budget)
    (balanced : ∀ label a, ((Stdlib.TiledMatmul.gridKeys grid).map fun key =>
      globalShares key a + Reduction.shares Stdlib.TiledMatmul.scale scratch label key a).sum = OwnedCell.amount (memory a))
    (query target : ThreadKey → Nat → Address) (keys values : ThreadKey → Nat → Nat → Address)
    (queryRead : ∀ (b : Fin grid.blockCount) (tid : Fin grid.threadsPerBlock) i, i < 4 →
      0 < globalShares ⟨b.val, tid.val⟩ (query ⟨b.val, tid.val⟩ i))
    (keyRead : ∀ (b : Fin grid.blockCount) (tid : Fin grid.threadsPerBlock) k, k < b.val/16+1 → ∀ i, i < 4 →
      0 < globalShares ⟨b.val, tid.val⟩ (keys ⟨b.val, tid.val⟩ k i))
    (valueRead : ∀ (b : Fin grid.blockCount) (tid : Fin grid.threadsPerBlock) k, k < b.val/16+1 → ∀ i, i < 4 →
      0 < globalShares ⟨b.val, tid.val⟩ (values ⟨b.val, tid.val⟩ k i))
    (targetWrite : ∀ (b : Fin grid.blockCount) (tid : Fin grid.threadsPerBlock) i, i < 4 →
      globalShares ⟨b.val, tid.val⟩ (target ⟨b.val, tid.val⟩ i) = Stdlib.TiledMatmul.scale.denominator)
    (queryLocations : ∀ (b : Fin grid.blockCount) (tid : Fin grid.threadsPerBlock) s,
      Unchanged locals caller s → Coordinates ⟨grid, ⟨b, tid⟩⟩ s → ∀ i, i < 4 →
      (address (Qwen3.scratch l.query) queryIndex i).eval env s (some ⟨grid, ⟨b, tid⟩⟩) = some (query ⟨b.val, tid.val⟩ i) ∧
      (address (Qwen3.scratch l.attended) queryIndex i).eval env s (some ⟨grid, ⟨b, tid⟩⟩) = some (target ⟨b.val, tid.val⟩ i))
    (keyLocations : ∀ (b : Fin grid.blockCount) (tid : Fin grid.threadsPerBlock) k, k < b.val/16+1 → ∀ s,
      Unchanged locals caller s → Coordinates ⟨grid, ⟨b, tid⟩⟩ s → s "keyPos" = .u64 (BitVec.ofNat 64 k) → ∀ i, i < 4 →
      (address (Qwen3.scratch l.key) keyIndex i).eval env s (some ⟨grid, ⟨b, tid⟩⟩) = some (keys ⟨b.val, tid.val⟩ k i) ∧
      (address (Qwen3.scratch l.value) keyIndex i).eval env s (some ⟨grid, ⟨b, tid⟩⟩) = some (values ⟨b.val, tid.val⟩ k i)) :
    Nonempty (KernelCertificate Stdlib.TiledMatmul.scale Stdlib.functions env grid (body l) caller
      ⟨memory, grid.blockCount*grid.threadsPerBlock*budget, TokenMap.empty, TokenMap.empty⟩
      (fun s r => s = caller ∧ r.TokenFree ∧ OwnedMemory.HasShares (fun a => OwnedCell.amount (memory a)) r.memory)) := by
  have limits := gridBound
  simp only [Grid.Bounded, Grid.valid, Bool.and_eq_true, decide_eq_true_eq] at limits
  apply VaryingLaunch.certificate lanes memory valid globalShares budget (fun block => cycles (block/16+1)) 0 balanced fragment
  intro b tid
  have blockBound : b.val < 2^64 := Nat.lt_trans b.isLt
    (Nat.lt_of_le_of_lt (Nat.le_mul_of_pos_right _ limits.1.2) limits.2)
  have checked := thread_body (ctx := ⟨grid, ⟨b, tid⟩⟩) (caller := caller)
    (reserve := budget-(b.val/16+1)) (R := fun _ _ => False) binding lanes blockBound
    (queryRead b tid) (keyRead b tid) (valueRead b tid) (targetWrite b tid) (queryLocations b tid) (keyLocations b tid)
  refine Derives.consequence ?_ checked ?_ (fun _ _ h => h)
  · intro s r h
    have eq : b.val/16+1+(budget-(b.val/16+1)) = budget := by have := budgetBound b.val b.isLt; omega
    simpa only [eq] using h
  · rintro s r ⟨held, _⟩; exact ⟨_, held⟩

end Attention
end CatenaLean.Models.Qwen3.Proofs
