import Qwen3.Proofs.Elementwise
import Qwen3.Proofs.Scalars
import Qwen3.Proofs.Distribution

namespace CatenaLean.Models.Qwen3.Proofs
namespace Rope

def pairLocals : List Var := ["a", "b", "bits", "byte", "temp"]

def rotate (dst : Tensor) (index : AExpr) : Stmt := sequence [
  read "a" dst index, read "b" dst (.add index (lit 64)),
  write dst index (.sub (.mul (v "a") (v "cosine")) (.mul (v "b") (v "sine"))),
  write dst (.add index (lit 64)) (.add (.mul (v "b") (v "cosine")) (.mul (v "a") (v "sine")))]

/-- Each RoPE participant retains exclusive ownership of both half-head words
through the two loads and the two stores. -/
theorem rotate_pair {first second : Nat → Address}
    (valid : owned.Valid scale) (shape : OwnedMemory.HasShares shares owned.memory)
    (cosineEq : entry "cosine" = .f32 cosine) (sineEq : entry "sine" = .f32 sine)
    (firstWrite : ∀ i, i < 4 → shares (first i) = scale.denominator)
    (secondWrite : ∀ i, i < 4 → shares (second i) = scale.denominator)
    (locations : ∀ s, Unchanged pairLocals entry s → ∀ i, i < 4 →
      (address dst index i).eval env s ctx = some (first i) ∧
      (address dst (.add index (lit 64)) i).eval env s ctx = some (second i)) :
    Derives scale table key Stdlib.functions env ctx (fun s r => s = entry ∧ r = owned)
      (rotate dst index) (fun s r => Unchanged pairLocals entry s ∧ Preserved scale shares owned r) R := by
  apply Derives.seq (read_footprint (out := "a") valid shape
    (fun i hi => by rw [firstWrite i hi]; exact scale.positive)
    (fun s keep i hi => (locations s (keep.weaken (by decide)) i hi).1))
  apply Derives.pointwise
  rintro s r ⟨⟨a, aEq⟩, keepA, rEq⟩
  subst r
  have keptA : Unchanged pairLocals entry s := keepA.weaken (by decide)
  apply Derives.seq (read_footprint (out := "b") valid shape
    (fun i hi => by rw [secondWrite i hi]; exact scale.positive)
    (fun s' keep i hi => (locations s' (keptA.trans keep (fun _ h => h) (by decide)) i hi).2))
  apply Derives.pointwise
  rintro s' r ⟨⟨b, bEq⟩, keepB, rEq⟩
  subst r
  have keptB : Unchanged pairLocals entry s' := keptA.trans keepB (fun _ h => h) (by decide)
  have aEq' := (keepB "a" (by decide)).trans aEq
  have cosineEq' := (keptB "cosine" (by decide)).trans cosineEq
  have sineEq' := (keptB "sine" (by decide)).trans sineEq
  apply Derives.seq (write_footprint valid shape
    (value := (a.map₂ (· * ·) cosine).map₂ (· - ·) (b.map₂ (· * ·) sine))
    (by simp [v, AExpr.eval, aEq', bEq, cosineEq', sineEq', Value.localValue, Value.arithmetic, ArithmeticOp.evalF32])
    firstWrite (fun s keep i hi => (locations s (keptB.trans keep (fun _ h => h) (by decide)) i hi).1))
  apply Derives.pointwise
  rintro s'' r ⟨keepFirst, preserved⟩
  have keptFirst : Unchanged pairLocals entry s'' := keptB.trans keepFirst (fun _ h => h) (by decide)
  have aEq'' := (keepFirst "a" (by decide)).trans aEq'
  have bEq' := (keepFirst "b" (by decide)).trans bEq
  have cosineEq'' := (keptFirst "cosine" (by decide)).trans cosineEq
  have sineEq'' := (keptFirst "sine" (by decide)).trans sineEq
  apply Derives.seq (Q := fun s r => Unchanged pairLocals entry s ∧ Preserved scale shares owned r)
  · have store := write_footprint (table := table) (thread := key) (R := R) preserved.valid preserved.shape
      (expression := .add (.mul (v "b") (v "cosine")) (.mul (v "a") (v "sine")))
      (value := (b.map₂ (· * ·) cosine).map₂ (· + ·) (a.map₂ (· * ·) sine))
      (by simp [v, AExpr.eval, aEq'', bEq', cosineEq'', sineEq'', Value.localValue, Value.arithmetic, ArithmeticOp.evalF32])
      secondWrite (fun s keep i hi => (locations s (keptFirst.trans keep (fun _ h => h) (by decide)) i hi).2)
    refine Derives.consequence (fun _ _ h => h) store ?_ (fun _ _ h => h)
    rintro s r ⟨keep, after⟩
    exact ⟨keptFirst.trans keep (fun _ h => h) (by decide), preserved.trans after⟩
  · exact Derives.skip

def locals : List Var :=
  ["pairHead", "inner", "position", "frequency", "angle", "cosine", "sine"] ++ pairLocals

def pairIndex : AExpr := .add (.mul (v "pairHead") (lit 128)) (v "inner")

def active (heads : Nat) (dst : Tensor) : Stmt :=
  .seq (.assign "pairHead" (.div (v "item") (lit 64)))
  (.seq (.assign "inner" (.mod (v "item") (lit 64)))
  (.seq (.call ["position"] "u64.to-f32" [.div (v "pairHead") (lit heads)])
  (.seq (.call ["frequency"] "u64.to-f32" [.mul (lit 2) (v "inner")])
  (.seq (.call ["frequency"] "f32.pow" [fnat ropeTheta, .div (v "frequency") (fnat headDim)])
  (.seq (.assign "angle" (.div (v "position") (v "frequency")))
  (.seq (.call ["cosine"] "f32.cos" [v "angle"])
  (.seq (.call ["sine"] "f32.sin" [v "angle"]) (rotate dst pairIndex))))))))

theorem active_derivation {first second : Nat → Address}
    (valid : owned.Valid scale) (shape : OwnedMemory.HasShares shares owned.memory)
    (headsPositive : 0 < heads) (headsBound : heads ≤ 16)
    (itemEq : entry "item" = .u64 (BitVec.ofNat 64 item)) (itemBound : item < 2^64)
    (firstWrite : ∀ i, i < 4 → shares (first i) = scale.denominator)
    (secondWrite : ∀ i, i < 4 → shares (second i) = scale.denominator)
    (locations : ∀ s, Unchanged locals entry s →
      s "pairHead" = .u64 (BitVec.ofNat 64 (item/64)) →
      s "inner" = .u64 (BitVec.ofNat 64 (item%64)) → ∀ i, i < 4 →
      (address dst pairIndex i).eval env s ctx = some (first i) ∧
      (address dst (.add pairIndex (lit 64)) i).eval env s ctx = some (second i)) :
    Derives scale table key Stdlib.functions env ctx (fun s r => s = entry ∧ r = owned)
      (active heads dst) (fun s r => Unchanged locals entry s ∧ Preserved scale shares owned r) R := by
  let headState := entry.update "pairHead" (.u64 (BitVec.ofNat 64 (item/64)))
  let initialized := headState.update "inner" (.u64 (BitVec.ofNat 64 (item%64)))
  have kept : Unchanged locals entry initialized :=
    Unchanged.update (Unchanged.update Unchanged.refl (by decide)) (by decide)
  have divisor : BitVec.ofNat 64 heads ≠ 0#64 := by
    intro eq
    have h := congrArg BitVec.toNat eq
    simp [Nat.mod_eq_of_lt (show heads < 2^64 by omega)] at h
    omega
  apply Derives.seq (Q := fun s r => s = headState ∧ r = owned)
  · apply Derives.pre Derives.assign
    rintro s r ⟨rfl, rfl⟩
    refine ⟨.u64 (BitVec.ofNat 64 (item/64)), ?_, rfl, rfl⟩
    simp [v, lit, AExpr.eval, itemEq, Value.localValue, Value.arithmetic, ArithmeticOp.evalUInt,
      BitVec.udiv_def, Nat.mod_eq_of_lt itemBound]
  · apply Derives.seq (Q := fun s r => s = initialized ∧ r = owned)
    · apply Derives.pre Derives.assign
      rintro s r ⟨rfl, rfl⟩
      refine ⟨.u64 (BitVec.ofNat 64 (item%64)), ?_, rfl, rfl⟩
      simp [v, lit, AExpr.eval, headState, itemEq, Value.localValue, Value.arithmetic, ArithmeticOp.evalUInt,
        BitVec.umod_def, Nat.mod_eq_of_lt itemBound]
    · apply Derives.seq (uint_float valid
        (value := BitVec.ofNat 64 (item/64) / BitVec.ofNat 64 heads)
        (by simp [v, lit, AExpr.eval, initialized, headState, Value.localValue, Value.arithmetic, ArithmeticOp.evalUInt, divisor]))
      apply Derives.pointwise
      rintro s r ⟨⟨position, positionEq⟩, keepPosition, rEq⟩
      subst r
      have keptPosition : Unchanged locals entry s := kept.trans keepPosition (fun _ h => h) (by decide)
      have innerEq : s "inner" = .u64 (BitVec.ofNat 64 (item%64)) := by
        simpa [initialized] using keepPosition "inner" (by decide)
      apply Derives.seq (uint_float valid (value := BitVec.ofNat 64 2 * BitVec.ofNat 64 (item%64))
        (by simp [v, lit, AExpr.eval, innerEq, Value.localValue, Value.arithmetic, ArithmeticOp.evalUInt]))
      apply Derives.pointwise
      rintro s' r ⟨⟨frequency, frequencyEq⟩, keepFrequency, rEq⟩
      subst r
      have keptFrequency : Unchanged locals entry s' := keptPosition.trans keepFrequency (fun _ h => h) (by decide)
      apply Derives.seq (pow_float valid
        (a := ⟨BitVec.ofNat 32 (UInt64.ofNat ropeTheta).toFloat32.toBits.toNat⟩)
        (b := frequency.map₂ (· / ·) ⟨BitVec.ofNat 32 (UInt64.ofNat headDim).toFloat32.toBits.toNat⟩)
        (by rfl) (by simp [v, fnat, fbits, AExpr.eval, frequencyEq, Value.localValue, Value.arithmetic, ArithmeticOp.evalF32]))
      apply Derives.pointwise
      rintro s'' r ⟨⟨power, powerEq⟩, keepPower, rEq⟩
      subst r
      have keptPower : Unchanged locals entry s'' := keptFrequency.trans keepPower (fun _ h => h) (by decide)
      have positionEq' := (keepPower "position" (by decide)).trans ((keepFrequency "position" (by decide)).trans positionEq)
      let angle := position.map₂ (· / ·) power
      let angleState := s''.update "angle" (.f32 angle)
      have keptAngle : Unchanged locals entry angleState := Unchanged.update keptPower (by decide)
      apply Derives.seq (Q := fun s r => s = angleState ∧ r = owned)
      · apply Derives.pre Derives.assign
        rintro s r ⟨rfl, rfl⟩
        refine ⟨.f32 angle, ?_, rfl, rfl⟩
        simp [angle, v, AExpr.eval, positionEq', powerEq, Value.localValue, Value.arithmetic, ArithmeticOp.evalF32]
      · apply Derives.seq (cos_float valid (value := angle) (by simp [v, AExpr.eval, angleState, Value.localValue]))
        apply Derives.pointwise
        rintro s''' r ⟨⟨cosine, cosineEq⟩, keepCosine, rEq⟩
        subst r
        have keptCosine : Unchanged locals entry s''' := keptAngle.trans keepCosine (fun _ h => h) (by decide)
        have angleEq : s''' "angle" = .f32 angle := by simpa [angleState] using keepCosine "angle" (by decide)
        apply Derives.seq (sin_float valid (value := angle) (by simp [v, AExpr.eval, angleEq, Value.localValue]))
        apply Derives.pointwise
        rintro s'''' r ⟨⟨sine, sineEq⟩, keepSine, rEq⟩
        subst r
        have keptSine : Unchanged locals entry s'''' := keptCosine.trans keepSine (fun _ h => h) (by decide)
        have cosineEq' := (keepSine "cosine" (by decide)).trans cosineEq
        have before : Unchanged ["position", "frequency", "angle", "cosine", "sine"] initialized s'''' := by
          have k₁ := keepPosition.trans keepFrequency (zs := ["position", "frequency", "angle", "cosine", "sine"]) (by decide) (by decide)
          have k₂ := k₁.trans keepPower (fun _ h => h) (by decide)
          have k₃ := Unchanged.update k₂ (x := "angle") (value := .f32 angle) (by decide)
          exact (k₃.trans keepCosine (fun _ h => h) (by decide)).trans keepSine (fun _ h => h) (by decide)
        have checked := rotate_pair (table := table) (key := key) (R := R) valid shape cosineEq' sineEq
          firstWrite secondWrite (fun s keep i hi => locations s
            (keptSine.trans keep (fun _ h => h) (by decide))
            (by simpa [initialized, headState] using (keep "pairHead" (by decide)).trans (before "pairHead" (by decide)))
            (by simpa [initialized] using (keep "inner" (by decide)).trans (before "inner" (by decide))) i hi)
        refine Derives.consequence (fun _ _ h => h) checked ?_ (fun _ _ h => h)
        rintro s r ⟨keep, preserved⟩
        exact ⟨keptSine.trans keep (fun _ h => h) (by decide), preserved⟩

def threadLocals : List Var := "item" :: locals

def body (n : AExpr) (heads : Nat) (dst : Tensor) : Stmt :=
  Elementwise.body (.mul n (lit (heads*64))) (active heads dst)

theorem program_body : rope n heads dst = sequence [
    .call ["g"] "grid.make" [.div (.add (.mul n (lit (heads*64))) (lit 127)) (lit 128), lit 128],
    .parallelFor "g" (body n heads dst)] := rfl

theorem thread_body {first second : Nat → Address}
    (valid : owned.Valid scale) (shape : OwnedMemory.HasShares shares owned.memory)
    (headsPositive : 0 < heads) (headsBound : heads ≤ 16)
    (itemEval : (AExpr.thread .threadId).eval caller ctx = some (.u64 (BitVec.ofNat 64 item)))
    (itemBound : item < 2^64) (countBound : count < 2^64)
    (countEval : ∀ s, Unchanged threadLocals caller s →
      (AExpr.mul n (lit (heads*64))).eval s ctx = some (.u64 (BitVec.ofNat 64 count)))
    (firstWrite : item < count → ∀ i, i < 4 → shares (first i) = scale.denominator)
    (secondWrite : item < count → ∀ i, i < 4 → shares (second i) = scale.denominator)
    (locations : ∀ s, Unchanged threadLocals caller s →
      s "pairHead" = .u64 (BitVec.ofNat 64 (item/64)) →
      s "inner" = .u64 (BitVec.ofNat 64 (item%64)) → ∀ i, i < 4 →
      (address dst pairIndex i).eval env s ctx = some (first i) ∧
      (address dst (.add pairIndex (lit 64)) i).eval env s ctx = some (second i)) :
    Derives scale table key Stdlib.functions env ctx (fun s r => s = caller ∧ r = owned)
      (body n heads dst) (fun s r => Unchanged threadLocals caller s ∧ Preserved scale shares owned r) R := by
  apply Elementwise.thread_body threadLocals (by simp [threadLocals]) valid shape itemEval itemBound countBound countEval
  intro inside
  have kept : Unchanged threadLocals caller (caller.update "item" (.u64 (BitVec.ofNat 64 item))) :=
    Unchanged.update Unchanged.refl (by simp [threadLocals])
  have checked := active_derivation (table := table) (key := key) (R := R) valid shape headsPositive headsBound
    (by simp) itemBound (firstWrite inside) (secondWrite inside) (fun s keep =>
      locations s (kept.trans keep (fun _ h => h) (by simp [threadLocals])))
  exact Derives.consequence (fun _ _ h => h) checked
    (fun _ _ h => ⟨h.1.weaken (by simp [threadLocals]), h.2⟩) (fun _ _ h => h)

set_option maxRecDepth 4096 in
theorem fragment : KernelFragment (body n heads dst) Stdlib.functions := by
  unfold body Elementwise.body active rotate sequence read write loadWord
  dsimp only [List.map, sequence]
  repeat first
    | exact ⟨Stdlib.u8ToU64, _, rfl, rfl, Stdlib.u8ToU64_contract⟩
    | exact ⟨Stdlib.u64BitsToF32, _, rfl, rfl, Stdlib.u64BitsToF32_contract⟩
    | exact ⟨Stdlib.f32BitsToU64, _, rfl, rfl, Stdlib.f32BitsToU64_contract⟩
    | exact ⟨Stdlib.u64ToU8, _, rfl, rfl, Stdlib.u64ToU8_contract⟩
    | exact ⟨Stdlib.u64ToF32, _, rfl, rfl, Stdlib.u64ToF32_contract⟩
    | exact ⟨Stdlib.f32Pow, _, rfl, rfl, Stdlib.f32Pow_contract⟩
    | exact ⟨Stdlib.f32Cos, _, rfl, rfl, Stdlib.f32Cos_contract⟩
    | exact ⟨Stdlib.f32Sin, _, rfl, rfl, Stdlib.f32Sin_contract⟩
    | constructor

theorem certificate
    (gridBound : grid.Bounded) (headsPositive : 0 < heads) (headsBound : heads ≤ 16)
    (memory : OwnedMemory) (valid : memory.Valid Stdlib.TiledMatmul.scale)
    (shares : ThreadKey → Address → Nat)
    (balanced : ∀ a, ((Stdlib.TiledMatmul.gridKeys grid).map fun key => shares key a).sum = OwnedCell.amount (memory a))
    (countBound : count < 2^64)
    (countEval : ∀ s, Unchanged threadLocals caller s → ∀ ctx,
      (AExpr.mul n (lit (heads*64))).eval s ctx = some (.u64 (BitVec.ofNat 64 count)))
    (first second : ThreadKey → Nat → Address)
    (firstWrite : ∀ (b : Fin grid.blockCount) (tid : Fin grid.threadsPerBlock),
      b.val*grid.threadsPerBlock+tid.val < count → ∀ i, i < 4 →
        shares ⟨b.val, tid.val⟩ (first ⟨b.val, tid.val⟩ i) = Stdlib.TiledMatmul.scale.denominator)
    (secondWrite : ∀ (b : Fin grid.blockCount) (tid : Fin grid.threadsPerBlock),
      b.val*grid.threadsPerBlock+tid.val < count → ∀ i, i < 4 →
        shares ⟨b.val, tid.val⟩ (second ⟨b.val, tid.val⟩ i) = Stdlib.TiledMatmul.scale.denominator)
    (locations : ∀ (b : Fin grid.blockCount) (tid : Fin grid.threadsPerBlock) s,
      Unchanged threadLocals caller s →
      s "pairHead" = .u64 (BitVec.ofNat 64 ((b.val*grid.threadsPerBlock+tid.val)/64)) →
      s "inner" = .u64 (BitVec.ofNat 64 ((b.val*grid.threadsPerBlock+tid.val)%64)) → ∀ i, i < 4 →
        (address dst pairIndex i).eval env s (some ⟨grid, ⟨b, tid⟩⟩) = some (first ⟨b.val, tid.val⟩ i) ∧
        (address dst (.add pairIndex (lit 64)) i).eval env s (some ⟨grid, ⟨b, tid⟩⟩) = some (second ⟨b.val, tid.val⟩ i)) :
    Nonempty (KernelCertificate Stdlib.TiledMatmul.scale Stdlib.functions env grid (body n heads dst) caller
      ⟨memory, 0, TokenMap.empty, TokenMap.empty⟩
      (fun s r => s = caller ∧ r.TokenFree ∧ OwnedMemory.HasShares (fun a => OwnedCell.amount (memory a)) r.memory)) := by
  have bounds := gridBound
  simp only [Grid.Bounded, Grid.valid, Bool.and_eq_true, decide_eq_true_eq] at bounds
  simpa only [Nat.mul_zero] using Parallel.certificate bounds.1.2 memory valid shares 0 balanced fragment
    (fun b tid owned valid shape finished _ => by
      have itemBound : b.val*grid.threadsPerBlock+tid.val < 2^64 := by
        have lim := Nat.mul_le_mul_right grid.threadsPerBlock (Nat.succ_le_of_lt b.isLt)
        have lane := tid.isLt
        simp only [Nat.succ_mul] at lim
        omega
      have checked := thread_body (table := fun _ => False) (key := ⟨b.val, tid.val⟩) (R := fun _ _ => False)
        valid shape headsPositive headsBound (by rfl) itemBound countBound
        (fun s keep => countEval s keep _) (firstWrite b tid) (secondWrite b tid) (locations b tid)
      refine Derives.consequence (fun _ _ h => h) checked ?_ (fun _ _ h => h)
      rintro s r ⟨_, preserved⟩
      exact ⟨preserved.shape, by rw [preserved.sync]; exact finished⟩)

theorem region_certificate
    (gridBound : grid.Bounded) (coverage : count ≤ grid.blockCount*grid.threadsPerBlock)
    (headsPositive : 0 < heads) (headsBound : heads ≤ 16)
    (countBound : count < 2^64) (aligned : count % 64 = 0)
    (countEval : (AExpr.mul n (lit (heads*64))).eval caller none = some (.u64 (BitVec.ofNat 64 count)))
    (countUniform : ∀ s ctx, (AExpr.mul n (lit (heads*64))).eval s ctx = (AExpr.mul n (lit (heads*64))).eval s none)
    (countInputs : ∀ x, x ∈ n.reads → x ∉ threadLocals)
    (baseEval : dst.offset.eval caller none = some (.u64 (BitVec.ofNat 64 base)))
    (baseUniform : ∀ s ctx, dst.offset.eval s ctx = dst.offset.eval s none)
    (baseInputs : ∀ x, x ∈ dst.offset.reads → x ∉ threadLocals)
    (binding : env dst.memory = some (.global, destination))
    (regionBound : (base+count*2)*4 < 2^64)
    (memory : OwnedMemory) (valid : memory.Valid Stdlib.TiledMatmul.scale)
    (full : ∀ a, OwnedCell.amount (memory a) = 0 ∨ OwnedCell.amount (memory a) = Stdlib.TiledMatmul.scale.denominator)
    (present : ∀ word, word < count*2 → ∀ i, i < 4 →
      OwnedCell.amount (memory ⟨.global, destination, BitVec.ofNat 64 ((base+word)*4+i), 0⟩) ≠ 0) :
    Nonempty (KernelCertificate Stdlib.TiledMatmul.scale Stdlib.functions env grid (body n heads dst) caller
      ⟨memory, 0, TokenMap.empty, TokenMap.empty⟩
      (fun s r => s = caller ∧ r.TokenFree ∧ OwnedMemory.HasShares (fun a => OwnedCell.amount (memory a)) r.memory)) := by
  have limits := gridBound
  simp only [Grid.Bounded, Grid.valid, Bool.and_eq_true, decide_eq_true_eq] at limits
  let writer := Distribution.pairWriter grid destination base count
  let permissions := Distribution.shares grid memory writer
  let addressAt (key : ThreadKey) (shift byte : Nat) : Address :=
    let item := key.block*grid.threadsPerBlock+key.thread
    ⟨.global, destination, BitVec.ofNat 64 ((base+(item/64)*128+item%64+shift)*4+byte), 0⟩
  have owner (b : Fin grid.blockCount) (tid : Fin grid.threadsPerBlock) {shift i : Nat}
      (inside : b.val*grid.threadsPerBlock+tid.val < count) (half : shift = 0 ∨ shift = 64) (hi : i < 4) :
      permissions ⟨b.val, tid.val⟩ (addressAt ⟨b.val, tid.val⟩ shift i) = Stdlib.TiledMatmul.scale.denominator := by
    apply Distribution.writable
    · have h := present (((b.val*grid.threadsPerBlock+tid.val)/64)*128+
          (b.val*grid.threadsPerBlock+tid.val)%64+shift) (by rcases half with rfl | rfl <;> omega) i hi
      simpa only [addressAt, Nat.add_assoc] using h
    · have h := Distribution.pairWriter_at (grid := grid) (memory := destination) inside aligned half hi regionBound
      have div : (b.val*grid.threadsPerBlock+tid.val)/grid.threadsPerBlock = b.val := by
        simp [Nat.add_comm, Nat.add_mul_div_right, Nat.div_eq_of_lt tid.isLt, limits.1.2]
      have mod : (b.val*grid.threadsPerBlock+tid.val)%grid.threadsPerBlock = tid.val := by
        simp [Nat.add_mod, Nat.mod_eq_of_lt tid.isLt]
      simpa only [writer, addressAt, div, mod] using h
  apply certificate gridBound headsPositive headsBound memory valid permissions
    (Distribution.balanced gridBound full (fun _ _ h => Distribution.pairWriter_member limits.1.2 aligned coverage h)) countBound
    (fun s keep ctx => (countUniform s ctx).trans ((keep.eval (by
      intro x hx
      simp only [lit, AExpr.reads, List.mem_append, List.not_mem_nil, or_false] at hx
      exact countInputs x hx)).trans countEval))
    (fun key => addressAt key 0) (fun key => addressAt key 64)
    (fun b tid inside _ hi => owner b tid inside (Or.inl rfl) hi)
    (fun b tid inside _ hi => owner b tid inside (Or.inr rfl) hi)
  intro b tid s keep pairHead inner i _
  have index : pairIndex.eval s (some ⟨grid, ⟨b, tid⟩⟩) = some (.u64 (BitVec.ofNat 64
      (((b.val*grid.threadsPerBlock+tid.val)/64)*128+(b.val*grid.threadsPerBlock+tid.val)%64))) := by
    simp [pairIndex, v, lit, AExpr.eval, pairHead, inner, Value.localValue,
      Value.arithmetic, ArithmeticOp.evalUInt, BitVec.ofNat_add, BitVec.ofNat_mul]
  have offset := (baseUniform s (some ⟨grid, ⟨b, tid⟩⟩)).trans ((keep.eval baseInputs).trans baseEval)
  constructor
  · simpa only [addressAt, Nat.add_assoc, Nat.add_zero] using address_eval dst pairIndex i offset index binding
  · have index' : (AExpr.add pairIndex (lit 64)).eval s (some ⟨grid, ⟨b, tid⟩⟩) = some (.u64 (BitVec.ofNat 64
        (((b.val*grid.threadsPerBlock+tid.val)/64)*128+(b.val*grid.threadsPerBlock+tid.val)%64+64))) := by
      simp only [AExpr.eval, index]
      simp [lit, AExpr.eval, Value.arithmetic, ArithmeticOp.evalUInt, BitVec.ofNat_add]
    simpa only [addressAt, Nat.add_assoc] using address_eval dst (.add pairIndex (lit 64)) i offset index' binding

def hostLocals : List Var := "g" :: threadLocals

/-- Complete host RoPE command with two-word ownership per participant. -/
theorem host
    (positive : 0 < count) (bounded : count+127 < 2^64)
    (headsPositive : 0 < heads) (headsBound : heads ≤ 16)
    (aligned : count % 64 = 0)
    (countEval : (AExpr.mul n (lit (heads*64))).eval caller none = some (.u64 (BitVec.ofNat 64 count)))
    (countUniform : ∀ s ctx, (AExpr.mul n (lit (heads*64))).eval s ctx = (AExpr.mul n (lit (heads*64))).eval s none)
    (countInputs : ∀ x, x ∈ n.reads → x ∉ hostLocals)
    (baseEval : dst.offset.eval caller none = some (.u64 (BitVec.ofNat 64 base)))
    (baseUniform : ∀ s ctx, dst.offset.eval s ctx = dst.offset.eval s none)
    (baseInputs : ∀ x, x ∈ dst.offset.reads → x ∉ hostLocals)
    (binding : env dst.memory = some (.global, destination))
    (regionBound : (base+count*2)*4 < 2^64)
    (owned : Resource) (valid : owned.Valid Stdlib.TiledMatmul.scale) (free : owned.TokenFree)
    (full : ∀ a, OwnedCell.amount (owned.memory a) = 0 ∨ OwnedCell.amount (owned.memory a) = Stdlib.TiledMatmul.scale.denominator)
    (present : ∀ word, word < count*2 → ∀ i, i < 4 →
      OwnedCell.amount (owned.memory ⟨.global, destination, BitVec.ofNat 64 ((base+word)*4+i), 0⟩) ≠ 0) :
    CommandDerives Stdlib.TiledMatmul.scale Stdlib.functions env none (fun s r => s = caller ∧ r = owned)
      (rope n heads dst)
      (fun s r => s = caller.update "g" (.grid (Elementwise.grid count)) ∧ r.Valid Stdlib.TiledMatmul.scale ∧ r.TokenFree ∧
        OwnedMemory.HasShares (fun a => OwnedCell.amount (owned.memory a)) r.memory ∧ owned.credits ≤ r.credits) R := by
  rw [program_body]
  apply Elementwise.host valid free positive bounded countEval
  let launched := caller.update "g" (.grid (Elementwise.grid count))
  have keep : Unchanged ["g"] caller launched := Unchanged.update Unchanged.refl (by simp)
  have countInputs' : ∀ x, x ∈ n.reads → x ∉ threadLocals :=
    fun x hx h => countInputs x hx (List.mem_cons_of_mem _ h)
  have baseInputs' : ∀ x, x ∈ dst.offset.reads → x ∉ threadLocals :=
    fun x hx h => baseInputs x hx (List.mem_cons_of_mem _ h)
  have countEval' := (keep.eval (expression := .mul n (lit (heads*64))) (fun x hx h => by
    simp only [lit, AExpr.reads, List.mem_append, List.not_mem_nil, or_false] at hx
    apply countInputs x hx
    simp only [List.mem_cons, List.not_mem_nil, or_false] at h
    subst x; simp [hostLocals])).trans countEval
  have baseEval' := (keep.eval (expression := dst.offset) (fun x hx h => baseInputs x hx (by
    simp only [List.mem_cons, List.not_mem_nil, or_false] at h; subst x; simp [hostLocals]))).trans baseEval
  exact region_certificate (Elementwise.grid_bounded positive bounded)
    (by change count ≤ (count+127)/128*128; omega) headsPositive headsBound (by omega) aligned
    countEval' countUniform countInputs' baseEval' baseUniform baseInputs' binding regionBound
    owned.memory valid.memory full present

end Rope
end CatenaLean.Models.Qwen3.Proofs
