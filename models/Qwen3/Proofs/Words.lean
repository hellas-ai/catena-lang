import Qwen3.Proofs.Memory
import CatenaLean.Logic.Access

namespace CatenaLean.Models.Qwen3.Proofs

/-- Unlike the type-only call helper, this retains the conversion contract's
value equation. Token validation and embedding must decode the same bytes. -/
theorem call_exact
    (lookup : fs.resolve name = some (f, prior))
    (inputs : InputValues f.signature) (outputs : OutputValues f.signature)
    (evaluates : evalArgs state args ctx = some inputs.toList)
    (pre : f.contract.pre inputs Resource.empty)
    (post : ∀ actual r, f.contract.post inputs actual r → actual = outputs ∧ r = Resource.empty)
    (arity : destinations.length = f.signature.outputs.length)
    (distinct : destinations.Nodup) (host : f.domain = .host)
    (valid : owned.Valid scale) :
    Derives scale table thread fs env ctx
      (fun s r => s = state ∧ r = owned) (.call destinations name args)
      (fun s r => s = state.bind destinations outputs.toList ∧ r = owned) R := by
  have localProof : Derives scale table thread fs env ctx
      (fun s r => s = state ∧ r = Resource.empty) (.call destinations name args)
      (fun s r => s = state.bind destinations outputs.toList ∧ r = Resource.empty)
      (fun _ _ => False) := by
    apply Derives.pre (Derives.call lookup arity distinct host)
    rintro s r ⟨rfl, rfl⟩
    refine ⟨inputs, evaluates, pre, ?_⟩
    intro actual r held
    obtain ⟨rfl, rfl⟩ := post actual r held
    exact ⟨rfl, rfl⟩
  have framed := Derives.frame (c := .call destinations name args)
    (F := fun _ r => r = owned) (fun _ _ _ _ h => h) (Or.inl trivial) localProof
  refine Derives.consequence ?_ framed ?_ ?_
  · rintro s r ⟨rfl, rfl⟩
    exact ⟨Resource.empty, r, Resource.join_comm (Resource.join_empty valid), ⟨rfl, rfl⟩, rfl⟩
  · rintro s r ⟨_, _, joined, ⟨rfl, rfl⟩, rfl⟩
    exact ⟨rfl, Resource.join_unique joined (Resource.join_comm (Resource.join_empty valid))⟩
  · rintro _ _ ⟨_, _, _, impossible, _⟩
    exact impossible.elim

theorem widen_byte (valid : owned.Valid scale)
    (evaluates : arg.eval state ctx = some (.u8 byte)) :
    Derives scale table thread Stdlib.functions env ctx
      (fun s r => s = state ∧ r = owned) (.call [dst] "u8.to-u64" [arg])
      (fun s r => s = state.update dst (.u64 (byte.setWidth 64)) ∧ r = owned) R := by
  apply call_exact (f := Stdlib.u8ToU64) (by rfl)
    (.cons byte .nil) (.cons (byte.setWidth 64) .nil)
    (by simp [evalArgs, evaluates, Values.toList, Value.ofTyped]) rfl ?_
    (arity := rfl) (distinct := by simp) (host := rfl) valid
  intro actual r held
  cases actual with | cons result rest =>
    cases rest
    obtain ⟨same, rfl⟩ := held
    have same : result.toNat = byte.toNat := same
    have bound : byte.toNat < 2^64 := BitVec.toNat_lt_twoPow_of_le (by decide)
    have eq : result = byte.setWidth 64 := by
      apply BitVec.eq_of_toNat_eq
      simpa [Nat.mod_eq_of_lt bound] using same
    subst result
    exact ⟨rfl, rfl⟩

/-- Exact state after one byte of the executable little-endian decoder. -/
def wordStepState (state : State) (out : Var) (byte : BitVec 8) (i : Nat) (acc : BitVec 64) : State :=
  ((state.update "byte" (.u8 byte)).update "temp" (.u64 (byte.setWidth 64))).update out
    (.u64 (acc + byte.setWidth 64 * BitVec.ofNat 64 (256^i)))

theorem word_step (valid : owned.Valid scale)
    (differentByte : out ≠ "byte") (differentTemp : out ≠ "temp")
    (accEq : state out = .u64 acc)
    (found : owned.memory a = some ⟨byte, share⟩)
    (evaluates : (address t index i).eval env state ctx = some a) :
    Derives scale table thread Stdlib.functions env ctx
      (fun s r => s = state ∧ r = owned)
      (sequence [.read "byte" (address t index i),
        .call ["temp"] "u8.to-u64" [v "byte"],
        .assign out (.add (v out) (.mul (v "temp") (lit (256^i))))])
      (fun s r => s = wordStepState state out byte i acc ∧ r = owned) R := by
  apply Derives.seq (Derives.read_owned valid found evaluates)
  apply Derives.seq (widen_byte (byte := byte) valid (by simp [v, AExpr.eval, Value.localValue]))
  apply Derives.seq (Q := fun s r => s = wordStepState state out byte i acc ∧ r = owned)
  · apply Derives.pre Derives.assign
    rintro s r ⟨rfl, rfl⟩
    refine ⟨_, ?_, rfl, rfl⟩
    simp [v, lit, AExpr.eval, State.update, differentByte, differentTemp, accEq,
      Value.localValue, Value.arithmetic, ArithmeticOp.evalUInt]
  · exact Derives.skip

/-- The decoder's partial little-endian sum, still in the executable u64 type. -/
def wordValue (bytes : Nat → BitVec 8) : Nat → BitVec 64
  | 0 => 0
  | k + 1 => wordValue bytes k + (bytes k).setWidth 64 * BitVec.ofNat 64 (256^k)

def wordPrefix (state : State) (out : Var) (bytes : Nat → BitVec 8) : Nat → State
  | 0 => state.update out (.u64 0)
  | k + 1 => wordStepState (wordPrefix state out bytes k) out (bytes k) k (wordValue bytes k)

theorem wordPrefix_value : wordPrefix state out bytes k out = .u64 (wordValue bytes k) := by
  cases k <;> simp [wordPrefix, wordStepState, wordValue]

theorem wordPrefix_unchanged (ho : x ≠ out) (hb : x ≠ "byte") (ht : x ≠ "temp") :
    wordPrefix state out bytes k x = state x := by
  induction k with
  | zero => simp [wordPrefix, State.update, ho]
  | succ k ih => simpa [wordPrefix, wordStepState, State.update, ho, hb, ht] using ih

/-- Exact Hoare derivation for the actual four-byte load, preserving all resource
shares and bytes. Address stability excludes the decoder's three scratch locals. -/
theorem load_word {addresses : Nat → Address} {bytes : Nat → BitVec 8} (valid : owned.Valid scale)
    (differentByte : out ≠ "byte") (differentTemp : out ≠ "temp")
    (cells : ∀ i, i < 4 → ∃ share, owned.memory (addresses i) = some ⟨bytes i, share⟩)
    (locations : ∀ s, (∀ x, x ≠ out → x ≠ "byte" → x ≠ "temp" → s x = state x) →
      ∀ i, i < 4 → (address t index i).eval env s ctx = some (addresses i)) :
    Derives scale table thread Stdlib.functions env ctx
      (fun s r => s = state ∧ r = owned) (loadWord out t index)
      (fun s r => s = wordPrefix state out bytes 4 ∧ r = owned) R := by
  have step (i : Nat) (inside : i < 4) :
      Derives scale table thread Stdlib.functions env ctx
        (fun s r => s = wordPrefix state out bytes i ∧ r = owned)
        (sequence [.read "byte" (address t index i),
          .call ["temp"] "u8.to-u64" [v "byte"],
          .assign out (.add (v out) (.mul (v "temp") (lit (256^i))))])
        (fun s r => s = wordPrefix state out bytes (i+1) ∧ r = owned) R := by
    obtain ⟨share, found⟩ := cells i inside
    exact word_step valid differentByte differentTemp wordPrefix_value found
      (locations _ (fun _ ho hb ht => wordPrefix_unchanged ho hb ht) i inside)
  apply Derives.seq (Q := fun s r => s = wordPrefix state out bytes 0 ∧ r = owned)
  · apply Derives.pre Derives.assign
    rintro s r ⟨rfl, rfl⟩
    exact ⟨.u64 0, rfl, rfl, rfl⟩
  · apply Derives.seq (Q := fun s r => s = wordPrefix state out bytes 4 ∧ r = owned)
    · exact .seq (step 0 (by decide)) (.seq (step 1 (by decide))
        (.seq (step 2 (by decide)) (.seq (step 3 (by decide)) .skip)))
    · exact Derives.skip

theorem word_value_bounded (bytes : Nat → BitVec 8) :
    ∀ k, k ≤ 4 → (wordValue bytes k).toNat < 256^k := by
  intro k bound
  induction k with
  | zero => simp [wordValue]
  | succ k ih =>
    have prev := ih (by omega)
    have byteBound := (bytes k).isLt
    have power : 256^k ≤ 16777216 := Nat.pow_le_pow_right (n := 256) (by decide) (show k ≤ 3 by omega)
    have sumBound : (wordValue bytes k).toNat + (bytes k).toNat * 256^k < 256^(k+1) := by
      have h := Nat.mul_le_mul_right (256^k) (show (bytes k).toNat + 1 ≤ 256 by omega)
      simp only [Nat.add_mul, Nat.one_mul, Nat.pow_succ] at h ⊢
      omega
    have widened : ((bytes k).setWidth 64).toNat = (bytes k).toNat := by
      simp [Nat.mod_eq_of_lt (show (bytes k).toNat < 2^64 from by omega)]
    have small : (bytes k).toNat * 256^k < 2^64 := by
      have := Nat.mul_le_mul (show (bytes k).toNat ≤ 255 by omega) power
      omega
    simp only [wordValue, BitVec.toNat_add, BitVec.toNat_mul, widened, BitVec.toNat_ofNat]
    rw [Nat.mod_eq_of_lt (show 256^k < 2^64 by omega), Nat.mod_eq_of_lt small]
    exact Nat.lt_of_le_of_lt (Nat.mod_le _ _) sumBound


theorem bits_to_float (valid : owned.Valid scale)
    (evaluates : arg.eval state ctx = some (.u64 bits)) :
    Derives scale table thread Stdlib.functions env ctx
      (fun s r => s = state ∧ r = owned) (.call [dst] "u64.bits-to-f32" [arg])
      (fun s r => s = state.update dst (.f32 ⟨bits.setWidth 32⟩) ∧ r = owned) R := by
  apply call_exact (f := Stdlib.u64BitsToF32) (by rfl)
    (.cons bits .nil) (.cons ⟨bits.setWidth 32⟩ .nil)
    (by simp [evalArgs, evaluates, Values.toList, Value.ofTyped]) rfl ?_
    (arity := rfl) (distinct := by simp) (host := rfl) valid
  intro actual r held
  cases actual with | cons result rest =>
    cases rest
    obtain ⟨same, rfl⟩ := held
    have same : result.bits = bits.setWidth 32 := same
    cases result
    cases same
    exact ⟨rfl, rfl⟩

theorem float_to_bits (valid : owned.Valid scale)
    (evaluates : arg.eval state ctx = some (.f32 value)) :
    Derives scale table thread Stdlib.functions env ctx
      (fun s r => s = state ∧ r = owned) (.call [dst] "f32.bits-to-u64" [arg])
      (fun s r => s = state.update dst (.u64 (value.bits.setWidth 64)) ∧ r = owned) R := by
  apply call_exact (f := Stdlib.f32BitsToU64) (by rfl)
    (.cons value .nil) (.cons (value.bits.setWidth 64) .nil)
    (by simp [evalArgs, evaluates, Values.toList, Value.ofTyped]) rfl ?_
    (arity := rfl) (distinct := by simp) (host := rfl) valid
  intro actual r held
  cases actual with | cons result rest =>
    cases rest
    obtain ⟨same, rfl⟩ := held
    have same : result = value.bits.setWidth 64 := same
    subst result
    exact ⟨rfl, rfl⟩

theorem narrow_byte (valid : owned.Valid scale)
    (evaluates : arg.eval state ctx = some (.u64 bits)) :
    Derives scale table thread Stdlib.functions env ctx
      (fun s r => s = state ∧ r = owned) (.call [dst] "u64.to-u8" [arg])
      (fun s r => s = state.update dst (.u8 (bits.setWidth 8)) ∧ r = owned) R := by
  apply call_exact (f := Stdlib.u64ToU8) (by rfl)
    (.cons bits .nil) (.cons (bits.setWidth 8) .nil)
    (by simp [evalArgs, evaluates, Values.toList, Value.ofTyped]) rfl ?_
    (arity := rfl) (distinct := by simp) (host := rfl) valid
  intro actual r held
  cases actual with | cons result rest =>
    cases rest
    obtain ⟨same, rfl⟩ := held
    have same : result.toNat = bits.toNat % 256 := same
    have eq : result = bits.setWidth 8 := by
      apply BitVec.eq_of_toNat_eq
      simpa using same
    subst result
    exact ⟨rfl, rfl⟩

/-- The F32 load retains the entire resource, including fractional shares and
barrier tokens, and only changes its four documented scratch/result locals. -/
theorem read_float {addresses : Nat → Address} {bytes : Nat → BitVec 8}
    (valid : owned.Valid scale)
    (cells : ∀ i, i < 4 → ∃ share, owned.memory (addresses i) = some ⟨bytes i, share⟩)
    (locations : ∀ s, (∀ x, x ≠ "bits" → x ≠ "byte" → x ≠ "temp" → s x = state x) →
      ∀ i, i < 4 → (address t index i).eval env s ctx = some (addresses i)) :
    Derives scale table thread Stdlib.functions env ctx
      (fun s r => s = state ∧ r = owned) (read out t index)
      (fun s r => s = (wordPrefix state "bits" bytes 4).update out
        (.f32 ⟨(wordValue bytes 4).setWidth 32⟩) ∧ r = owned) R := by
  apply Derives.seq (load_word valid (by decide) (by decide) cells locations)
  exact bits_to_float valid (by simp [v, AExpr.eval, wordPrefix_value, Value.localValue])

def storedByte (value : F32) (i : Nat) : BitVec 8 :=
  ((value.bits.setWidth 64) / BitVec.ofNat 64 (256^i)).setWidth 8

def storePrefix (state : State) (value : F32) : Nat → State
  | 0 => state.update "bits" (.u64 (value.bits.setWidth 64))
  | k+1 => (storePrefix state value k).update "byte" (.u8 (storedByte value k))

def storeResource (scale : PermissionScale) (owned : Resource)
    (addresses : Nat → Address) (value : F32) : Nat → Resource
  | 0 => owned
  | k+1 => (storeResource scale owned addresses value k).write (addresses k) (storedByte value k) scale

theorem storePrefix_bits : storePrefix state value k "bits" = .u64 (value.bits.setWidth 64) := by
  induction k <;> simp_all [storePrefix, State.update]

theorem storePrefix_unchanged (hb : x ≠ "bits") (hy : x ≠ "byte") :
    storePrefix state value k x = state x := by
  induction k <;> simp_all [storePrefix, State.update]

theorem storeResource_valid (valid : owned.Valid scale) :
    (storeResource scale owned addresses value k).Valid scale := by
  induction k with
  | zero => exact valid
  | succ k ih => exact Resource.write_valid ih

theorem storeResource_writable (found : ∃ byte, owned.memory a = some ⟨byte, scale.denominator⟩) :
    ∃ byte, (storeResource scale owned addresses value k).memory a = some ⟨byte, scale.denominator⟩ := by
  induction k with
  | zero => exact found
  | succ k ih =>
    by_cases same : a = addresses k
    · exact ⟨storedByte value k, by simp [storeResource, Resource.write, OwnedMemory.update, same]⟩
    · simpa [storeResource, Resource.write, OwnedMemory.update, same] using ih

/-- Exact four-byte store derivation. No rounding, modulo tensor addressing,
or stronger memory ownership assumption is introduced by this proof. -/
theorem write_float {addresses : Nat → Address}
    (valid : owned.Valid scale)
    (evaluates : expression.eval state ctx = some (.f32 value))
    (cells : ∀ i, i < 4 → ∃ byte, owned.memory (addresses i) = some ⟨byte, scale.denominator⟩)
    (locations : ∀ s, (∀ x, x ≠ "bits" → x ≠ "byte" → s x = state x) →
      ∀ i, i < 4 → (address t index i).eval env s ctx = some (addresses i)) :
    Derives scale table thread Stdlib.functions env ctx
      (fun s r => s = state ∧ r = owned) (write t index expression)
      (fun s r => s = storePrefix state value 4 ∧ r = storeResource scale owned addresses value 4) R := by
  have step (i : Nat) (inside : i < 4) :
      Derives scale table thread Stdlib.functions env ctx
        (fun s r => s = storePrefix state value i ∧ r = storeResource scale owned addresses value i)
        (sequence [.call ["byte"] "u64.to-u8" [.div (v "bits") (lit (256^i))],
          .write (address t index i) (v "byte")])
        (fun s r => s = storePrefix state value (i+1) ∧ r = storeResource scale owned addresses value (i+1)) R := by
    have vld := storeResource_valid (addresses := addresses) (value := value) (k := i) valid
    have divisor : BitVec.ofNat 64 (256^i) ≠ 0#64 := by
      have power : 256^i ≤ 16777216 := Nat.pow_le_pow_right (n := 256) (by decide) (show i ≤ 3 by omega)
      have positive : 0 < 256^i := Nat.pow_pos (by decide)
      intro eq
      have h := congrArg BitVec.toNat eq
      simp [Nat.mod_eq_of_lt (show 256^i < 2^64 by omega)] at h
    apply Derives.seq (narrow_byte (bits := (value.bits.setWidth 64) / BitVec.ofNat 64 (256^i)) vld (by
      simp [v, lit, AExpr.eval, storePrefix_bits, Value.localValue,
        Value.arithmetic, ArithmeticOp.evalUInt, divisor]))
    obtain ⟨old, found⟩ := storeResource_writable (addresses := addresses) (value := value) (k := i) (cells i inside)
    apply Derives.seq (Q := fun s r => s = storePrefix state value (i+1) ∧
      r = storeResource scale owned addresses value (i+1))
    · apply Derives.write_owned vld found
      · apply locations _ (fun x hb hy => ?_) i inside
        simpa [State.update, hy] using storePrefix_unchanged (k := i) hb hy
      · simp [v, AExpr.eval, Value.localValue, storedByte]
    · exact Derives.skip
  apply Derives.seq (float_to_bits valid evaluates)
  apply Derives.seq (Q := fun s r => s = storePrefix state value 4 ∧
    r = storeResource scale owned addresses value 4)
  · exact .seq (step 0 (by decide)) (.seq (step 1 (by decide))
      (.seq (step 2 (by decide)) (.seq (step 3 (by decide)) .skip)))
  · exact Derives.skip

end CatenaLean.Models.Qwen3.Proofs
