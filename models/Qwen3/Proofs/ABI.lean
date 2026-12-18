import Qwen3.Proofs.Memory
import CatenaLean.Certification

namespace CatenaLean.Models.Qwen3.Proofs

/-- Facts established by the executable guard, rather than required of callers. -/
structure Dimensions (weights tokens workspace logits : Mem) (n : Nat) : Prop where
  length : ValidLength n
  weightsSize : weights.byteLength = weightBytes
  tokensSize : tokens.byteLength = tokenBytes n
  workspaceSize : workspace.byteLength = workspaceBytes n
  logitsSize : logits.byteLength = logitsBytes n

theorem runtime_words_eval (length : s "n" = .u64 n) :
    (runtimeLayout (v "n")).words.eval s ctx =
      some (.u64 (BitVec.ofNat 64 ((layout n.toNat).words))) := by
  simp [runtimeLayout, layout, v, lit, AExpr.eval, length, Value.localValue,
    Value.arithmetic, ArithmeticOp.evalUInt, BitVec.ofNat_add, BitVec.ofNat_mul]

theorem dimensions_eval (weights tokens workspace logits : Mem) (n : BitVec 64) :
    dimensionsOK.eval (arguments weights tokens workspace logits n).store ctx =
      some (decide (0 < n.toNat ∧ n.toNat ≤ maxPositions ∧
        BitVec.ofNat 64 weights.byteLength = BitVec.ofNat 64 weightBytes ∧
        BitVec.ofNat 64 tokens.byteLength = BitVec.ofNat 64 (tokenBytes n.toNat) ∧
        BitVec.ofNat 64 workspace.byteLength = BitVec.ofNat 64 (workspaceBytes n.toNat) ∧
        BitVec.ofNat 64 logits.byteLength = BitVec.ofNat 64 (logitsBytes n.toNat))) := by
  have words := runtime_words_eval (ctx := ctx)
    (show (arguments weights tokens workspace logits n).store "n" = .u64 n from rfl)
  simp only [dimensionsOK, List.foldr, BExpr.eval, lt, AExpr.eval, words,
    bind, Option.bind_some]
  simp [lit, v, AExpr.eval,
    arguments, program, parameters, ABIArguments.store, Values.toList, Value.ofTyped,
    State.bind, State.update, Value.localValue, Value.eqBits, Value.le,
    Value.arithmetic, ArithmeticOp.evalUInt, tokenBytes, workspaceBytes, logitsBytes,
    BitVec.ofNat_mul, maxPositions,
    Nat.pos_iff_ne_zero, vocabularySize, BitVec.mul_comm, BitVec.mul_assoc]

theorem dimensions_checked
    (wellFormed : (arguments weights tokens workspace logits n).WellFormed)
    (accepted : dimensionsOK.eval (arguments weights tokens workspace logits n).store ctx = some true) :
    Dimensions weights tokens workspace logits n.toNat := by
  rw [dimensions_eval] at accepted
  obtain ⟨positive, bounded, hw, ht, hs, hl⟩ := of_decide_eq_true (Option.some.inj accepted)
  have valid : ValidLength n.toNat := ⟨positive, bounded⟩
  have bounds := sizes_bounded valid
  have sizes := wellFormed.2.2.1
  have inputBounds : weights.byteLength < 2^64 ∧ tokens.byteLength < 2^64 ∧
      workspace.byteLength < 2^64 ∧ logits.byteLength < 2^64 := by
    simp only [arguments, ABIArguments.memories, Values.toList, Value.ofTyped,
      List.filterMap_cons, List.filterMap_nil] at sizes
    exact ⟨sizes weights (by simp), sizes tokens (by simp),
      sizes workspace (by simp), sizes logits (by simp)⟩
  refine ⟨valid, ?_, ?_, ?_, ?_⟩
  · have := congrArg BitVec.toNat hw
    simpa [Nat.mod_eq_of_lt inputBounds.1, Nat.mod_eq_of_lt bounds.1] using this
  · have := congrArg BitVec.toNat ht
    simpa [Nat.mod_eq_of_lt inputBounds.2.1, Nat.mod_eq_of_lt bounds.2.1] using this
  · have := congrArg BitVec.toNat hs
    simpa [Nat.mod_eq_of_lt inputBounds.2.2.1, Nat.mod_eq_of_lt bounds.2.2.1] using this
  · have := congrArg BitVec.toNat hl
    simpa [Nat.mod_eq_of_lt inputBounds.2.2.2, Nat.mod_eq_of_lt bounds.2.2.2] using this

end CatenaLean.Models.Qwen3.Proofs
