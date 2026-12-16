import CatenaLean.Logic.Access
import Qwen3.Program

namespace CatenaLean.Models.Qwen3.Internal

/-- Full permission to a caller-allocated byte arena. No assumption about its
contents: weights, tokens, outputs and scratch may contain arbitrary bytes. -/
structure Own (scale : PermissionScale) (arena : MemRef) (span : Nat) (r : Resource) : Prop where
  valid : r.Valid scale
  tokenFree : r.TokenFree
  cells : ∀ i : BitVec 64, i.toNat < span →
    ∃ byte, r.memory ⟨.global, arena, i, 0⟩ = some ⟨byte, scale.denominator⟩

theorem Own.write (h : Own scale arena span r) : Own scale arena span (r.write a byte scale) := by
  refine ⟨Resource.write_valid h.valid, h.tokenFree, ?_⟩
  intro i hi
  by_cases eq : (⟨.global, arena, i, 0⟩ : Address) = a
  · exact ⟨byte, by simp [Resource.write, OwnedMemory.update, eq]⟩
  · obtain ⟨old, found⟩ := h.cells i hi
    exact ⟨old, by simpa [Resource.write, OwnedMemory.update, eq] using found⟩

theorem Own.credits (h : Own scale arena span r) (k : Nat) :
    Own scale arena span {r with credits := k} := ⟨Resource.valid_credits h.valid k, h.tokenFree, h.cells⟩

/-- A proof-only worst-case budget: a u64 counted loop takes at most 2^64-1
iterations, even when its bound is computed at runtime. Credits are not executed. -/
def credits : Stmt → Nat
  | .parallelFor _ body _ => credits body
  | .seq a b => credits a + credits b
  | .ifThenElse _ a b => Nat.max (credits a) (credits b)
  | .whileDo (.not (.le _ (.var _))) body => (2^64 - 1) * (credits body + 1)
  | _ => 0

theorem arenaBytes_affine : arenaBytes 0 + n * (arenaBytes 1 - arenaBytes 0) = arenaBytes n := by
  simp [arenaBytes, layout, parameterCount, embeddingSize,
    layerSize, hiddenSize, intermediateSize, querySize, queryHeads, kvHeads, headDim, vocabularySize, layerCount]
  omega

theorem arena_boundsFor (valid : ValidLength n) : 0 < arenaBytes n ∧ arenaBytes n < 2^64 := by
  have hn : n ≤ 40960 := valid.2
  simp [arenaBytes, layout, parameterCount, embeddingSize, layerSize, hiddenSize,
    intermediateSize, querySize, queryHeads, kvHeads, headDim, vocabularySize, layerCount]
  omega

/-- The runtime expression is modular; its checked length bound makes the
result equal to the mathematical arena extent. -/
theorem requiredBytes_eval (length : s "n" = .u64 n) :
    requiredBytes.eval s ctx = some (.u64 (BitVec.ofNat 64 (arenaBytes n.toNat))) := by
  have word : n = BitVec.ofNat 64 n.toNat := by simp
  simp only [requiredBytes, lit, AExpr.eval, length, Value.localValue,
    Value.arithmetic, ArithmeticOp.evalUInt, bind, Option.bind_some, Option.map_some]
  rw [word, ← BitVec.ofNat_mul, ← BitVec.ofNat_add, arenaBytes_affine]
  simp


end CatenaLean.Models.Qwen3.Internal
