import Qwen3.Proofs.ForwardState

namespace CatenaLean.Models.Qwen3.Proofs
namespace Forward
open Stdlib.TiledMatmul
set_option maxRecDepth 8192

theorem embedding_launch (b : Buffers env rows initial)
    (lengthEq : entry "n" = .u64 (BitVec.ofNat 64 rows))
    (original : Resource) (own : Own initial original) (memoryEq : original.memory = initial)
    (enough : reserve+launchBudget ≤ original.credits)
    (contents : Nat → Nat → BitVec 8) (validated : TokensValid contents rows)
    (tokenCells : ∀ row, row < rows → ∀ i, i < 4 →
      ∃ share, initial ⟨.global, b.tokens, BitVec.ofNat 64 (row*4+i), 0⟩ = some ⟨contents row i, share⟩) :
    CommandDerives scale Stdlib.functions env none (fun s r => s = entry ∧ r = original)
      (embedding (v "n") (runtimeLayout (v "n"))) (Ready initial entry reserve) R := by
  have positive := b.length.1
  have bounded := b.length.2
  simp only [maxPositions] at bounded
  have checked := Embedding.host (caller := entry) (n := v "n") (l := runtimeLayout (v "n"))
    (base := 0) (rows := rows) (R := R)
    (by simp [hiddenSize]; omega) (by simp [hiddenSize]; omega)
    (by simp [v, lit, AExpr.eval, lengthEq, Value.localValue, Value.arithmetic, ArithmeticOp.evalUInt, BitVec.ofNat_mul])
    (fun _ _ => rfl) (by intro x hx; simp [v, AExpr.reads] at hx; subst x; decide)
    rfl (fun _ _ => rfl) (by simp [runtimeLayout, lit, AExpr.reads])
    b.tokenBinding b.weightBinding b.workspaceBinding b.tokensWorkspace b.weightsWorkspace
    (by simp [hiddenSize]; omega) original own.1 own.2.1 (own.full b.full) contents validated
    (fun row hr i hi => by rw [memoryEq]; exact tokenCells row hr i hi)
    (fun word hw i hi => by
      simpa [Linear.globalWord] using own.present (b.weightPresent word (by
      have bound : embeddingWords ≤ weightWords := by decide
      omega) i hi))
    (fun word hw i hi => own.present (b.workspacePresent word (by
      simp [layout, hiddenSize, querySize, queryHeads, kvSize, kvHeads, headDim, intermediateSize] at hw ⊢
      omega) i hi))
  refine CommandDerives.consequence (fun _ _ h => h) checked ?_ (fun _ _ h => h)
  rintro s r ⟨rfl, valid, free, shape, credits⟩
  exact ⟨Unchanged.update Unchanged.refl (by simp), own.preserve valid free shape, by omega⟩

end Forward
end CatenaLean.Models.Qwen3.Proofs
