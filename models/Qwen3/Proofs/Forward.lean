import Qwen3.Proofs.DecoderLoop
import Qwen3.Proofs.ForwardEmbedding

namespace CatenaLean.Models.Qwen3.Proofs
namespace Forward
open Stdlib.TiledMatmul
set_option maxRecDepth 65536
set_option maxHeartbeats 2000000

def forwardBudget : Nat := 28*layerBudget+3*launchBudget

def finalCommands : List Stmt := [
  rmsNorm (v "n") hiddenSize (scratch (runtimeLayout (v "n")).hidden)
    (scratch (runtimeLayout (v "n")).hidden) (tensor "weights" (lit finalNormOffset)),
  linear (v "n") hiddenSize vocabularySize (scratch (runtimeLayout (v "n")).hidden)
    (tensor "logits") (tensor "weights")]

theorem final_stages (b : Buffers env rows initial)
    (lengthEq : entry "n" = .u64 (BitVec.ofNat 64 rows)) :
    CommandDerives scale Stdlib.functions env none (Ready initial entry (reserve+2*launchBudget))
      (sequence finalCommands) (Ready initial entry reserve) R := by
  have positive := b.length.1
  have bounded := b.length.2
  simp only [maxPositions] at bounded
  apply stages (codes := finalCommands)
  intro code member budget
  simp only [finalCommands, List.mem_cons, List.not_mem_nil, or_false] at member
  rcases member with rfl | rfl
  · exact norm_launch b (by decide) (by decide) positive (by simp [maxPositions]; omega)
      (by simp [ParameterExpr, v]) (by simp [v, AExpr.eval, lengthEq, Value.localValue])
      (workspaceRegion b lengthEq .hidden (rows*hiddenSize) (by
        simp [Slot.get, layout, hiddenSize, querySize, queryHeads, kvSize, kvHeads, headDim, intermediateSize]; omega))
      (workspaceRegion b lengthEq .hidden (rows*hiddenSize) (by
        simp [Slot.get, layout, hiddenSize, querySize, queryHeads, kvSize, kvHeads, headDim, intermediateSize]; omega))
      (b.weightRegion (base := finalNormOffset) (by trivial) rfl (by exact Nat.le_refl _))
      (by decide) (Or.inl ⟨rfl, rfl⟩) b.weightsWorkspace
  · exact linear_launch b lengthEq (by decide) (by decide) (by exact Nat.le_refl _)
      (workspaceRegion b lengthEq .hidden (rows*hiddenSize) (by
        simp [Slot.get, layout, hiddenSize, querySize, queryHeads, kvSize, kvHeads, headDim, intermediateSize]; omega))
      b.logitsRegion
      (b.weightRegion (base := 0) (by trivial) rfl (by decide))
      (by decide) (Or.inl b.workspaceLogits) b.weightsLogits

/-- Full successful forward command, including the actual host layer loop. -/
theorem derives (b : Buffers env rows initial)
    (lengthEq : entry "n" = .u64 (BitVec.ofNat 64 rows))
    (original : Resource) (own : Own initial original) (memoryEq : original.memory = initial)
    (enough : forwardBudget ≤ original.credits)
    (contents : Nat → Nat → BitVec 8) (validated : TokensValid contents rows)
    (tokenCells : ∀ row, row < rows → ∀ i, i < 4 →
      ∃ share, initial ⟨.global, b.tokens, BitVec.ofNat 64 (row*4+i), 0⟩ = some ⟨contents row i, share⟩) :
    CommandDerives scale Stdlib.functions env none (fun s r => s = entry ∧ r = original)
      forwardCode (AfterLayers initial entry 0) R := by
  have embedding := embedding_launch (reserve := 28*layerBudget+2*launchBudget) (R := R)
    b lengthEq original own memoryEq (by unfold forwardBudget at enough; omega)
    contents validated tokenCells
  apply CommandDerives.seq embedding
  apply CommandDerives.pointwise
  rintro s r ⟨keep, own', enough'⟩
  have nEq := (keep "n" (by decide)).trans lengthEq
  apply CommandDerives.seq (Q := AfterLayers initial entry (2*launchBudget))
  · have loop := decoder_loop (reserve := 2*launchBudget) (R := R) b nEq
    refine CommandDerives.consequence ?_ loop ?_ (fun _ _ h => h)
    · rintro s' r' ⟨rfl, rfl⟩; exact ⟨rfl, own', enough'⟩
    · rintro s' r' ⟨kept, own'', enough''⟩
      exact ⟨keep.trans kept (by simp) (fun _ h => h), own'', enough''⟩
  · apply CommandDerives.pointwise
    rintro s' r' ⟨kept, own'', enough''⟩
    have nEq' := (kept "n" (by decide)).trans lengthEq
    have final := final_stages (reserve := 0) (R := R) b nEq'
    refine CommandDerives.consequence ?_ final ?_ (fun _ _ h => h)
    · rintro s'' r'' ⟨rfl, rfl⟩; exact ⟨Unchanged.refl, own'', by simpa using enough''⟩
    · rintro s'' r'' ⟨keepFinal, ownFinal, enoughFinal⟩
      exact ⟨kept.trans keepFinal (fun _ h => h) (by simp), ownFinal, enoughFinal⟩

end Forward
end CatenaLean.Models.Qwen3.Proofs
