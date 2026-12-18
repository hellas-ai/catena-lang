import Qwen3.Proofs.ForwardRegions

namespace CatenaLean.Models.Qwen3.Proofs
namespace Forward
open Stdlib.TiledMatmul
set_option maxRecDepth 65536
set_option maxHeartbeats 2000000

theorem stages
    (proofs : ∀ code, code ∈ codes → ∀ budget,
      CommandDerives scale Stdlib.functions env none (Ready initial entry (budget+launchBudget))
        code (Ready initial entry budget) R) :
    CommandDerives scale Stdlib.functions env none (Ready initial entry (reserve+codes.length*launchBudget))
      (sequence codes) (Ready initial entry reserve) R := by
  induction codes with
  | nil => simpa [sequence] using (CommandDerives.sequential (c := .skip) trivial (Derives.skip (P := Ready initial entry reserve)))
  | cons first rest ih =>
    have head := proofs first (by simp) (reserve+rest.length*launchBudget)
    have tail := ih (fun code member => proofs code (List.mem_cons_of_mem _ member))
    simpa [sequence, Nat.add_mul, Nat.add_assoc] using CommandDerives.seq head tail

def decoderCommands (n : AExpr) (l : Layout AExpr) : List Stmt :=
  let base := .add (lit embeddingWords) (.mul (v "layer") (lit layerWeights.words))
  let w := fun offset => tensor "weights" (.add base (lit offset))
  [
    rmsNorm n hiddenSize (scratch l.hidden) (scratch l.normalized) (w layerWeights.inputNorm),
    linear n hiddenSize querySize (scratch l.normalized) (scratch l.query) (w layerWeights.query),
    linear n hiddenSize kvSize (scratch l.normalized) (scratch l.key) (w layerWeights.key),
    linear n hiddenSize kvSize (scratch l.normalized) (scratch l.value) (w layerWeights.value),
    rmsNorm (.mul n (lit queryHeads)) headDim (scratch l.query) (scratch l.query) (w layerWeights.queryNorm),
    rmsNorm (.mul n (lit kvHeads)) headDim (scratch l.key) (scratch l.key) (w layerWeights.keyNorm),
    rope n queryHeads (scratch l.query), rope n kvHeads (scratch l.key),
    attention n l,
    linear n querySize hiddenSize (scratch l.attended) (scratch l.projected) (w layerWeights.output),
    residual n (scratch l.projected) (scratch l.hidden),
    rmsNorm n hiddenSize (scratch l.hidden) (scratch l.normalized) (w layerWeights.postNorm),
    linear n hiddenSize intermediateSize (scratch l.normalized) (scratch l.gate) (w layerWeights.gate),
    linear n hiddenSize intermediateSize (scratch l.normalized) (scratch l.up) (w layerWeights.up),
    feedForwardGate n l,
    linear n intermediateSize hiddenSize (scratch l.gate) (scratch l.projected) (w layerWeights.down),
    residual n (scratch l.projected) (scratch l.hidden)]

/-- All seventeen launches in one decoder layer, with shared buffer ownership
and the layer's runtime weight offsets preserved between launches. -/
theorem decoder_layer (b : Buffers env rows initial)
    (lengthEq : entry "n" = .u64 (BitVec.ofNat 64 rows))
    (layerEq : entry "layer" = .u64 (BitVec.ofNat 64 layer)) (layerBound : layer < layerCount) :
    CommandDerives scale Stdlib.functions env none (Ready initial entry (reserve+17*launchBudget))
      (decoderLayer (v "n") (runtimeLayout (v "n"))) (Ready initial entry reserve) R := by
  have positive := b.length.1
  have bounded := b.length.2
  simp only [maxPositions] at bounded
  unfold decoderLayer
  apply stages (codes := decoderCommands (v "n") (runtimeLayout (v "n")))
  intro code member budget
  simp only [decoderCommands, List.mem_cons, List.not_mem_nil, or_false] at member
  rcases member with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl
  · exact norm_launch b (by decide) (by decide)
      (by omega)
      (by simp [maxPositions] <;> omega)
      (by simp [ParameterExpr, v, lit])
      (by simp [v, lit, AExpr.eval, lengthEq, Value.localValue, Value.arithmetic, ArithmeticOp.evalUInt, BitVec.ofNat_mul])
      (workspaceRegion b lengthEq .hidden ((rows)*hiddenSize) (by simp [Slot.get, layout, hiddenSize, querySize, queryHeads, kvSize, kvHeads, headDim, intermediateSize] <;> omega))
      (workspaceRegion b lengthEq .normalized ((rows)*hiddenSize) (by simp [Slot.get, layout, hiddenSize, querySize, queryHeads, kvSize, kvHeads, headDim, intermediateSize] <;> omega))
      (layerRegion b layerEq layerBound layerWeights.inputNorm (hiddenSize) (by decide)) (by decide)
      (by simp [workspaceRegion, Buffers.workspaceRegion, layerRegion, Buffers.weightRegion, Slot.get, layout, hiddenSize, querySize, queryHeads, kvSize, kvHeads, headDim, intermediateSize] <;> omega) b.weightsWorkspace
  · exact linear_launch b lengthEq (by decide) (by decide) (by decide)
      (workspaceRegion b lengthEq .normalized (rows*hiddenSize) (by simp [Slot.get, layout, hiddenSize, querySize, queryHeads, kvSize, kvHeads, headDim, intermediateSize] <;> omega))
      (workspaceRegion b lengthEq .query (rows*querySize) (by simp [Slot.get, layout, hiddenSize, querySize, queryHeads, kvSize, kvHeads, headDim, intermediateSize] <;> omega))
      (layerRegion b layerEq layerBound layerWeights.query (querySize*hiddenSize) (by decide)) (by decide)
      (by simp [workspaceRegion, Buffers.workspaceRegion, layerRegion, Buffers.weightRegion, Slot.get, layout, hiddenSize, querySize, queryHeads, kvSize, kvHeads, headDim, intermediateSize] <;> omega) b.weightsWorkspace
  · exact linear_launch b lengthEq (by decide) (by decide) (by decide)
      (workspaceRegion b lengthEq .normalized (rows*hiddenSize) (by simp [Slot.get, layout, hiddenSize, querySize, queryHeads, kvSize, kvHeads, headDim, intermediateSize] <;> omega))
      (workspaceRegion b lengthEq .key (rows*kvSize) (by simp [Slot.get, layout, hiddenSize, querySize, queryHeads, kvSize, kvHeads, headDim, intermediateSize] <;> omega))
      (layerRegion b layerEq layerBound layerWeights.key (kvSize*hiddenSize) (by decide)) (by decide)
      (by simp [workspaceRegion, Buffers.workspaceRegion, layerRegion, Buffers.weightRegion, Slot.get, layout, hiddenSize, querySize, queryHeads, kvSize, kvHeads, headDim, intermediateSize] <;> omega) b.weightsWorkspace
  · exact linear_launch b lengthEq (by decide) (by decide) (by decide)
      (workspaceRegion b lengthEq .normalized (rows*hiddenSize) (by simp [Slot.get, layout, hiddenSize, querySize, queryHeads, kvSize, kvHeads, headDim, intermediateSize] <;> omega))
      (workspaceRegion b lengthEq .value (rows*kvSize) (by simp [Slot.get, layout, hiddenSize, querySize, queryHeads, kvSize, kvHeads, headDim, intermediateSize] <;> omega))
      (layerRegion b layerEq layerBound layerWeights.value (kvSize*hiddenSize) (by decide)) (by decide)
      (by simp [workspaceRegion, Buffers.workspaceRegion, layerRegion, Buffers.weightRegion, Slot.get, layout, hiddenSize, querySize, queryHeads, kvSize, kvHeads, headDim, intermediateSize] <;> omega) b.weightsWorkspace
  · exact norm_launch b (by decide) (by decide)
      (by simp [queryHeads] <;> omega)
      (by simp [maxPositions, queryHeads] <;> omega)
      (by simp [ParameterExpr, v, lit])
      (by simp [v, lit, AExpr.eval, lengthEq, Value.localValue, Value.arithmetic, ArithmeticOp.evalUInt, BitVec.ofNat_mul])
      (workspaceRegion b lengthEq .query ((rows*queryHeads)*headDim) (by simp [Slot.get, layout, hiddenSize, querySize, queryHeads, kvSize, kvHeads, headDim, intermediateSize] <;> omega))
      (workspaceRegion b lengthEq .query ((rows*queryHeads)*headDim) (by simp [Slot.get, layout, hiddenSize, querySize, queryHeads, kvSize, kvHeads, headDim, intermediateSize] <;> omega))
      (layerRegion b layerEq layerBound layerWeights.queryNorm (headDim) (by decide)) (by decide)
      (by simp [workspaceRegion, Buffers.workspaceRegion, layerRegion, Buffers.weightRegion, Slot.get, layout, hiddenSize, querySize, queryHeads, kvSize, kvHeads, headDim, intermediateSize] <;> omega) b.weightsWorkspace
  · exact norm_launch b (by decide) (by decide)
      (by simp [kvHeads] <;> omega)
      (by simp [maxPositions, kvHeads] <;> omega)
      (by simp [ParameterExpr, v, lit])
      (by simp [v, lit, AExpr.eval, lengthEq, Value.localValue, Value.arithmetic, ArithmeticOp.evalUInt, BitVec.ofNat_mul])
      (workspaceRegion b lengthEq .key ((rows*kvHeads)*headDim) (by simp [Slot.get, layout, hiddenSize, querySize, queryHeads, kvSize, kvHeads, headDim, intermediateSize] <;> omega))
      (workspaceRegion b lengthEq .key ((rows*kvHeads)*headDim) (by simp [Slot.get, layout, hiddenSize, querySize, queryHeads, kvSize, kvHeads, headDim, intermediateSize] <;> omega))
      (layerRegion b layerEq layerBound layerWeights.keyNorm (headDim) (by decide)) (by decide)
      (by simp [workspaceRegion, Buffers.workspaceRegion, layerRegion, Buffers.weightRegion, Slot.get, layout, hiddenSize, querySize, queryHeads, kvSize, kvHeads, headDim, intermediateSize] <;> omega) b.weightsWorkspace
  · exact rope_launch b lengthEq (by decide) (by decide)
      (workspaceRegion b lengthEq .query (rows*(queryHeads*64)*2) (by simp [Slot.get, layout, hiddenSize, querySize, queryHeads, kvSize, kvHeads, headDim, intermediateSize] <;> omega))
  · exact rope_launch b lengthEq (by decide) (by decide)
      (workspaceRegion b lengthEq .key (rows*(kvHeads*64)*2) (by simp [Slot.get, layout, hiddenSize, querySize, queryHeads, kvSize, kvHeads, headDim, intermediateSize] <;> omega))
  · exact attention_launch b lengthEq
  · exact linear_launch b lengthEq (by decide) (by decide) (by decide)
      (workspaceRegion b lengthEq .attended (rows*querySize) (by simp [Slot.get, layout, hiddenSize, querySize, queryHeads, kvSize, kvHeads, headDim, intermediateSize] <;> omega))
      (workspaceRegion b lengthEq .projected (rows*hiddenSize) (by simp [Slot.get, layout, hiddenSize, querySize, queryHeads, kvSize, kvHeads, headDim, intermediateSize] <;> omega))
      (layerRegion b layerEq layerBound layerWeights.output (hiddenSize*querySize) (by decide)) (by decide)
      (by simp [workspaceRegion, Buffers.workspaceRegion, layerRegion, Buffers.weightRegion, Slot.get, layout, hiddenSize, querySize, queryHeads, kvSize, kvHeads, headDim, intermediateSize] <;> omega) b.weightsWorkspace
  · exact residual_launch b lengthEq
      (workspaceRegion b lengthEq .projected (rows*hiddenSize) (by simp [Slot.get, layout, hiddenSize, querySize, queryHeads, kvSize, kvHeads, headDim, intermediateSize] <;> omega))
      (workspaceRegion b lengthEq .hidden (rows*hiddenSize) (by simp [Slot.get, layout, hiddenSize, querySize, queryHeads, kvSize, kvHeads, headDim, intermediateSize] <;> omega))
      (by simp [workspaceRegion, Buffers.workspaceRegion, layerRegion, Buffers.weightRegion, Slot.get, layout, hiddenSize, querySize, queryHeads, kvSize, kvHeads, headDim, intermediateSize] <;> omega)
  · exact norm_launch b (by decide) (by decide)
      (by omega)
      (by simp [maxPositions] <;> omega)
      (by simp [ParameterExpr, v, lit])
      (by simp [v, lit, AExpr.eval, lengthEq, Value.localValue, Value.arithmetic, ArithmeticOp.evalUInt, BitVec.ofNat_mul])
      (workspaceRegion b lengthEq .hidden ((rows)*hiddenSize) (by simp [Slot.get, layout, hiddenSize, querySize, queryHeads, kvSize, kvHeads, headDim, intermediateSize] <;> omega))
      (workspaceRegion b lengthEq .normalized ((rows)*hiddenSize) (by simp [Slot.get, layout, hiddenSize, querySize, queryHeads, kvSize, kvHeads, headDim, intermediateSize] <;> omega))
      (layerRegion b layerEq layerBound layerWeights.postNorm (hiddenSize) (by decide)) (by decide)
      (by simp [workspaceRegion, Buffers.workspaceRegion, layerRegion, Buffers.weightRegion, Slot.get, layout, hiddenSize, querySize, queryHeads, kvSize, kvHeads, headDim, intermediateSize] <;> omega) b.weightsWorkspace
  · exact linear_launch b lengthEq (by decide) (by decide) (by decide)
      (workspaceRegion b lengthEq .normalized (rows*hiddenSize) (by simp [Slot.get, layout, hiddenSize, querySize, queryHeads, kvSize, kvHeads, headDim, intermediateSize] <;> omega))
      (workspaceRegion b lengthEq .gate (rows*intermediateSize) (by simp [Slot.get, layout, hiddenSize, querySize, queryHeads, kvSize, kvHeads, headDim, intermediateSize] <;> omega))
      (layerRegion b layerEq layerBound layerWeights.gate (intermediateSize*hiddenSize) (by decide)) (by decide)
      (by simp [workspaceRegion, Buffers.workspaceRegion, layerRegion, Buffers.weightRegion, Slot.get, layout, hiddenSize, querySize, queryHeads, kvSize, kvHeads, headDim, intermediateSize] <;> omega) b.weightsWorkspace
  · exact linear_launch b lengthEq (by decide) (by decide) (by decide)
      (workspaceRegion b lengthEq .normalized (rows*hiddenSize) (by simp [Slot.get, layout, hiddenSize, querySize, queryHeads, kvSize, kvHeads, headDim, intermediateSize] <;> omega))
      (workspaceRegion b lengthEq .up (rows*intermediateSize) (by simp [Slot.get, layout, hiddenSize, querySize, queryHeads, kvSize, kvHeads, headDim, intermediateSize] <;> omega))
      (layerRegion b layerEq layerBound layerWeights.up (intermediateSize*hiddenSize) (by decide)) (by decide)
      (by simp [workspaceRegion, Buffers.workspaceRegion, layerRegion, Buffers.weightRegion, Slot.get, layout, hiddenSize, querySize, queryHeads, kvSize, kvHeads, headDim, intermediateSize] <;> omega) b.weightsWorkspace
  · exact gate_launch b lengthEq
      (workspaceRegion b lengthEq .up (rows*intermediateSize) (by simp [Slot.get, layout, hiddenSize, querySize, queryHeads, kvSize, kvHeads, headDim, intermediateSize] <;> omega))
      (workspaceRegion b lengthEq .gate (rows*intermediateSize) (by simp [Slot.get, layout, hiddenSize, querySize, queryHeads, kvSize, kvHeads, headDim, intermediateSize] <;> omega))
      (by simp [workspaceRegion, Buffers.workspaceRegion, layerRegion, Buffers.weightRegion, Slot.get, layout, hiddenSize, querySize, queryHeads, kvSize, kvHeads, headDim, intermediateSize] <;> omega)
  · exact linear_launch b lengthEq (by decide) (by decide) (by decide)
      (workspaceRegion b lengthEq .gate (rows*intermediateSize) (by simp [Slot.get, layout, hiddenSize, querySize, queryHeads, kvSize, kvHeads, headDim, intermediateSize] <;> omega))
      (workspaceRegion b lengthEq .projected (rows*hiddenSize) (by simp [Slot.get, layout, hiddenSize, querySize, queryHeads, kvSize, kvHeads, headDim, intermediateSize] <;> omega))
      (layerRegion b layerEq layerBound layerWeights.down (hiddenSize*intermediateSize) (by decide)) (by decide)
      (by simp [workspaceRegion, Buffers.workspaceRegion, layerRegion, Buffers.weightRegion, Slot.get, layout, hiddenSize, querySize, queryHeads, kvSize, kvHeads, headDim, intermediateSize] <;> omega) b.weightsWorkspace
  · exact residual_launch b lengthEq
      (workspaceRegion b lengthEq .projected (rows*hiddenSize) (by simp [Slot.get, layout, hiddenSize, querySize, queryHeads, kvSize, kvHeads, headDim, intermediateSize] <;> omega))
      (workspaceRegion b lengthEq .hidden (rows*hiddenSize) (by simp [Slot.get, layout, hiddenSize, querySize, queryHeads, kvSize, kvHeads, headDim, intermediateSize] <;> omega))
      (by simp [workspaceRegion, Buffers.workspaceRegion, layerRegion, Buffers.weightRegion, Slot.get, layout, hiddenSize, querySize, queryHeads, kvSize, kvHeads, headDim, intermediateSize] <;> omega)

end Forward
end CatenaLean.Models.Qwen3.Proofs
