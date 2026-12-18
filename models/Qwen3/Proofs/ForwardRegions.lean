import Qwen3.Proofs.ForwardLinear
import Qwen3.Proofs.ForwardNorm
import Qwen3.Proofs.ForwardElementwise
import Qwen3.Proofs.ForwardAttention

namespace CatenaLean.Models.Qwen3.Proofs
namespace Forward
open Stdlib.TiledMatmul

inductive Slot where
  | hidden | normalized | query | key | value | attended | projected | gate | up

def Slot.get (slot : Slot) (l : Layout α) : α := match slot with
  | .hidden => l.hidden | .normalized => l.normalized | .query => l.query
  | .key => l.key | .value => l.value | .attended => l.attended
  | .projected => l.projected | .gate => l.gate | .up => l.up

def workspaceRegion (b : Buffers env rows initial) (lengthEq : entry "n" = .u64 (BitVec.ofNat 64 rows))
    (slot : Slot) (count : Nat) (inside : slot.get (layout rows)+count ≤ (layout rows).words) :
    Region env initial entry (scratch (slot.get (runtimeLayout (v "n")))) count :=
  b.workspaceRegion
    (by cases slot <;> simp [Slot.get, runtimeLayout, ParameterExpr, lit, v])
    (by cases slot <;> simp [Slot.get, runtimeLayout, layout, v, lit, AExpr.eval, lengthEq,
      Value.localValue, Value.arithmetic, ArithmeticOp.evalUInt, BitVec.ofNat_add, BitVec.ofNat_mul]) inside

def layerTensor (offset : Nat) : Tensor := tensor "weights"
  (.add (.add (lit embeddingWords) (.mul (v "layer") (lit layerWeights.words))) (lit offset))

def layerRegion (b : Buffers env rows initial)
    (layerEq : entry "layer" = .u64 (BitVec.ofNat 64 layer)) (layerBound : layer < layerCount)
    (offset count : Nat) (inside : offset+count ≤ layerWeights.words) :
    Region env initial entry (layerTensor offset) count :=
  b.weightRegion (base := embeddingWords+layer*layerWeights.words+offset)
    (by simp [layerTensor, ParameterExpr, tensor, lit, v])
    (by simp [layerTensor, tensor, v, lit, AExpr.eval, layerEq,
      Value.localValue, Value.arithmetic, ArithmeticOp.evalUInt, BitVec.ofNat_add, BitVec.ofNat_mul])
    (by
      have h := layer_region_bound layerBound inside
      have bound : finalNormOffset ≤ weightWords := by decide
      omega)

end Forward
end CatenaLean.Models.Qwen3.Proofs
