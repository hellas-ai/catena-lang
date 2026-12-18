import CatenaLean.Stdlib

namespace CatenaLean.Models.Qwen3

/-- Qwen/Qwen3-0.6B architecture. Checkpoint values are runtime inputs.
Widths are deliberately independent: query width is twice hidden width. -/
def hiddenSize : Nat := 1024
def intermediateSize : Nat := 3072
def queryHeads : Nat := 16
def kvHeads : Nat := 8
def headDim : Nat := 128
def querySize : Nat := queryHeads * headDim
def kvSize : Nat := kvHeads * headDim
def layerCount : Nat := 28
def vocabularySize : Nat := 151936
def maxPositions : Nat := 40960
def ropeTheta : Nat := 1000000
/-- Nearest binary32 representation of 1e-6. -/
def epsilonBits : Nat := 0x358637bd

/-- Row-major F32 checkpoint packing, in words. Q/K norm vectors each have
headDim entries and are shared across the corresponding heads. -/
structure LayerWeights where
  inputNorm : Nat
  query : Nat
  key : Nat
  value : Nat
  output : Nat
  queryNorm : Nat
  keyNorm : Nat
  postNorm : Nat
  gate : Nat
  up : Nat
  down : Nat
  words : Nat
  deriving Repr, DecidableEq

def layerWeights : LayerWeights := Id.run do
  let inputNorm := 0
  let query := inputNorm + hiddenSize
  let key := query + querySize * hiddenSize
  let value := key + kvSize * hiddenSize
  let output := value + kvSize * hiddenSize
  let queryNorm := output + hiddenSize * querySize
  let keyNorm := queryNorm + headDim
  let postNorm := keyNorm + headDim
  let gate := postNorm + hiddenSize
  let up := gate + intermediateSize * hiddenSize
  let down := up + intermediateSize * hiddenSize
  return ⟨inputNorm, query, key, value, output, queryNorm, keyNorm, postNorm,
    gate, up, down, down + hiddenSize * intermediateSize⟩

def embeddingWords : Nat := vocabularySize * hiddenSize
def finalNormOffset : Nat := embeddingWords + layerCount * layerWeights.words
def weightWords : Nat := finalNormOffset + hiddenSize
def weightBytes : Nat := 4 * weightWords

/-- Workspace offsets in F32 words. Attention keeps its online softmax state
in registers and its dot-product reduction in per-block shared memory. -/
structure Layout (α : Type := Nat) where
  hidden : α
  normalized : α
  query : α
  key : α
  value : α
  attended : α
  projected : α
  gate : α
  up : α
  words : α
  deriving Repr, DecidableEq

def layout (n : Nat) : Layout := Id.run do
  let hidden := 0
  let normalized := hidden + n * hiddenSize
  let query := normalized + n * hiddenSize
  let key := query + n * querySize
  let value := key + n * kvSize
  let attended := value + n * kvSize
  let projected := attended + n * querySize
  let gate := projected + n * hiddenSize
  let up := gate + n * intermediateSize
  let words := up + n * intermediateSize
  return ⟨hidden, normalized, query, key, value, attended, projected, gate, up,
    words⟩

def workspaceBytes (n : Nat) : Nat := 4 * (layout n).words
def tokenBytes (n : Nat) : Nat := 4 * n
def logitsBytes (n : Nat) : Nat := 4 * n * vocabularySize
def ValidLength (n : Nat) : Prop := 0 < n ∧ n ≤ maxPositions

/-- All four allocations are returned, including on failure: the native ABI
consumes input allocations and frees any not named in memory outputs. -/
def parameters : List Parameter :=
  [⟨"weights", .mem⟩, ⟨"tokens", .mem⟩, ⟨"workspace", .mem⟩,
   ⟨"logits", .mem⟩, ⟨"n", .u64⟩]

end CatenaLean.Models.Qwen3
