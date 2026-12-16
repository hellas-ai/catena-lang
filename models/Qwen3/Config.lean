import CatenaLean.Certification

namespace CatenaLean.Models.Qwen3

/-! Qwen/Qwen3-0.6B, pinned configuration:
https://huggingface.co/Qwen/Qwen3-0.6B/blob/167b8104f88905a951069f5f95f9776908da5f68/config.json
Dense decoder with tied embeddings, bias-free projections, per-head Q/K RMSNorm,
and noninterleaved RoPE. Caller supplies weights; verification downloads none.
Arithmetic is the same F32 reference convention as the SmolLM2 program. -/

def hiddenSize : Nat := 1024
def intermediateSize : Nat := 3072
def queryHeads : Nat := 16
def kvHeads : Nat := 8
def headDim : Nat := 128
def querySize : Nat := queryHeads * headDim
def layerCount : Nat := 28
def vocabularySize : Nat := 151936
def maxPositions : Nat := 40960
def ropeTheta : Nat := 1000000
/-- Nearest binary32 encoding of 1e-6. -/
def epsilonBits : Nat := 0x358637bd

def embeddingSize : Nat := vocabularySize * hiddenSize
/-- Per-layer packing: input norm, Q, K, V, O, post-attention norm,
gate, up, down, Q norm, K norm. Matrices are [out, in]; Q/K norm weights
have headDim entries each, shared across heads. -/
def layerSize : Nat := 2 * hiddenSize + 2 * querySize * hiddenSize +
  2 * (kvHeads * headDim) * hiddenSize + 3 * intermediateSize * hiddenSize +
  2 * headDim

def parameterCount : Nat := embeddingSize + layerCount * layerSize + hiddenSize

/-- Supported runtime lengths for full-prompt single-sequence inference.
No padding, cache, tokenizer, or sampling is included. -/
def ValidLength (n : Nat) : Prop := 0 < n ∧ n ≤ maxPositions
instance : Decidable (ValidLength n) := inferInstanceAs (Decidable (0 < n ∧ n ≤ maxPositions))

/-- Offsets in 32-bit words for packed weights, tokens, scratch, and logits. -/
structure Layout (α : Type := Nat) where
  tokens : α
  hidden : α
  normalized : α
  query : α
  key : α
  value : α
  attended : α
  projected : α
  gate : α
  up : α
  scores : α
  logits : α
  words : α

def layout (n : Nat) : Layout := Id.run do
  let tokens := parameterCount
  let hidden := tokens + n
  let normalized := hidden + n * hiddenSize
  let query := normalized + n * hiddenSize
  let key := query + n * querySize
  let value := key + n * kvHeads * headDim
  let attended := value + n * kvHeads * headDim
  let projected := attended + n * querySize
  let gate := projected + n * hiddenSize
  let up := gate + n * intermediateSize
  let scores := up + n * intermediateSize
  let logits := scores + n
  return ⟨tokens, hidden, normalized, query, key, value, attended, projected,
    gate, up, scores, logits, logits + n * vocabularySize⟩

def arenaBytes (n : Nat) := 4 * (layout n).words

/-- Current stage kernels are scalar: each launch gives one participant the arena. -/
def forwardGrid : Grid := ⟨1, 1⟩
def forwardMemory : MemoryEnv := fun x => if x = "arena" then some (.global, "arena") else none

def modelParameters : List Parameter := [⟨"g", .grid⟩, ⟨"arena", .buffer⟩, ⟨"n", .u64⟩]

end CatenaLean.Models.Qwen3
