import CatenaLean.Certification

namespace CatenaLean.Models.SmolLM2

/-! Configuration from HuggingFaceTB/SmolLM2-135M/config.json:
https://huggingface.co/HuggingFaceTB/SmolLM2-135M/blob/main/config.json
This is the base model, with tied embeddings, no projection biases, no dropout,
and noninterleaved RoPE. Weights are supplied by the caller, not downloaded. -/

def hiddenSize : Nat := 576
def intermediateSize : Nat := 1536
def queryHeads : Nat := 9
def kvHeads : Nat := 3
def headDim : Nat := 64
def layerCount : Nat := 30
def vocabularySize : Nat := 49152
def maxPositions : Nat := 8192
def ropeTheta : Nat := 100000
/-- Nearest binary32 encoding of 1e-5. -/
def epsilonBits : Nat := 0x3727c5ac

def embeddingSize : Nat := vocabularySize * hiddenSize
/-- Per-layer checkpoint packing: input norm, Q, K, V, O, post-attention norm,
gate, up, down. Each matrix is stored [out, in]. -/
def layerSize : Nat := 2 * hiddenSize + 2 * hiddenSize * hiddenSize +
  2 * (kvHeads * headDim) * hiddenSize + 3 * intermediateSize * hiddenSize

def parameterCount : Nat := embeddingSize + layerCount * layerSize + hiddenSize

/-- Supported runtime lengths for full-prompt single-sequence inference.
No padding, cache, tokenizer, or sampling is included. -/
def ValidLength (n : Nat) : Prop := 0 < n ∧ n ≤ maxPositions
instance : Decidable (ValidLength n) := inferInstanceAs (Decidable (0 < n ∧ n ≤ maxPositions))

/-- Offsets in 32-bit words: packed weights, uint32 token IDs, then binary32
scratch and logits, all in one little-endian byte arena. -/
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
  let key := query + n * hiddenSize
  let value := key + n * kvHeads * headDim
  let attended := value + n * kvHeads * headDim
  let projected := attended + n * hiddenSize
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

end CatenaLean.Models.SmolLM2
