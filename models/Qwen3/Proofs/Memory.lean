import Qwen3.Program

namespace CatenaLean.Models.Qwen3.Proofs

/-- Mathematical half-open word regions used by the executable layout. -/
def workspaceRegions (n : Nat) : List (Nat × Nat) :=
  let l := layout n
  [(l.hidden, n * hiddenSize), (l.normalized, n * hiddenSize),
   (l.query, n * querySize), (l.key, n * kvSize), (l.value, n * kvSize),
   (l.attended, n * querySize), (l.projected, n * hiddenSize),
   (l.gate, n * intermediateSize), (l.up, n * intermediateSize)]

theorem workspace_words (n : Nat) : (layout n).words = n * 15360 := by
  simp [layout, hiddenSize, intermediateSize, querySize, kvSize, queryHeads,
    kvHeads, headDim]
  omega

theorem sizes_bounded (valid : ValidLength n) :
    weightBytes < 2^64 ∧ tokenBytes n < 2^64 ∧
    workspaceBytes n < 2^64 ∧ logitsBytes n < 2^64 := by
  have hn : n ≤ 40960 := valid.2
  simp [weightBytes, weightWords, finalNormOffset, embeddingWords, layerWeights,
    layerCount, hiddenSize, intermediateSize, querySize, kvSize, queryHeads,
    kvHeads, headDim, vocabularySize, tokenBytes, workspaceBytes, workspace_words,
    logitsBytes]
  omega

theorem workspace_region_bound (member : (base, count) ∈ workspaceRegions n) :
    base + count ≤ (layout n).words := by
  simp [workspaceRegions, layout, hiddenSize, intermediateSize, querySize, kvSize,
    queryHeads, kvHeads, headDim] at member ⊢
  rcases member with h | h | h | h | h | h | h | h | h <;>
    obtain ⟨rfl, rfl⟩ := h <;> omega

/-- Every distinct workspace region is disjoint; no buffer-wide wrapping is
used to conceal overlaps between intermediates. -/
theorem workspace_regions_ordered (n : Nat) :
    (workspaceRegions n).Pairwise (fun a b => a.1 + a.2 ≤ b.1) := by
  simp [workspaceRegions, layout, hiddenSize, intermediateSize, querySize, kvSize,
    queryHeads, kvHeads, headDim, List.pairwise_cons]
  omega

theorem word_byte_bound (within : index < count) (byteBound : byte < 4)
    (region : base + count ≤ words) :
    (base + index) * 4 + byte < words * 4 := by omega

/-- Bridge the executable wrapping arithmetic to the mathematical byte offset.
The region bounds establish that the final word and byte arithmetic does not wrap. -/
theorem address_eval {memory : MemRef} (t : Tensor) (index : AExpr) (byte : Nat)
    (baseEval : t.offset.eval s ctx = some (.u64 (BitVec.ofNat 64 base)))
    (indexEval : index.eval s ctx = some (.u64 (BitVec.ofNat 64 i)))
    (binding : env t.memory = some (.global, memory)) :
    (address t index byte).eval env s ctx =
      some ⟨.global, memory, BitVec.ofNat 64 ((base + i) * 4 + byte), 0⟩ := by
  simp [address, Location.eval, AExpr.eval, baseEval, indexEval, binding, lit,
    Value.arithmetic, ArithmeticOp.evalUInt, BitVec.ofNat_add, BitVec.ofNat_mul]

theorem address_index_bound (within : i < count) (byteBound : byte < 4)
    (region : base + count ≤ words) (bounded : words * 4 < 2^64) :
    (BitVec.ofNat 64 ((base + i) * 4 + byte)).toNat < words * 4 := by
  have h := word_byte_bound within byteBound region
  simpa [Nat.mod_eq_of_lt (Nat.lt_trans h bounded)] using h

theorem matrix_index_bound {row rows col width : Nat} (rowBound : row < rows) (colBound : col < width) :
    row * width + col < rows * width := by
  have h := Nat.mul_le_mul_right width (Nat.succ_le_of_lt rowBound)
  simp only [Nat.succ_mul] at h
  omega

theorem grouped_head_bound (headBound : head < queryHeads) :
    head / (queryHeads / kvHeads) < kvHeads := by
  simp [queryHeads, kvHeads] at headBound ⊢
  omega

theorem weight_count : weightWords = 596049920 := by decide

theorem layer_region_bound (layerBound : layer < layerCount)
    (offsetBound : offset + count ≤ layerWeights.words) :
    embeddingWords + layer * layerWeights.words + offset + count ≤ finalNormOffset := by
  have h := Nat.mul_le_mul_right layerWeights.words (Nat.succ_le_of_lt layerBound)
  simp only [Nat.succ_mul] at h
  unfold finalNormOffset
  omega

/-- Different output elements have disjoint four-byte writes. -/
theorem different_word_bytes (different : i ≠ j) (aBound : a < 4) (bBound : b < 4) :
    (base + i) * 4 + a ≠ (base + j) * 4 + b := by omega

theorem launch_bounds (positive : 0 < count) (bounded : count ≤ maxPositions * vocabularySize) :
    0 < (count + 127) / 128 ∧ ((count + 127) / 128) * 128 < 2^64 := by
  have h := Nat.div_mul_le_self (count + 127) 128
  simp [maxPositions, vocabularySize] at bounded
  omega

/-- RMSNorm's strided columns have one writer, including the final partial chunk. -/
theorem strided_column_unique {chunk chunk' lane lane' : Nat}
    (left : lane < 128) (right : lane' < 128)
    (same : chunk * 128 + lane = chunk' * 128 + lane') :
    chunk = chunk' ∧ lane = lane' := by omega

/-- Flattening (query position, query head) into blocks covers every output row. -/
theorem attention_block_bounds {block : Nat} (inside : block < n * queryHeads) :
    block / queryHeads < n ∧ block % queryHeads < queryHeads := by
  simp [queryHeads] at inside ⊢
  omega

theorem attention_output_index (block lane : Nat) :
    (block / queryHeads) * querySize + (block % queryHeads) * headDim + lane =
      block * headDim + lane := by
  simp [queryHeads, querySize, headDim]
  omega

/-- Each attention block/lane owns a distinct output channel. -/
theorem attention_output_unique {block block' lane lane' : Nat}
    (left : lane < headDim) (right : lane' < headDim)
    (same : block * headDim + lane = block' * headDim + lane') :
    block = block' ∧ lane = lane' := by
  simp [headDim] at left right same
  omega

theorem tiled_grid_bounds (valid : ValidLength n) {output : Nat}
    (positive : 0 < output) (bounded : output ≤ vocabularySize) :
    0 < ((n + 15) / 16) * ((output + 15) / 16) ∧
      (((n + 15) / 16) * ((output + 15) / 16)) * 256 < 2^64 := by
  have hn : n ≤ 40960 := valid.2
  have hp := valid.1
  have ho : output ≤ 151936 := bounded
  have rows : (n + 15) / 16 ≤ 2560 := by omega
  have cols : (output + 15) / 16 ≤ 9496 := by omega
  have blocks := Nat.mul_le_mul rows cols
  exact ⟨Nat.mul_pos (by omega) (by omega), by omega⟩

end CatenaLean.Models.Qwen3.Proofs
