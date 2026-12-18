import Qwen3.Proofs.LinearGeometry
import Qwen3.Proofs.HostLaunch

namespace CatenaLean.Models.Qwen3.Proofs
namespace Linear
open Stdlib.TiledMatmul
variable {scratch : MemRef} {input output : Nat}
set_option maxRecDepth 8192
set_option maxHeartbeats 800000

def globalWord (memory : MemRef) (base index byte : Nat) : Address :=
  ⟨.global, memory, BitVec.ofNat 64 ((base+index)*4+byte), 0⟩

/-- The tiled GEMM certificate constructs its permission partition from tensor
regions, for arbitrary runtime weights and arbitrary initial shared bytes. -/
theorem region_certificate
    (gridBound : grid.Bounded) (blocks : grid.blockCount = ((rows+15)/16)*((output+15)/16))
    (lanes : grid.threadsPerBlock = 256) (blockBound : grid.blockCount < 2^32)
    (binding : env "shared" = some (.shared, scratch))
    (srcBinding : env src.memory = some (.global, sourceMem))
    (dstBinding : env dst.memory = some (.global, targetMem))
    (weightBinding : env weights.memory = some (.global, weightMem))
    (inputBound : input ≤ 3072) (outputPositive : 0 < output) (outputBound : output ≤ vocabularySize)
    (rowsBound : rows ≤ maxPositions)
    (runtime : ∀ s, Unchanged locals caller s → ∀ ctx,
      n.eval s ctx = some (.u64 (BitVec.ofNat 64 rows)) ∧
      src.offset.eval s ctx = some (.u64 (BitVec.ofNat 64 sourceBase)) ∧
      dst.offset.eval s ctx = some (.u64 (BitVec.ofNat 64 targetBase)) ∧
      weights.offset.eval s ctx = some (.u64 (BitVec.ofNat 64 weightBase)))
    (separate : sourceMem ≠ targetMem ∨ sourceBase+rows*input ≤ targetBase ∨ targetBase+rows*output ≤ sourceBase)
    (weightsSeparate : weightMem ≠ targetMem)
    (sourceBound : (sourceBase+rows*input)*4 < 2^64)
    (targetBound : (targetBase+rows*output)*4 < 2^64)
    (weightsBound : (weightBase+output*input)*4 < 2^64)
    (original : Resource) (valid : original.Valid scale)
    (full : ∀ a, OwnedCell.amount (original.memory a) = 0 ∨ OwnedCell.amount (original.memory a) = scale.denominator)
    (sourcePresent : ∀ word, word < rows*input → ∀ i, i < 4 →
      OwnedCell.amount (original.memory (globalWord sourceMem sourceBase word i)) ≠ 0)
    (weightPresent : ∀ word, word < output*input → ∀ i, i < 4 →
      OwnedCell.amount (original.memory (globalWord weightMem weightBase word i)) ≠ 0)
    (targetPresent : ∀ word, word < rows*output → ∀ i, i < 4 →
      OwnedCell.amount (original.memory (globalWord targetMem targetBase word i)) ≠ 0)
    (fresh : ∀ a ∈ TileShared.cells scratch grid, original.memory a = none) (initial : Address → BitVec 8) :
    let allocated := original.allocate scale (TileShared.cells scratch grid) initial
    Nonempty (KernelCertificate scale Stdlib.functions env grid (body n input output src dst weights) caller
      ⟨allocated.memory, grid.blockCount*grid.threadsPerBlock*(((input+15)/16)*17), TokenMap.empty, TokenMap.empty⟩
      (fun s r => s = caller ∧ r.TokenFree ∧ OwnedMemory.HasShares
        (fun a => OwnedCell.amount (allocated.memory a)) r.memory)) := by
  let columns := (output+15)/16
  let owner := writer targetMem targetBase rows output
  let permissions := Distribution.shares grid original.memory owner
  let source (key : ThreadKey) (k i : Nat) := globalWord sourceMem sourceBase
    (row columns key*input+(k*16+key.thread%16)) i
  let weight (key : ThreadKey) (k i : Nat) := globalWord weightMem weightBase
    ((columnBase columns key+key.thread/16)*input+(k*16+key.thread%16)) i
  let target (key : ThreadKey) (i : Nat) := globalWord targetMem targetBase
    (row columns key*output+column columns key) i
  have sum := Distribution.balanced (writer := owner) gridBound full
    (fun _ _ h => writer_member outputPositive blocks lanes h)
  have sourceReadable (key : ThreadKey) {word i : Nat} (within : word < rows*input) (hi : i < 4) :
      0 < permissions key (globalWord sourceMem sourceBase word i) := by
    apply Distribution.readable (sourcePresent word within i hi)
    apply writer_outside
    rcases separate with different | before | after
    · exact Or.inr (Or.inl different)
    · right; right; right; left
      have small : (sourceBase+word)*4+i < 2^64 := by omega
      simp only [globalWord, BitVec.toNat_ofNat, Nat.mod_eq_of_lt small]
      omega
    · right; right; right; right
      have small : (sourceBase+word)*4+i < 2^64 := by omega
      simp only [globalWord, BitVec.toNat_ofNat, Nat.mod_eq_of_lt small]
      omega
  have weightReadable (key : ThreadKey) {word i : Nat} (within : word < output*input) (hi : i < 4) :
      0 < permissions key (globalWord weightMem weightBase word i) := by
    apply Distribution.readable (weightPresent word within i hi)
    exact writer_outside (Or.inr (Or.inl weightsSeparate))
  apply TileLaunch.certificate lanes _ (Resource.allocate_valid valid).memory permissions
    (((input+15)/16)*17) (fun _ => cycles ((input+15)/16)) 0
    (TileShared.balanced lanes permissions sum fresh) fragment
  intro b tid
  have threadBound : tid.val < 256 := by simpa [lanes] using tid.isLt
  have checked := thread_body (scale := scale) (ctx := ⟨grid, ⟨b, tid⟩⟩)
    (src := src) (dst := dst) (weights := weights) (n := n) (input := input) (output := output)
    (globalShares := permissions ⟨b.val, tid.val⟩) (reserve := 0) (R := fun _ _ => False)
    binding lanes (show b.val < 2^32 from Nat.lt_trans b.isLt blockBound) inputBound outputPositive outputBound rowsBound
    (fun s keep => (runtime s keep _).1)
    (source := source ⟨b.val, tid.val⟩) (weight := weight ⟨b.val, tid.val⟩) (target := target ⟨b.val, tid.val⟩)
    (fun k _ rowBound innerBound i hi => sourceReadable _ (matrix_index_bound rowBound innerBound) hi)
    (fun k _ rowBound innerBound i hi => weightReadable _ (matrix_index_bound rowBound innerBound) hi)
    (fun rowBound colBound i hi => by
      apply Distribution.writable (targetPresent _ (matrix_index_bound rowBound colBound) i hi)
      have atWord := writer_at (memory := targetMem) (base := targetBase) rowBound colBound hi targetBound
      have coords := owner_coordinates (columns := columns) (key := ⟨b.val, tid.val⟩)
        (by dsimp [columns]; omega) threadBound
      simpa only [target, globalWord, owner, columns, Nat.add_assoc, coords.1, coords.2] using atWord)
    (fun k _ _ _ s keep coords innerEq i _ => by
      apply address_eval src _ i (runtime s keep _).2.1 _ srcBinding
      simp [columns, aIndex, matrixIndex, v, lit, AExpr.eval, coords.2.2.2.1, innerEq,
        Value.localValue, Value.arithmetic, ArithmeticOp.evalUInt, BitVec.ofNat_add, BitVec.ofNat_mul])
    (fun k _ _ _ s keep coords innerEq i _ => by
      apply address_eval weights _ i (runtime s keep _).2.2.2 _ weightBinding
      simp [columns, bIndex, matrixIndex, v, lit, AExpr.eval, coords.2.2.2.2.1, coords.2.1, innerEq,
        Value.localValue, Value.arithmetic, ArithmeticOp.evalUInt, BitVec.ofNat_add, BitVec.ofNat_mul])
    (fun _ _ s keep coords i _ => by
      apply address_eval dst _ i (runtime s keep _).2.2.1 _ dstBinding
      simp [columns, matrixIndex, v, lit, AExpr.eval, coords.2.2.2.1, coords.2.2.2.2.2,
        Value.localValue, Value.arithmetic, ArithmeticOp.evalUInt, BitVec.ofNat_add, BitVec.ofNat_mul])
  refine Derives.consequence ?_ checked ?_ (fun _ _ h => h)
  · intro s r h; simpa using h
  · intro s r h; exact ⟨0, h⟩

theorem allocated
    (gridBound : grid.Bounded) (blocks : grid.blockCount = ((rows+15)/16)*((output+15)/16))
    (lanes : grid.threadsPerBlock = 256) (blockBound : grid.blockCount < 2^32)
    (gridValue : caller "g" = .grid grid)
    (names : src.memory ≠ "shared" ∧ dst.memory ≠ "shared" ∧ weights.memory ≠ "shared")
    (srcBinding : env src.memory = some (.global, sourceMem))
    (dstBinding : env dst.memory = some (.global, targetMem))
    (weightBinding : env weights.memory = some (.global, weightMem))
    (inputBound : input ≤ 3072) (outputPositive : 0 < output) (outputBound : output ≤ vocabularySize)
    (rowsBound : rows ≤ maxPositions)
    (runtime : ∀ s, Unchanged locals caller s → ∀ ctx,
      n.eval s ctx = some (.u64 (BitVec.ofNat 64 rows)) ∧
      src.offset.eval s ctx = some (.u64 (BitVec.ofNat 64 sourceBase)) ∧
      dst.offset.eval s ctx = some (.u64 (BitVec.ofNat 64 targetBase)) ∧
      weights.offset.eval s ctx = some (.u64 (BitVec.ofNat 64 weightBase)))
    (separate : sourceMem ≠ targetMem ∨ sourceBase+rows*input ≤ targetBase ∨ targetBase+rows*output ≤ sourceBase)
    (weightsSeparate : weightMem ≠ targetMem)
    (sourceBound : (sourceBase+rows*input)*4 < 2^64)
    (targetBound : (targetBase+rows*output)*4 < 2^64)
    (weightsBound : (weightBase+output*input)*4 < 2^64)
    (original : Resource) (valid : original.Valid scale)
    (full : ∀ a, OwnedCell.amount (original.memory a) = 0 ∨ OwnedCell.amount (original.memory a) = scale.denominator)
    (sourcePresent : ∀ word, word < rows*input → ∀ i, i < 4 →
      OwnedCell.amount (original.memory (globalWord sourceMem sourceBase word i)) ≠ 0)
    (weightPresent : ∀ word, word < output*input → ∀ i, i < 4 →
      OwnedCell.amount (original.memory (globalWord weightMem weightBase word i)) ≠ 0)
    (targetPresent : ∀ word, word < rows*output → ∀ i, i < 4 →
      OwnedCell.amount (original.memory (globalWord targetMem targetBase word i)) ≠ 0)
    (free : original.TokenFree)
    (budget : original.credits = grid.blockCount*grid.threadsPerBlock*(((input+15)/16)*17)) :
    CommandDerives scale Stdlib.functions env ctx (fun s r => s = caller ∧ r = original)
      (.parallelFor "g" (body n input output src dst weights) [⟨"shared", lit 2048⟩])
      (fun s r => s = caller ∧ r.TokenFree ∧ OwnedMemory.HasShares
        (fun a => OwnedCell.amount (original.memory a)) r.memory) R := by
  apply TileShared.allocated gridValue gridBound
  intro scratch fresh initial
  have checked := region_certificate (env := env.bind "shared" (.shared, scratch))
    gridBound blocks lanes blockBound (by simp [MemoryEnv.bind])
    (by simpa [MemoryEnv.bind, names.1] using srcBinding)
    (by simpa [MemoryEnv.bind, names.2.1] using dstBinding)
    (by simpa [MemoryEnv.bind, names.2.2] using weightBinding)
    inputBound outputPositive outputBound rowsBound runtime separate weightsSeparate
    sourceBound targetBound weightsBound original valid full sourcePresent weightPresent targetPresent fresh initial
  have resourceEq : (Resource.mk (original.allocate scale (TileShared.cells scratch grid) initial).memory
      (grid.blockCount*grid.threadsPerBlock*(((input+15)/16)*17)) TokenMap.empty TokenMap.empty) =
      original.allocate scale (TileShared.cells scratch grid) initial := by
    cases original
    simp_all [Resource.allocate, Resource.TokenFree]
  simpa only [resourceEq] using checked

def hostLocals : List Var := "g" :: locals

theorem host
    (gridBound : grid.Bounded) (blocks : grid.blockCount = ((rows+15)/16)*((output+15)/16))
    (lanes : grid.threadsPerBlock = 256) (blockBound : grid.blockCount < 2^32)
    (countEval : (AExpr.mul (.div (.add n (lit 15)) (lit 16)) (lit ((output+15)/16))).eval caller none =
      some (.u64 (BitVec.ofNat 64 grid.blockCount)))
    (names : src.memory ≠ "shared" ∧ dst.memory ≠ "shared" ∧ weights.memory ≠ "shared")
    (srcBinding : env src.memory = some (.global, sourceMem))
    (dstBinding : env dst.memory = some (.global, targetMem))
    (weightBinding : env weights.memory = some (.global, weightMem))
    (inputBound : input ≤ 3072) (outputPositive : 0 < output) (outputBound : output ≤ vocabularySize)
    (rowsBound : rows ≤ maxPositions)
    (runtime : ∀ s, Unchanged hostLocals caller s → ∀ ctx,
      n.eval s ctx = some (.u64 (BitVec.ofNat 64 rows)) ∧
      src.offset.eval s ctx = some (.u64 (BitVec.ofNat 64 sourceBase)) ∧
      dst.offset.eval s ctx = some (.u64 (BitVec.ofNat 64 targetBase)) ∧
      weights.offset.eval s ctx = some (.u64 (BitVec.ofNat 64 weightBase)))
    (separate : sourceMem ≠ targetMem ∨ sourceBase+rows*input ≤ targetBase ∨ targetBase+rows*output ≤ sourceBase)
    (weightsSeparate : weightMem ≠ targetMem)
    (sourceBound : (sourceBase+rows*input)*4 < 2^64)
    (targetBound : (targetBase+rows*output)*4 < 2^64)
    (weightsBound : (weightBase+output*input)*4 < 2^64)
    (original : Resource) (valid : original.Valid scale)
    (full : ∀ a, OwnedCell.amount (original.memory a) = 0 ∨ OwnedCell.amount (original.memory a) = scale.denominator)
    (sourcePresent : ∀ word, word < rows*input → ∀ i, i < 4 →
      OwnedCell.amount (original.memory (globalWord sourceMem sourceBase word i)) ≠ 0)
    (weightPresent : ∀ word, word < output*input → ∀ i, i < 4 →
      OwnedCell.amount (original.memory (globalWord weightMem weightBase word i)) ≠ 0)
    (targetPresent : ∀ word, word < rows*output → ∀ i, i < 4 →
      OwnedCell.amount (original.memory (globalWord targetMem targetBase word i)) ≠ 0)
    (free : original.TokenFree)
    (enough : grid.blockCount*grid.threadsPerBlock*(((input+15)/16)*17) ≤ original.credits) :
    CommandDerives scale Stdlib.functions env none (fun s r => s = caller ∧ r = original)
      (linear n input output src dst weights)
      (fun s r => s = caller.update "g" (.grid grid) ∧ r.Valid scale ∧ r.TokenFree ∧
        OwnedMemory.HasShares (fun a => OwnedCell.amount (original.memory a)) r.memory ∧
        original.credits-grid.blockCount*grid.threadsPerBlock*(((input+15)/16)*17) ≤ r.credits) R := by
  apply retain_credits valid enough
  rw [program_body]
  let working : Resource := {original with credits := grid.blockCount*grid.threadsPerBlock*(((input+15)/16)*17)}
  let launched := caller.update "g" (.grid grid)
  have keep : Unchanged hostLocals caller launched := Unchanged.update Unchanged.refl (by simp [hostLocals])
  apply CommandDerives.seq (Q := fun s r => s = launched ∧ r = working)
  · exact .sequential (c := .call ["g"] "grid.make" [.mul (.div (.add n (lit 15)) (lit 16)) (lit ((output+15)/16)), lit 256]) trivial
      (make_grid (Resource.valid_credits valid _) gridBound countEval (by rw [lanes]; rfl))
  · apply CommandDerives.seq (Q := fun s r => s = launched ∧ r.TokenFree ∧
      OwnedMemory.HasShares (fun a => OwnedCell.amount (original.memory a)) r.memory)
    · exact allocated gridBound blocks lanes blockBound (by simp [launched]) names srcBinding dstBinding weightBinding
        inputBound outputPositive outputBound rowsBound
        (fun s kept => runtime s (keep.trans kept (fun _ h => h) (by simp [hostLocals])))
        separate weightsSeparate sourceBound targetBound weightsBound working (Resource.valid_credits valid _)
        full sourcePresent weightPresent targetPresent free rfl
    · exact .sequential trivial .skip

end Linear
end CatenaLean.Models.Qwen3.Proofs
