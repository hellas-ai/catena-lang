import Qwen3.Proofs.Norm
import Qwen3.Proofs.Distribution
import Qwen3.Proofs.Shared
import Qwen3.Proofs.HostLaunch

namespace CatenaLean.Models.Qwen3.Proofs
namespace Norm
open Stdlib.TiledMatmul
variable {scratch : MemRef}

def globalWord (memory : MemRef) (base index byte : Nat) : Address :=
  ⟨.global, memory, BitVec.ofNat 64 ((base+index)*4+byte), 0⟩

/-- The kernel's ownership partition is determined by the output rows. Input
and output may coincide exactly, as in Q/K and final normalization. -/
theorem region_certificate
    (widthPositive : 0 < width) (widthBound : width ≤ 1024)
    (gridBound : grid.Bounded) (lanes : grid.threadsPerBlock = 128)
    (binding : env "shared" = some (.shared, scratch))
    (srcBase : src.offset.eval caller none = some (.u64 (BitVec.ofNat 64 sourceBase)))
    (dstBase : dst.offset.eval caller none = some (.u64 (BitVec.ofNat 64 targetBase)))
    (weightBase : weights.offset.eval caller none = some (.u64 (BitVec.ofNat 64 weightsBase)))
    (srcUniform : ∀ s ctx, src.offset.eval s ctx = src.offset.eval s none)
    (dstUniform : ∀ s ctx, dst.offset.eval s ctx = dst.offset.eval s none)
    (weightUniform : ∀ s ctx, weights.offset.eval s ctx = weights.offset.eval s none)
    (srcInputs : ∀ x, x ∈ src.offset.reads → x ∉ locals)
    (dstInputs : ∀ x, x ∈ dst.offset.reads → x ∉ locals)
    (weightInputs : ∀ x, x ∈ weights.offset.reads → x ∉ locals)
    (srcBinding : env src.memory = some (.global, sourceMemory))
    (dstBinding : env dst.memory = some (.global, targetMemory))
    (weightBinding : env weights.memory = some (.global, weightMemory))
    (srcBound : (sourceBase + grid.blockCount * width) * 4 < 2^64)
    (dstBound : (targetBase + grid.blockCount * width) * 4 < 2^64)
    (weightSeparate : weightMemory ≠ targetMemory)
    (sourceSeparate : (sourceMemory = targetMemory ∧ sourceBase = targetBase) ∨
      sourceMemory ≠ targetMemory ∨ sourceBase + grid.blockCount * width ≤ targetBase ∨
      targetBase + grid.blockCount * width ≤ sourceBase)
    (original : Resource) (valid : original.Valid scale)
    (full : ∀ a, OwnedCell.amount (original.memory a) = 0 ∨ OwnedCell.amount (original.memory a) = scale.denominator)
    (fresh : ∀ a ∈ Shared.cells scratch grid, original.memory a = none)
    (initial : Address → BitVec 8)
    (srcPresent : ∀ row, row < grid.blockCount → ∀ col, col < width → ∀ i, i < 4 →
      OwnedCell.amount (original.memory (globalWord sourceMemory sourceBase (row*width+col) i)) ≠ 0)
    (dstPresent : ∀ row, row < grid.blockCount → ∀ col, col < width → ∀ i, i < 4 →
      OwnedCell.amount (original.memory (globalWord targetMemory targetBase (row*width+col) i)) ≠ 0)
    (weightPresent : ∀ col, col < width → ∀ i, i < 4 →
      OwnedCell.amount (original.memory (globalWord weightMemory weightsBase col i)) ≠ 0) :
    let allocated := original.allocate scale (Shared.cells scratch grid) initial
    Nonempty (KernelCertificate scale Stdlib.functions env grid (body width src dst weights) caller
      ⟨allocated.memory, grid.blockCount * grid.threadsPerBlock * (2*((width+127)/128)), TokenMap.empty, TokenMap.empty⟩
      (fun s r => s = caller ∧ r.TokenFree ∧ OwnedMemory.HasShares
        (fun a => OwnedCell.amount (allocated.memory a)) r.memory)) := by
  let writer := Distribution.rowWriter targetMemory targetBase grid.blockCount width
  let permissions := Distribution.shares grid original.memory writer
  let source (key : ThreadKey) (chunk byte : Nat) := globalWord sourceMemory sourceBase (key.block*width+chunk*128+key.thread) byte
  let target (key : ThreadKey) (chunk byte : Nat) := globalWord targetMemory targetBase (key.block*width+chunk*128+key.thread) byte
  let weight (key : ThreadKey) (chunk byte : Nat) := globalWord weightMemory weightsBase (chunk*128+key.thread) byte
  have sum := Distribution.balanced (writer := writer) gridBound full (fun _ _ h => Distribution.rowWriter_member widthPositive lanes h)
  have targetOwner (b : Fin grid.blockCount) (tid : Fin grid.threadsPerBlock) (chunk i : Nat)
      (col : chunk*128+tid.val < width) (hi : i < 4) :
      writer (target ⟨b.val, tid.val⟩ chunk i) = some ⟨b.val, tid.val⟩ := by
    have lane : tid.val < 128 := by simpa [lanes] using tid.isLt
    have h := Distribution.rowWriter_at (memory := targetMemory) b.isLt col hi dstBound
    simpa [writer, target, globalWord, Nat.add_assoc, Nat.add_mod, Nat.mod_eq_of_lt lane] using h
  apply certificate widthBound lanes binding _ (Resource.allocate_valid valid).memory permissions
    (Shared.balanced lanes permissions sum fresh) source weight target
  · intro b tid chunk _ col i hi
    have present : OwnedCell.amount (original.memory (source ⟨b.val, tid.val⟩ chunk i)) ≠ 0 := by
      simpa [source, Nat.add_assoc] using srcPresent b.val b.isLt _ col i hi
    rcases sourceSeparate with same | different | before | after
    · obtain ⟨rfl, rfl⟩ := same
      have fullShare := Distribution.writable (grid := grid) present (targetOwner b tid chunk i col hi)
      change 0 < Distribution.shares grid original.memory writer ⟨b.val, tid.val⟩ (source ⟨b.val, tid.val⟩ chunk i)
      rw [fullShare]; exact scale.positive
    · apply Distribution.readable present
      exact Distribution.rowWriter_outside (Or.inr (Or.inl different))
    · apply Distribution.readable present
      apply Distribution.rowWriter_outside
      have idx := matrix_index_bound b.isLt col
      have bound : (sourceBase+(b.val*width+(chunk*128+tid.val)))*4+i < 2^64 := by omega
      right; right; right; left
      simp only [source, globalWord, Nat.add_assoc, BitVec.toNat_ofNat, Nat.mod_eq_of_lt bound]
      omega
    · apply Distribution.readable present
      apply Distribution.rowWriter_outside
      have idx := matrix_index_bound b.isLt col
      have bound : (sourceBase+(b.val*width+(chunk*128+tid.val)))*4+i < 2^64 := by omega
      right; right; right; right
      simp only [source, globalWord, Nat.add_assoc, BitVec.toNat_ofNat, Nat.mod_eq_of_lt bound]
      omega
  · intro b tid chunk _ col i hi
    apply Distribution.readable (weightPresent _ col i hi)
    exact Distribution.rowWriter_outside (Or.inr (Or.inl weightSeparate))
  · intro b tid chunk _ col i hi
    apply Distribution.writable (by simpa [target, Nat.add_assoc] using dstPresent b.val b.isLt _ col i hi)
    exact targetOwner b tid chunk i col hi
  · intro b tid chunk _ s keep row col i _
    have index : (matrixIndex (v "row") width (v "col")).eval s (some ⟨grid, ⟨b, tid⟩⟩) =
        some (.u64 (BitVec.ofNat 64 (b.val*width+(chunk*128+tid.val)))) := by
      simp [matrixIndex, v, lit, AExpr.eval, row, col, Value.localValue,
        Value.arithmetic, ArithmeticOp.evalUInt, BitVec.ofNat_add, BitVec.ofNat_mul]
    refine ⟨?_, ?_, ?_⟩
    · simpa only [source, globalWord, Nat.add_assoc] using address_eval src _ i
        ((srcUniform s _).trans ((keep.eval srcInputs).trans srcBase)) index srcBinding
    · simpa only [weight, globalWord] using address_eval weights (v "col") i
        ((weightUniform s _).trans ((keep.eval weightInputs).trans weightBase))
        (by simp [v, AExpr.eval, col, Value.localValue]) weightBinding
    · simpa only [target, globalWord, Nat.add_assoc] using address_eval dst _ i
        ((dstUniform s _).trans ((keep.eval dstInputs).trans dstBase)) index dstBinding

/-- The allocated RMSNorm launch, with concrete row ownership and shared disposal. -/
theorem allocated
    (widthPositive : 0 < width) (widthBound : width ≤ 1024)
    (gridBound : grid.Bounded) (lanes : grid.threadsPerBlock = 128)
    (gridValue : caller "g" = .grid grid)
    (srcName : (⟨src.memory⟩ : MemRef) ≠ "shared")
    (dstName : (⟨dst.memory⟩ : MemRef) ≠ "shared")
    (weightName : (⟨weights.memory⟩ : MemRef) ≠ "shared")
    (srcBase : src.offset.eval caller none = some (.u64 (BitVec.ofNat 64 sourceBase)))
    (dstBase : dst.offset.eval caller none = some (.u64 (BitVec.ofNat 64 targetBase)))
    (weightBase : weights.offset.eval caller none = some (.u64 (BitVec.ofNat 64 weightsBase)))
    (srcUniform : ∀ s ctx, src.offset.eval s ctx = src.offset.eval s none)
    (dstUniform : ∀ s ctx, dst.offset.eval s ctx = dst.offset.eval s none)
    (weightUniform : ∀ s ctx, weights.offset.eval s ctx = weights.offset.eval s none)
    (srcInputs : ∀ x, x ∈ src.offset.reads → x ∉ locals)
    (dstInputs : ∀ x, x ∈ dst.offset.reads → x ∉ locals)
    (weightInputs : ∀ x, x ∈ weights.offset.reads → x ∉ locals)
    (srcBinding : env src.memory = some (.global, sourceMemory))
    (dstBinding : env dst.memory = some (.global, targetMemory))
    (weightBinding : env weights.memory = some (.global, weightMemory))
    (srcBound : (sourceBase + grid.blockCount * width) * 4 < 2^64)
    (dstBound : (targetBase + grid.blockCount * width) * 4 < 2^64)
    (weightSeparate : weightMemory ≠ targetMemory)
    (sourceSeparate : (sourceMemory = targetMemory ∧ sourceBase = targetBase) ∨
      sourceMemory ≠ targetMemory ∨ sourceBase + grid.blockCount * width ≤ targetBase ∨
      targetBase + grid.blockCount * width ≤ sourceBase)
    (original : Resource) (valid : original.Valid scale)
    (full : ∀ a, OwnedCell.amount (original.memory a) = 0 ∨ OwnedCell.amount (original.memory a) = scale.denominator)
    (tokenFree : original.TokenFree)
    (budget : original.credits = grid.blockCount * grid.threadsPerBlock * (2*((width+127)/128)))
    (srcPresent : ∀ row, row < grid.blockCount → ∀ col, col < width → ∀ i, i < 4 →
      OwnedCell.amount (original.memory (globalWord sourceMemory sourceBase (row*width+col) i)) ≠ 0)
    (dstPresent : ∀ row, row < grid.blockCount → ∀ col, col < width → ∀ i, i < 4 →
      OwnedCell.amount (original.memory (globalWord targetMemory targetBase (row*width+col) i)) ≠ 0)
    (weightPresent : ∀ col, col < width → ∀ i, i < 4 →
      OwnedCell.amount (original.memory (globalWord weightMemory weightsBase col i)) ≠ 0) :
    CommandDerives scale Stdlib.functions env ctx (fun s r => s = caller ∧ r = original)
      (.parallelFor "g" (body width src dst weights) [⟨"shared", lit 512⟩])
      (fun s r => s = caller ∧ r.TokenFree ∧
        OwnedMemory.HasShares (fun a => OwnedCell.amount (original.memory a)) r.memory) R := by
  apply Shared.allocated gridValue gridBound
  intro scratch fresh initial
  have checked := region_certificate (env := env.bind "shared" (.shared, scratch))
    widthPositive widthBound gridBound lanes (by simp [MemoryEnv.bind])
    srcBase dstBase weightBase srcUniform dstUniform weightUniform srcInputs dstInputs weightInputs
    (by simpa [MemoryEnv.bind, srcName] using srcBinding)
    (by simpa [MemoryEnv.bind, dstName] using dstBinding)
    (by simpa [MemoryEnv.bind, weightName] using weightBinding)
    srcBound dstBound weightSeparate sourceSeparate original valid full fresh initial
    srcPresent dstPresent weightPresent
  have resourceEq : (Resource.mk (original.allocate scale (Shared.cells scratch grid) initial).memory
      (grid.blockCount * grid.threadsPerBlock * (2*((width+127)/128))) TokenMap.empty TokenMap.empty) =
      original.allocate scale (Shared.cells scratch grid) initial := by
    cases original
    simp_all [Resource.allocate, Resource.TokenFree]
  simpa only [resourceEq] using checked

def hostLocals : List Var := "g" :: locals

/-- Complete host RMSNorm command, preserving the budget for later kernels. -/
theorem host
    (widthPositive : 0 < width) (widthBound : width ≤ 1024)
    (gridBound : grid.Bounded) (lanes : grid.threadsPerBlock = 128)
    (rowsEval : rows.eval caller none = some (.u64 (BitVec.ofNat 64 grid.blockCount)))
    (srcName : (⟨src.memory⟩ : MemRef) ≠ "shared")
    (dstName : (⟨dst.memory⟩ : MemRef) ≠ "shared")
    (weightName : (⟨weights.memory⟩ : MemRef) ≠ "shared")
    (srcBase : src.offset.eval caller none = some (.u64 (BitVec.ofNat 64 sourceBase)))
    (dstBase : dst.offset.eval caller none = some (.u64 (BitVec.ofNat 64 targetBase)))
    (weightBase : weights.offset.eval caller none = some (.u64 (BitVec.ofNat 64 weightsBase)))
    (srcUniform : ∀ s ctx, src.offset.eval s ctx = src.offset.eval s none)
    (dstUniform : ∀ s ctx, dst.offset.eval s ctx = dst.offset.eval s none)
    (weightUniform : ∀ s ctx, weights.offset.eval s ctx = weights.offset.eval s none)
    (srcInputs : ∀ x, x ∈ src.offset.reads → x ∉ hostLocals)
    (dstInputs : ∀ x, x ∈ dst.offset.reads → x ∉ hostLocals)
    (weightInputs : ∀ x, x ∈ weights.offset.reads → x ∉ hostLocals)
    (srcBinding : env src.memory = some (.global, sourceMemory))
    (dstBinding : env dst.memory = some (.global, targetMemory))
    (weightBinding : env weights.memory = some (.global, weightMemory))
    (srcBound : (sourceBase + grid.blockCount * width) * 4 < 2^64)
    (dstBound : (targetBase + grid.blockCount * width) * 4 < 2^64)
    (weightSeparate : weightMemory ≠ targetMemory)
    (sourceSeparate : (sourceMemory = targetMemory ∧ sourceBase = targetBase) ∨
      sourceMemory ≠ targetMemory ∨ sourceBase + grid.blockCount * width ≤ targetBase ∨
      targetBase + grid.blockCount * width ≤ sourceBase)
    (original : Resource) (valid : original.Valid scale)
    (full : ∀ a, OwnedCell.amount (original.memory a) = 0 ∨ OwnedCell.amount (original.memory a) = scale.denominator)
    (tokenFree : original.TokenFree)
    (enough : grid.blockCount * grid.threadsPerBlock * (2*((width+127)/128)) ≤ original.credits)
    (srcPresent : ∀ row, row < grid.blockCount → ∀ col, col < width → ∀ i, i < 4 →
      OwnedCell.amount (original.memory (globalWord sourceMemory sourceBase (row*width+col) i)) ≠ 0)
    (dstPresent : ∀ row, row < grid.blockCount → ∀ col, col < width → ∀ i, i < 4 →
      OwnedCell.amount (original.memory (globalWord targetMemory targetBase (row*width+col) i)) ≠ 0)
    (weightPresent : ∀ col, col < width → ∀ i, i < 4 →
      OwnedCell.amount (original.memory (globalWord weightMemory weightsBase col i)) ≠ 0) :
    CommandDerives scale Stdlib.functions env none (fun s r => s = caller ∧ r = original)
      (rmsNorm rows width src dst weights)
      (fun s r => s = caller.update "g" (.grid grid) ∧ r.Valid scale ∧ r.TokenFree ∧
        OwnedMemory.HasShares (fun a => OwnedCell.amount (original.memory a)) r.memory ∧
        original.credits - grid.blockCount * grid.threadsPerBlock * (2*((width+127)/128)) ≤ r.credits) R := by
  apply retain_credits valid enough
  rw [program_body]
  let working : Resource := {original with credits := grid.blockCount * grid.threadsPerBlock * (2*((width+127)/128))}
  let launched := caller.update "g" (.grid grid)
  have keep : Unchanged ["g"] caller launched := Unchanged.update Unchanged.refl (by simp)
  have srcInputs' : ∀ x, x ∈ src.offset.reads → x ∉ locals :=
    fun x hx h => srcInputs x hx (List.mem_cons_of_mem _ h)
  have dstInputs' : ∀ x, x ∈ dst.offset.reads → x ∉ locals :=
    fun x hx h => dstInputs x hx (List.mem_cons_of_mem _ h)
  have weightInputs' : ∀ x, x ∈ weights.offset.reads → x ∉ locals :=
    fun x hx h => weightInputs x hx (List.mem_cons_of_mem _ h)
  have srcBase' := (keep.eval (expression := src.offset) (fun x hx h => srcInputs x hx (by
    simp only [List.mem_cons, List.not_mem_nil, or_false] at h; subst x; simp [hostLocals]))).trans srcBase
  have dstBase' := (keep.eval (expression := dst.offset) (fun x hx h => dstInputs x hx (by
    simp only [List.mem_cons, List.not_mem_nil, or_false] at h; subst x; simp [hostLocals]))).trans dstBase
  have weightBase' := (keep.eval (expression := weights.offset) (fun x hx h => weightInputs x hx (by
    simp only [List.mem_cons, List.not_mem_nil, or_false] at h; subst x; simp [hostLocals]))).trans weightBase
  apply CommandDerives.seq (Q := fun s r => s = launched ∧ r = working)
  · exact CommandDerives.sequential (c := .call ["g"] "grid.make" [rows, lit 128]) trivial
      (make_grid (Resource.valid_credits valid _) gridBound rowsEval (by rw [lanes]; rfl))
  · apply CommandDerives.seq (Q := fun s r => s = launched ∧ r.TokenFree ∧
      OwnedMemory.HasShares (fun a => OwnedCell.amount (original.memory a)) r.memory)
    · exact allocated widthPositive widthBound gridBound lanes (by simp [launched])
        srcName dstName weightName srcBase' dstBase' weightBase'
        srcUniform dstUniform weightUniform srcInputs' dstInputs' weightInputs'
        srcBinding dstBinding weightBinding srcBound dstBound weightSeparate sourceSeparate working
        (Resource.valid_credits valid _) full tokenFree rfl srcPresent dstPresent weightPresent
    · exact .sequential trivial .skip

end Norm
end CatenaLean.Models.Qwen3.Proofs
