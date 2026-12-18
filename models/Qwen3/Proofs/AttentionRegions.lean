import Qwen3.Proofs.Attention
import Qwen3.Proofs.Distribution
import Qwen3.Proofs.Shared
import Qwen3.Proofs.HostLaunch

namespace CatenaLean.Models.Qwen3.Proofs
namespace Attention
open Stdlib.TiledMatmul
variable {scratch : MemRef}

def globalWord (memory : MemRef) (base index byte : Nat) : Address :=
  ⟨.global, memory, BitVec.ofNat 64 ((base+index)*4+byte), 0⟩

set_option maxRecDepth 2048 in
theorem region_certificate
    (gridBound : grid.Bounded) (blocks : grid.blockCount = rows*16) (lanes : grid.threadsPerBlock = 128)
    (binding : env "shared" = some (.shared, scratch))
    (workspaceBinding : env "workspace" = some (.global, workspace))
    (runtime : ∀ s, Unchanged locals caller s → ∀ ctx,
      l.query.eval s ctx = some (.u64 (BitVec.ofNat 64 queryBase)) ∧
      l.key.eval s ctx = some (.u64 (BitVec.ofNat 64 keyBase)) ∧
      l.value.eval s ctx = some (.u64 (BitVec.ofNat 64 valueBase)) ∧
      l.attended.eval s ctx = some (.u64 (BitVec.ofNat 64 targetBase)))
    (bounds : queryBase+rows*2048 ≤ targetBase ∧ keyBase+rows*1024 ≤ targetBase ∧
      valueBase+rows*1024 ≤ targetBase ∧ targetBase+rows*2048 ≤ words)
    (sizeBound : words*4 < 2^64)
    (original : Resource) (valid : original.Valid scale)
    (full : ∀ a, OwnedCell.amount (original.memory a) = 0 ∨ OwnedCell.amount (original.memory a) = scale.denominator)
    (present : ∀ word, word < words → ∀ i, i < 4 →
      OwnedCell.amount (original.memory (globalWord workspace 0 word i)) ≠ 0)
    (fresh : ∀ a ∈ Shared.cells scratch grid, original.memory a = none) (initial : Address → BitVec 8) :
    let allocated := original.allocate scale (Shared.cells scratch grid) initial
    Nonempty (KernelCertificate scale Stdlib.functions env grid (body l) caller
      ⟨allocated.memory, grid.blockCount*grid.threadsPerBlock*rows, TokenMap.empty, TokenMap.empty⟩
      (fun s r => s = caller ∧ r.TokenFree ∧ OwnedMemory.HasShares
        (fun a => OwnedCell.amount (allocated.memory a)) r.memory)) := by
  have limits := gridBound
  simp only [Grid.Bounded, Grid.valid, Bool.and_eq_true, decide_eq_true_eq] at limits
  let writer := Distribution.wordWriter grid workspace targetBase (rows*2048)
  let permissions := Distribution.shares grid original.memory writer
  let qi (key : ThreadKey) := key.block*128+key.thread
  let ki (key : ThreadKey) (k : Nat) := k*1024+(key.block%16/2)*128+key.thread
  let query (key : ThreadKey) (i : Nat) := globalWord workspace queryBase (qi key) i
  let keys (key : ThreadKey) (k i : Nat) := globalWord workspace keyBase (ki key k) i
  let values (key : ThreadKey) (k i : Nat) := globalWord workspace valueBase (ki key k) i
  let target (key : ThreadKey) (i : Nat) := globalWord workspace targetBase (qi key) i
  have countEq : rows*2048 = grid.blockCount*grid.threadsPerBlock := by rw [blocks, lanes]; omega
  have sum := Distribution.balanced (writer := writer) gridBound full
    (fun _ _ h => Distribution.wordWriter_member limits.1.2 (Nat.le_of_eq countEq) h)
  have queryBound (b : Fin grid.blockCount) (tid : Fin grid.threadsPerBlock) : qi ⟨b.val, tid.val⟩ < rows*2048 := by
    have h := matrix_index_bound b.isLt tid.isLt
    rw [← countEq] at h
    simpa only [qi, lanes] using h
  have keyBound (b : Fin grid.blockCount) (tid : Fin grid.threadsPerBlock) {k : Nat} (hk : k < b.val/16+1) :
      ki ⟨b.val, tid.val⟩ k < rows*1024 := by
    have hb : b.val < rows*16 := by simpa only [blocks] using b.isLt
    have ht : tid.val < 128 := by simpa only [lanes] using tid.isLt
    dsimp only [ki]
    rw [Nat.add_assoc]
    apply matrix_index_bound (show k < rows by omega)
    omega
  have readOnly (key : ThreadKey) {base index count i : Nat}
      (within : index < count) (before : base+count ≤ targetBase) (hi : i < 4) :
      0 < permissions key (globalWord workspace base index i) := by
    apply Distribution.readable
    · have h := present (base+index) (by omega) i hi
      simpa only [globalWord, Nat.zero_add] using h
    · apply Distribution.wordWriter_outside
      right; right; right; left
      have small : (base+index)*4+i < 2^64 := by omega
      simp only [globalWord, BitVec.toNat_ofNat, Nat.mod_eq_of_lt small]
      omega
  apply certificate gridBound lanes binding _ (Resource.allocate_valid valid).memory permissions rows
    (fun b hb => by rw [blocks] at hb; omega) (Shared.balanced lanes permissions sum fresh)
    query target keys values
  · intro b tid i hi
    exact readOnly _ (queryBound b tid) bounds.1 hi
  · intro b tid k hk i hi
    exact readOnly _ (keyBound b tid hk) bounds.2.1 hi
  · intro b tid k hk i hi
    exact readOnly _ (keyBound b tid hk) bounds.2.2.1 hi
  · intro b tid i hi
    have within := queryBound b tid
    apply Distribution.writable
    · simpa only [target, globalWord, Nat.zero_add] using present (targetBase+qi ⟨b.val, tid.val⟩) (by omega) i hi
    · have h := Distribution.wordWriter_at (grid := grid) (memory := workspace) within hi
        (show (targetBase+rows*2048)*4 < 2^64 by omega)
      have ht : tid.val < 128 := by simpa [lanes] using tid.isLt
      simpa [writer, target, globalWord, qi, lanes, Nat.add_comm, Nat.add_mul_div_right,
        Nat.div_eq_of_lt ht, Nat.add_mod, Nat.mod_eq_of_lt ht] using h
  · intro b tid s keep coords i _
    have index : queryIndex.eval s (some ⟨grid, ⟨b, tid⟩⟩) = some (.u64 (BitVec.ofNat 64 (qi ⟨b.val, tid.val⟩))) := by
      have natural := attention_output_index b.val tid.val
      simp only [queryHeads, querySize, headDim] at natural
      calc
        _ = some (.u64 (BitVec.ofNat 64 ((b.val/16)*2048+(b.val%16)*128+tid.val))) := by
          simp [queryIndex, matrixIndex, v, lit, AExpr.eval, coords.1, coords.2.1, coords.2.2.1,
            querySize, queryHeads, headDim, Value.localValue, Value.arithmetic, ArithmeticOp.evalUInt,
            BitVec.ofNat_add, BitVec.ofNat_mul, BitVec.add_assoc]
        _ = _ := by rw [natural]
    exact ⟨address_eval (Qwen3.scratch l.query) _ i (runtime s keep _).1 index workspaceBinding,
      address_eval (Qwen3.scratch l.attended) _ i (runtime s keep _).2.2.2 index workspaceBinding⟩
  · intro b tid k _ s keep coords counter i _
    have index : keyIndex.eval s (some ⟨grid, ⟨b, tid⟩⟩) = some (.u64 (BitVec.ofNat 64 (ki ⟨b.val, tid.val⟩ k))) := by
      simp [keyIndex, ki, matrixIndex, v, lit, AExpr.eval, coords.1, coords.2.2.2, counter,
        kvSize, kvHeads, headDim, Value.localValue, Value.arithmetic, ArithmeticOp.evalUInt,
        BitVec.ofNat_add, BitVec.ofNat_mul, BitVec.add_assoc]
    exact ⟨address_eval (Qwen3.scratch l.key) _ i (runtime s keep _).2.1 index workspaceBinding,
      address_eval (Qwen3.scratch l.value) _ i (runtime s keep _).2.2.1 index workspaceBinding⟩

/-- Allocated causal attention with exact workspace ownership. -/
theorem allocated
    (gridBound : grid.Bounded) (blocks : grid.blockCount = rows*16) (lanes : grid.threadsPerBlock = 128)
    (gridValue : caller "g" = .grid grid)
    (workspaceBinding : env "workspace" = some (.global, workspace))
    (runtime : ∀ s, Unchanged locals caller s → ∀ ctx,
      l.query.eval s ctx = some (.u64 (BitVec.ofNat 64 queryBase)) ∧
      l.key.eval s ctx = some (.u64 (BitVec.ofNat 64 keyBase)) ∧
      l.value.eval s ctx = some (.u64 (BitVec.ofNat 64 valueBase)) ∧
      l.attended.eval s ctx = some (.u64 (BitVec.ofNat 64 targetBase)))
    (bounds : queryBase+rows*2048 ≤ targetBase ∧ keyBase+rows*1024 ≤ targetBase ∧
      valueBase+rows*1024 ≤ targetBase ∧ targetBase+rows*2048 ≤ words)
    (sizeBound : words*4 < 2^64)
    (original : Resource) (valid : original.Valid scale)
    (full : ∀ a, OwnedCell.amount (original.memory a) = 0 ∨ OwnedCell.amount (original.memory a) = scale.denominator)
    (present : ∀ word, word < words → ∀ i, i < 4 →
      OwnedCell.amount (original.memory (globalWord workspace 0 word i)) ≠ 0)
    (free : original.TokenFree) (budget : original.credits = grid.blockCount*grid.threadsPerBlock*rows) :
    CommandDerives scale Stdlib.functions env ctx (fun s r => s = caller ∧ r = original)
      (.parallelFor "g" (body l) [⟨"shared", lit 512⟩])
      (fun s r => s = caller ∧ r.TokenFree ∧ OwnedMemory.HasShares
        (fun a => OwnedCell.amount (original.memory a)) r.memory) R := by
  apply Shared.allocated gridValue gridBound
  intro scratch fresh initial
  have checked := region_certificate (env := env.bind "shared" (.shared, scratch))
    gridBound blocks lanes (by simp [MemoryEnv.bind]) (by simpa [MemoryEnv.bind] using workspaceBinding)
    runtime bounds sizeBound original valid full present fresh initial
  have resourceEq : (Resource.mk (original.allocate scale (Shared.cells scratch grid) initial).memory
      (grid.blockCount*grid.threadsPerBlock*rows) TokenMap.empty TokenMap.empty) =
      original.allocate scale (Shared.cells scratch grid) initial := by
    cases original
    simp_all [Resource.allocate, Resource.TokenFree]
  simpa only [resourceEq] using checked

def hostLocals : List Var := "g" :: locals

/-- Complete host attention command, reserving credits for later launches. -/
theorem host
    (gridBound : grid.Bounded) (blocks : grid.blockCount = rows*16) (lanes : grid.threadsPerBlock = 128)
    (countEval : (AExpr.mul n (lit queryHeads)).eval caller none = some (.u64 (BitVec.ofNat 64 grid.blockCount)))
    (workspaceBinding : env "workspace" = some (.global, workspace))
    (runtime : ∀ s, Unchanged hostLocals caller s → ∀ ctx,
      l.query.eval s ctx = some (.u64 (BitVec.ofNat 64 queryBase)) ∧
      l.key.eval s ctx = some (.u64 (BitVec.ofNat 64 keyBase)) ∧
      l.value.eval s ctx = some (.u64 (BitVec.ofNat 64 valueBase)) ∧
      l.attended.eval s ctx = some (.u64 (BitVec.ofNat 64 targetBase)))
    (bounds : queryBase+rows*2048 ≤ targetBase ∧ keyBase+rows*1024 ≤ targetBase ∧
      valueBase+rows*1024 ≤ targetBase ∧ targetBase+rows*2048 ≤ words)
    (sizeBound : words*4 < 2^64)
    (original : Resource) (valid : original.Valid scale)
    (full : ∀ a, OwnedCell.amount (original.memory a) = 0 ∨ OwnedCell.amount (original.memory a) = scale.denominator)
    (present : ∀ word, word < words → ∀ i, i < 4 →
      OwnedCell.amount (original.memory (globalWord workspace 0 word i)) ≠ 0)
    (free : original.TokenFree) (enough : grid.blockCount*grid.threadsPerBlock*rows ≤ original.credits) :
    CommandDerives scale Stdlib.functions env none (fun s r => s = caller ∧ r = original)
      (attention n l)
      (fun s r => s = caller.update "g" (.grid grid) ∧ r.Valid scale ∧ r.TokenFree ∧
        OwnedMemory.HasShares (fun a => OwnedCell.amount (original.memory a)) r.memory ∧
        original.credits-grid.blockCount*grid.threadsPerBlock*rows ≤ r.credits) R := by
  apply retain_credits valid enough
  rw [program_body]
  let working : Resource := {original with credits := grid.blockCount*grid.threadsPerBlock*rows}
  let launched := caller.update "g" (.grid grid)
  have keep : Unchanged hostLocals caller launched := Unchanged.update Unchanged.refl (by simp [hostLocals])
  apply CommandDerives.seq (Q := fun s r => s = launched ∧ r = working)
  · exact .sequential (c := .call ["g"] "grid.make" [.mul n (lit queryHeads), lit headDim]) trivial
      (make_grid (Resource.valid_credits valid _) gridBound countEval (by rw [lanes]; rfl))
  · apply CommandDerives.seq (Q := fun s r => s = launched ∧ r.TokenFree ∧
      OwnedMemory.HasShares (fun a => OwnedCell.amount (original.memory a)) r.memory)
    · exact allocated gridBound blocks lanes (by simp [launched]) workspaceBinding
        (fun s kept => runtime s (keep.trans kept (fun _ h => h) (by simp [hostLocals])))
        bounds sizeBound working (Resource.valid_credits valid _) full present free rfl
    · exact .sequential trivial .skip

end Attention
end CatenaLean.Models.Qwen3.Proofs
