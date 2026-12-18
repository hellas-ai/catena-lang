import Qwen3.Proofs.Parallel
import Qwen3.Proofs.Elementwise
import Qwen3.Proofs.Distribution

namespace CatenaLean.Models.Qwen3.Proofs
namespace Residual

def locals : List Var := ["a", "b", "bits", "byte", "temp"]

/-- The active branch of residual addition, for arbitrary caller tensor offsets. -/
theorem active {source target : Nat → Address}
    (valid : owned.Valid scale) (shape : OwnedMemory.HasShares shares owned.memory)
    (readable : ∀ i, i < 4 → 0 < shares (source i))
    (writable : ∀ i, i < 4 → shares (target i) = scale.denominator)
    (srcLocations : ∀ s, Unchanged locals entry s → ∀ i, i < 4 →
      (address src (v "item") i).eval env s ctx = some (source i))
    (dstLocations : ∀ s, Unchanged locals entry s → ∀ i, i < 4 →
      (address dst (v "item") i).eval env s ctx = some (target i)) :
    Derives scale table thread Stdlib.functions env ctx
      (fun s r => s = entry ∧ r = owned)
      (sequence [read "a" src (v "item"), read "b" dst (v "item"),
        write dst (v "item") (.add (v "a") (v "b"))])
      (fun s r => Unchanged locals entry s ∧ Preserved scale shares owned r) R := by
  have subA : ["a", "bits", "byte", "temp"] ⊆ locals := by decide
  have subB : ["b", "bits", "byte", "temp"] ⊆ locals := by decide
  have subRead : ["bits", "byte", "temp"] ⊆ locals := by decide
  have subWrite : ["bits", "byte"] ⊆ locals := by decide
  apply Derives.seq (read_footprint (out := "a") valid shape readable (fun s keep =>
    srcLocations s (keep.weaken subRead)))
  apply Derives.pointwise
  rintro s r ⟨⟨a, aEq⟩, keptA, resourceEq⟩
  subst r
  have keepA : Unchanged locals entry s :=
    keptA.weaken subA
  apply Derives.seq (read_footprint (out := "b") valid shape
    (fun i hi => by rw [writable i hi]; exact scale.positive)
    (fun s' keep => dstLocations s' (keepA.trans keep (fun _ h => h) subRead)))
  apply Derives.pointwise
  rintro s' r ⟨⟨b, bEq⟩, keptB, resourceEq⟩
  subst r
  have keepB : Unchanged locals entry s' := keepA.trans keptB (fun _ h => h) subB
  have aEq' : s' "a" = .f32 a := (keptB "a" (by decide)).trans aEq
  apply Derives.seq (Q := fun s r => Unchanged locals entry s ∧ Preserved scale shares owned r)
  · have store := write_footprint (table := table) (thread := thread) (R := R) valid shape
      (expression := .add (v "a") (v "b")) (value := a.map₂ (· + ·) b)
      (by simp [v, AExpr.eval, aEq', bEq, Value.localValue, Value.arithmetic, ArithmeticOp.evalF32])
      writable (fun s'' keep => dstLocations s'' (keepB.trans keep (fun _ h => h) subWrite))
    refine Derives.consequence (fun _ _ h => h) store ?_ (fun _ _ h => h)
    rintro s'' r ⟨keep, preserved⟩
    exact ⟨keepB.trans keep (fun _ h => h) subWrite, preserved⟩
  · exact Derives.skip

def threadLocals : List Var := "item" :: locals

/-- Exact thread body used by `residual`: inactive padded threads do nothing;
active threads read both words and retain exclusive ownership of their output. -/
theorem thread_body {source target : Nat → Address}
    (valid : owned.Valid scale) (shape : OwnedMemory.HasShares shares owned.memory)
    (itemEval : (AExpr.thread .threadId).eval entry ctx = some (.u64 (BitVec.ofNat 64 item)))
    (itemBound : item < 2^64) (countBound : count < 2^64)
    (countEval : ∀ s, Unchanged threadLocals entry s →
      (AExpr.mul n (lit hiddenSize)).eval s ctx = some (.u64 (BitVec.ofNat 64 count)))
    (readable : item < count → ∀ i, i < 4 → 0 < shares (source i))
    (writable : item < count → ∀ i, i < 4 → shares (target i) = scale.denominator)
    (srcLocations : ∀ s, Unchanged threadLocals entry s → s "item" = .u64 (BitVec.ofNat 64 item) →
      ∀ i, i < 4 → (address src (v "item") i).eval env s ctx = some (source i))
    (dstLocations : ∀ s, Unchanged threadLocals entry s → s "item" = .u64 (BitVec.ofNat 64 item) →
      ∀ i, i < 4 → (address dst (v "item") i).eval env s ctx = some (target i)) :
    Derives scale table thread Stdlib.functions env ctx
      (fun s r => s = entry ∧ r = owned)
      (.seq (.assign "item" (.thread .threadId))
        (.ifThenElse (lt (v "item") (.mul n (lit hiddenSize)))
          (sequence [read "a" src (v "item"), read "b" dst (v "item"),
            write dst (v "item") (.add (v "a") (v "b"))]) .skip))
      (fun s r => Unchanged threadLocals entry s ∧ Preserved scale shares owned r) R := by
  let initialized := entry.update "item" (.u64 (BitVec.ofNat 64 item))
  have kept : Unchanged threadLocals entry initialized :=
    Unchanged.update Unchanged.refl (by simp [threadLocals])
  have guard : (lt (v "item") (.mul n (lit hiddenSize))).eval initialized ctx =
      some (decide (item < count)) := by
    simp only [lt, BExpr.eval, countEval initialized kept]
    simp [v, AExpr.eval, initialized,
      Value.localValue, Value.le, Nat.mod_eq_of_lt itemBound, Nat.mod_eq_of_lt countBound, ← Nat.not_le]
  apply Derives.seq (Q := fun s r => s = initialized ∧ r = owned)
  · apply Derives.pre Derives.assign
    rintro s r ⟨rfl, rfl⟩
    exact ⟨_, itemEval, rfl, rfl⟩
  · apply Derives.branch
    · rintro s r ⟨rfl, rfl⟩; exact ⟨_, guard⟩
    · apply Derives.pointwise
      rintro s r ⟨⟨rfl, rfl⟩, accepted⟩
      change (lt (v "item") (.mul n (lit hiddenSize))).eval initialized ctx = some true at accepted
      rw [guard] at accepted
      have inside := of_decide_eq_true (Option.some.inj accepted)
      have sub : locals ⊆ threadLocals := by simp [threadLocals]
      have body := active (table := table) (thread := thread) (R := R) valid shape
        (readable inside) (writable inside)
        (fun s keep => srcLocations s (kept.trans keep (fun _ h => h) sub)
          (by simpa [initialized] using keep "item" (by decide)))
        (fun s keep => dstLocations s (kept.trans keep (fun _ h => h) sub)
          (by simpa [initialized] using keep "item" (by decide)))
      refine Derives.consequence (fun _ _ h => h) body ?_ (fun _ _ h => h)
      rintro s r ⟨keep, preserve⟩
      exact ⟨kept.trans keep (fun _ h => h) sub, preserve⟩
    · apply Derives.pre Derives.skip
      rintro s r ⟨⟨rfl, rfl⟩, _⟩
      exact ⟨kept, Preserved.refl valid shape⟩


/-- This is definitionally the body in the executable residual launch. -/
def body (n : AExpr) (src dst : Tensor) : Stmt :=
  .seq (.assign "item" (.thread .threadId))
    (.ifThenElse (lt (v "item") (.mul n (lit hiddenSize)))
      (sequence [read "a" src (v "item"), read "b" dst (v "item"),
        write dst (v "item") (.add (v "a") (v "b"))]) .skip)

theorem program_body : residual n src dst = sequence [
    .call ["g"] "grid.make" [.div (.add (.mul n (lit hiddenSize)) (lit 127)) (lit 128), lit 128],
    .parallelFor "g" (body n src dst)] := rfl

set_option maxRecDepth 4096 in
theorem fragment : KernelFragment (body n src dst) Stdlib.functions := by
  unfold body sequence read write loadWord
  dsimp only [List.map, sequence]
  repeat first
    | exact ⟨Stdlib.u8ToU64, _, rfl, rfl, Stdlib.u8ToU64_contract⟩
    | exact ⟨Stdlib.u64BitsToF32, _, rfl, rfl, Stdlib.u64BitsToF32_contract⟩
    | exact ⟨Stdlib.f32BitsToU64, _, rfl, rfl, Stdlib.f32BitsToU64_contract⟩
    | exact ⟨Stdlib.u64ToU8, _, rfl, rfl, Stdlib.u64ToU8_contract⟩
    | constructor

/-- A certificate for the actual parallel residual kernel. The tensor layout
supplies the address and share facts; the local proofs discharge the instructions. -/
theorem certificate
    (gridBound : grid.Bounded)
    (memory : OwnedMemory) (valid : memory.Valid Stdlib.TiledMatmul.scale)
    (shares : ThreadKey → Address → Nat)
    (balanced : ∀ a, ((Stdlib.TiledMatmul.gridKeys grid).map fun key => shares key a).sum =
      OwnedCell.amount (memory a))
    (countBound : count < 2^64)
    (countEval : ∀ s, Unchanged threadLocals caller s →
      (AExpr.mul n (lit hiddenSize)).eval s (some ⟨grid, t⟩) = some (.u64 (BitVec.ofNat 64 count)))
    (countUniform : ∀ s t', (AExpr.mul n (lit hiddenSize)).eval s (some ⟨grid, t'⟩) =
      (AExpr.mul n (lit hiddenSize)).eval s (some ⟨grid, t⟩))
    (source target : ThreadKey → Nat → Address)
    (readable : ∀ (b : Fin grid.blockCount) (tid : Fin grid.threadsPerBlock),
      b.val * grid.threadsPerBlock + tid.val < count → ∀ i, i < 4 →
        0 < shares ⟨b.val, tid.val⟩ (source ⟨b.val, tid.val⟩ i))
    (writable : ∀ (b : Fin grid.blockCount) (tid : Fin grid.threadsPerBlock),
      b.val * grid.threadsPerBlock + tid.val < count → ∀ i, i < 4 →
        shares ⟨b.val, tid.val⟩ (target ⟨b.val, tid.val⟩ i) = Stdlib.TiledMatmul.scale.denominator)
    (locations : ∀ (b : Fin grid.blockCount) (tid : Fin grid.threadsPerBlock) s,
      Unchanged threadLocals caller s →
      s "item" = .u64 (BitVec.ofNat 64 (b.val * grid.threadsPerBlock + tid.val)) →
      ∀ i, i < 4 →
        (address src (v "item") i).eval env s (some ⟨grid, ⟨b, tid⟩⟩) = some (source ⟨b.val, tid.val⟩ i) ∧
        (address dst (v "item") i).eval env s (some ⟨grid, ⟨b, tid⟩⟩) = some (target ⟨b.val, tid.val⟩ i)) :
    Nonempty (KernelCertificate Stdlib.TiledMatmul.scale Stdlib.functions env grid (body n src dst) caller
      ⟨memory, 0, TokenMap.empty, TokenMap.empty⟩
      (fun s r => s = caller ∧ r.TokenFree ∧
        OwnedMemory.HasShares (fun a => OwnedCell.amount (memory a)) r.memory)) := by
  have bounds := gridBound
  simp only [Grid.Bounded, Grid.valid, Bool.and_eq_true, decide_eq_true_eq] at bounds
  simpa only [Nat.mul_zero] using Parallel.certificate bounds.1.2 memory valid shares 0 balanced fragment
    (fun b tid owned valid shape finished _ => by
      have itemBound : b.val * grid.threadsPerBlock + tid.val < 2^64 := by
        have lim := Nat.mul_le_mul_right grid.threadsPerBlock (Nat.succ_le_of_lt b.isLt)
        have lane := tid.isLt
        simp only [Nat.succ_mul] at lim
        omega
      have threadProof := thread_body (table := fun _ => False) (thread := ⟨b.val, tid.val⟩)
        (R := fun _ _ => False) valid shape
        (by rfl) itemBound countBound
        (fun s keep => (countUniform s ⟨b, tid⟩).trans (countEval s keep))
        (readable b tid) (writable b tid)
        (fun s keep index i hi => (locations b tid s keep index i hi).1)
        (fun s keep index i hi => (locations b tid s keep index i hi).2)
      refine Derives.consequence (fun _ _ h => h) threadProof ?_ (fun _ _ h => h)
      rintro s r ⟨_, preserved⟩
      exact ⟨preserved.shape, by rw [preserved.sync]; exact finished⟩)

/-- Instantiate the residual kernel's permissions from two disjoint tensor regions.
Only ordinary layout and allocation facts remain as premises. -/
theorem region_certificate
    (gridBound : grid.Bounded)
    (coverage : count ≤ grid.blockCount * grid.threadsPerBlock)
    (countBound : count < 2^64)
    (countEval : (AExpr.mul n (lit hiddenSize)).eval caller none = some (.u64 (BitVec.ofNat 64 count)))
    (countUniform : ∀ s ctx, (AExpr.mul n (lit hiddenSize)).eval s ctx =
      (AExpr.mul n (lit hiddenSize)).eval s none)
    (countInputs : ∀ x, x ∈ n.reads → x ∉ threadLocals)
    (srcBase : src.offset.eval caller none = some (.u64 (BitVec.ofNat 64 sourceBase)))
    (dstBase : dst.offset.eval caller none = some (.u64 (BitVec.ofNat 64 targetBase)))
    (srcUniform : ∀ s ctx, src.offset.eval s ctx = src.offset.eval s none)
    (dstUniform : ∀ s ctx, dst.offset.eval s ctx = dst.offset.eval s none)
    (srcInputs : ∀ x, x ∈ src.offset.reads → x ∉ threadLocals)
    (dstInputs : ∀ x, x ∈ dst.offset.reads → x ∉ threadLocals)
    (srcBinding : env src.memory = some (.global, sourceMemory))
    (dstBinding : env dst.memory = some (.global, targetMemory))
    (srcBound : (sourceBase + count) * 4 < 2^64)
    (dstBound : (targetBase + count) * 4 < 2^64)
    (separate : sourceMemory ≠ targetMemory ∨ sourceBase + count ≤ targetBase ∨ targetBase + count ≤ sourceBase)
    (memory : OwnedMemory) (valid : memory.Valid Stdlib.TiledMatmul.scale)
    (full : ∀ a, OwnedCell.amount (memory a) = 0 ∨ OwnedCell.amount (memory a) = Stdlib.TiledMatmul.scale.denominator)
    (srcPresent : ∀ item, item < count → ∀ i, i < 4 →
      OwnedCell.amount (memory ⟨.global, sourceMemory, BitVec.ofNat 64 ((sourceBase + item) * 4 + i), 0⟩) ≠ 0)
    (dstPresent : ∀ item, item < count → ∀ i, i < 4 →
      OwnedCell.amount (memory ⟨.global, targetMemory, BitVec.ofNat 64 ((targetBase + item) * 4 + i), 0⟩) ≠ 0) :
    Nonempty (KernelCertificate Stdlib.TiledMatmul.scale Stdlib.functions env grid (body n src dst) caller
      ⟨memory, 0, TokenMap.empty, TokenMap.empty⟩
      (fun s r => s = caller ∧ r.TokenFree ∧
        OwnedMemory.HasShares (fun a => OwnedCell.amount (memory a)) r.memory)) := by
  have limits := gridBound
  simp only [Grid.Bounded, Grid.valid, Bool.and_eq_true, decide_eq_true_eq] at limits
  let writer := Distribution.wordWriter grid targetMemory targetBase count
  let permissions := Distribution.shares grid memory writer
  let source (key : ThreadKey) (i : Nat) : Address :=
    ⟨.global, sourceMemory, BitVec.ofNat 64 ((sourceBase + key.block * grid.threadsPerBlock + key.thread) * 4 + i), 0⟩
  let target (key : ThreadKey) (i : Nat) : Address :=
    ⟨.global, targetMemory, BitVec.ofNat 64 ((targetBase + key.block * grid.threadsPerBlock + key.thread) * 4 + i), 0⟩
  apply certificate (t := (⟨⟨0, limits.1.1⟩, ⟨0, limits.1.2⟩⟩ : Thread grid)) gridBound memory valid permissions
    (Distribution.balanced gridBound full (fun _ _ h => Distribution.wordWriter_member limits.1.2 coverage h))
    countBound
    (fun s keep => (countUniform s _).trans ((keep.eval (by
      intro x hx
      simp only [lit, AExpr.reads, List.mem_append, List.not_mem_nil, or_false] at hx
      exact countInputs x hx)).trans countEval))
    (fun s _ => (countUniform s _).trans (countUniform s _).symm) source target
  · intro b tid inside i hi
    apply Distribution.readable (by simpa [source, Nat.add_assoc] using srcPresent _ inside i hi)
    apply Distribution.wordWriter_outside
    have bound : (sourceBase + (b.val * grid.threadsPerBlock + tid.val)) * 4 + i < 2^64 := by omega
    simp only [source, BitVec.toNat_ofNat, Nat.add_assoc, Nat.mod_eq_of_lt bound]
    rcases separate with different | before | after
    · exact Or.inr (Or.inl different)
    · exact Or.inr (Or.inr (Or.inr (Or.inl (by omega))))
    · exact Or.inr (Or.inr (Or.inr (Or.inr (by omega))))
  · intro b tid inside i hi
    apply Distribution.writable (by simpa [target, Nat.add_assoc] using dstPresent _ inside i hi)
    have owner := Distribution.wordWriter_at (grid := grid) (memory := targetMemory) inside hi dstBound
    have div : (b.val * grid.threadsPerBlock + tid.val) / grid.threadsPerBlock = b.val := by
      simp [Nat.add_comm, Nat.add_mul_div_right, Nat.div_eq_of_lt tid.isLt, limits.1.2]
    have mod : (b.val * grid.threadsPerBlock + tid.val) % grid.threadsPerBlock = tid.val := by
      simp [Nat.add_mod, Nat.mod_eq_of_lt tid.isLt]
    simpa only [writer, target, Nat.add_assoc, div, mod] using owner
  · intro b tid s keep itemEq i _
    constructor
    · simpa only [source, Nat.add_assoc] using address_eval src (v "item") i
        ((srcUniform s _).trans ((keep.eval srcInputs).trans srcBase))
        (by simp [v, AExpr.eval, itemEq, Value.localValue]) srcBinding
    · simpa only [target, Nat.add_assoc] using address_eval dst (v "item") i
        ((dstUniform s _).trans ((keep.eval dstInputs).trans dstBase))
        (by simp [v, AExpr.eval, itemEq, Value.localValue]) dstBinding

def hostLocals : List Var := "g" :: threadLocals

/-- Complete host residual command, including grid construction and padded threads. -/
theorem host
    (positive : 0 < count) (bounded : count+127 < 2^64)
    (countEval : (AExpr.mul n (lit hiddenSize)).eval caller none = some (.u64 (BitVec.ofNat 64 count)))
    (countUniform : ∀ s ctx, (AExpr.mul n (lit hiddenSize)).eval s ctx =
      (AExpr.mul n (lit hiddenSize)).eval s none)
    (countInputs : ∀ x, x ∈ n.reads → x ∉ hostLocals)
    (srcBase : src.offset.eval caller none = some (.u64 (BitVec.ofNat 64 sourceBase)))
    (dstBase : dst.offset.eval caller none = some (.u64 (BitVec.ofNat 64 targetBase)))
    (srcUniform : ∀ s ctx, src.offset.eval s ctx = src.offset.eval s none)
    (dstUniform : ∀ s ctx, dst.offset.eval s ctx = dst.offset.eval s none)
    (srcInputs : ∀ x, x ∈ src.offset.reads → x ∉ hostLocals)
    (dstInputs : ∀ x, x ∈ dst.offset.reads → x ∉ hostLocals)
    (srcBinding : env src.memory = some (.global, sourceMemory))
    (dstBinding : env dst.memory = some (.global, targetMemory))
    (srcBound : (sourceBase + count) * 4 < 2^64)
    (dstBound : (targetBase + count) * 4 < 2^64)
    (separate : sourceMemory ≠ targetMemory ∨ sourceBase + count ≤ targetBase ∨ targetBase + count ≤ sourceBase)
    (owned : Resource) (valid : owned.Valid Stdlib.TiledMatmul.scale) (free : owned.TokenFree)
    (full : ∀ a, OwnedCell.amount (owned.memory a) = 0 ∨ OwnedCell.amount (owned.memory a) = Stdlib.TiledMatmul.scale.denominator)
    (srcPresent : ∀ item, item < count → ∀ i, i < 4 →
      OwnedCell.amount (owned.memory ⟨.global, sourceMemory, BitVec.ofNat 64 ((sourceBase + item) * 4 + i), 0⟩) ≠ 0)
    (dstPresent : ∀ item, item < count → ∀ i, i < 4 →
      OwnedCell.amount (owned.memory ⟨.global, targetMemory, BitVec.ofNat 64 ((targetBase + item) * 4 + i), 0⟩) ≠ 0) :
    CommandDerives Stdlib.TiledMatmul.scale Stdlib.functions env none (fun s r => s = caller ∧ r = owned)
      (residual n src dst)
      (fun s r => s = caller.update "g" (.grid (Elementwise.grid count)) ∧ r.Valid Stdlib.TiledMatmul.scale ∧ r.TokenFree ∧
        OwnedMemory.HasShares (fun a => OwnedCell.amount (owned.memory a)) r.memory ∧ owned.credits ≤ r.credits) R := by
  rw [program_body]
  apply Elementwise.host valid free positive bounded countEval
  let launched := caller.update "g" (.grid (Elementwise.grid count))
  have keep : Unchanged ["g"] caller launched := Unchanged.update Unchanged.refl (by simp)
  have countInputs' : ∀ x, x ∈ n.reads → x ∉ threadLocals :=
    fun x hx h => countInputs x hx (List.mem_cons_of_mem _ h)
  have srcInputs' : ∀ x, x ∈ src.offset.reads → x ∉ threadLocals :=
    fun x hx h => srcInputs x hx (List.mem_cons_of_mem _ h)
  have dstInputs' : ∀ x, x ∈ dst.offset.reads → x ∉ threadLocals :=
    fun x hx h => dstInputs x hx (List.mem_cons_of_mem _ h)
  have countEval' := (keep.eval (expression := .mul n (lit hiddenSize)) (fun x hx h => by
    simp only [lit, AExpr.reads, List.mem_append, List.not_mem_nil, or_false] at hx
    apply countInputs x hx
    simp only [List.mem_cons, List.not_mem_nil, or_false] at h
    subst x; simp [hostLocals])).trans countEval
  have srcBase' := (keep.eval (expression := src.offset) (fun x hx h => srcInputs x hx (by
    simp only [List.mem_cons, List.not_mem_nil, or_false] at h; subst x; simp [hostLocals]))).trans srcBase
  have dstBase' := (keep.eval (expression := dst.offset) (fun x hx h => dstInputs x hx (by
    simp only [List.mem_cons, List.not_mem_nil, or_false] at h; subst x; simp [hostLocals]))).trans dstBase
  apply region_certificate (Elementwise.grid_bounded positive bounded)
    (by change count ≤ (count+127)/128*128; omega) (by omega)
    countEval' countUniform countInputs' srcBase' dstBase' srcUniform dstUniform srcInputs' dstInputs'
    srcBinding dstBinding srcBound dstBound separate owned.memory valid.memory full srcPresent dstPresent

end Residual
end CatenaLean.Models.Qwen3.Proofs
