import Qwen3.Proofs.Elementwise
import Qwen3.Proofs.Scalars
import Qwen3.Proofs.Distribution

namespace CatenaLean.Models.Qwen3.Proofs
namespace Gate

def locals : List Var := ["a", "b", "factor", "bits", "byte", "temp"]

def active (dst src : Tensor) : Stmt := sequence [
  read "a" dst (v "item"), read "b" src (v "item"),
  .call ["factor"] "f32.neg" [v "a"],
  .call ["factor"] "f32.exp" [v "factor"],
  write dst (v "item") (.mul (.div (v "a") (.add (fnat 1) (v "factor"))) (v "b"))]

theorem active_derivation {source target : Nat → Address}
    (valid : owned.Valid scale) (shape : OwnedMemory.HasShares shares owned.memory)
    (readable : ∀ i, i < 4 → 0 < shares (source i))
    (writable : ∀ i, i < 4 → shares (target i) = scale.denominator)
    (locations : ∀ s, Unchanged locals entry s → ∀ i, i < 4 →
      (address src (v "item") i).eval env s ctx = some (source i) ∧
      (address dst (v "item") i).eval env s ctx = some (target i)) :
    Derives scale table key Stdlib.functions env ctx (fun s r => s = entry ∧ r = owned)
      (active dst src) (fun s r => Unchanged locals entry s ∧ Preserved scale shares owned r) R := by
  apply Derives.seq (read_footprint (out := "a") valid shape
    (fun i hi => by rw [writable i hi]; exact scale.positive)
    (fun s keep i hi => (locations s (keep.weaken (by decide)) i hi).2))
  apply Derives.pointwise
  rintro s r ⟨⟨a, aEq⟩, keepA, rEq⟩
  subst r
  have keptA : Unchanged locals entry s := keepA.weaken (by decide)
  apply Derives.seq (read_footprint (out := "b") valid shape readable
    (fun s' keep i hi => (locations s' (keptA.trans keep (fun _ h => h) (by decide)) i hi).1))
  apply Derives.pointwise
  rintro s' r ⟨⟨b, bEq⟩, keepB, rEq⟩
  subst r
  have keptB : Unchanged locals entry s' := keptA.trans keepB (fun _ h => h) (by decide)
  have aEq' := (keepB "a" (by decide)).trans aEq
  apply Derives.seq (neg_float (value := a) valid (by simp [v, AExpr.eval, aEq', Value.localValue]))
  apply Derives.pointwise
  rintro s'' r ⟨⟨negative, negativeEq⟩, keepNeg, rEq⟩
  subst r
  have keptNeg : Unchanged locals entry s'' := keptB.trans keepNeg (fun _ h => h) (by decide)
  apply Derives.seq (exp_float (value := negative) valid (by simp [v, AExpr.eval, negativeEq, Value.localValue]))
  apply Derives.pointwise
  rintro s''' r ⟨⟨factor, factorEq⟩, keepExp, rEq⟩
  subst r
  have keptExp : Unchanged locals entry s''' := keptNeg.trans keepExp (fun _ h => h) (by decide)
  have aEq'' := (keepExp "a" (by decide)).trans ((keepNeg "a" (by decide)).trans aEq')
  have bEq' := (keepExp "b" (by decide)).trans ((keepNeg "b" (by decide)).trans bEq)
  apply Derives.seq (Q := fun s r => Unchanged locals entry s ∧ Preserved scale shares owned r)
  · have store := write_footprint (table := table) (thread := key) (R := R) valid shape
      (expression := .mul (.div (v "a") (.add (fnat 1) (v "factor"))) (v "b"))
      (value := (a.map₂ (· / ·) ((⟨BitVec.ofNat 32 (UInt64.ofNat 1).toFloat32.toBits.toNat⟩ : F32).map₂ (· + ·) factor)).map₂ (· * ·) b)
      (by simp [v, fnat, fbits, AExpr.eval, aEq'', bEq', factorEq, Value.localValue, Value.arithmetic, ArithmeticOp.evalF32])
      writable (fun s keep i hi => (locations s (keptExp.trans keep (fun _ h => h) (by decide)) i hi).2)
    refine Derives.consequence (fun _ _ h => h) store ?_ (fun _ _ h => h)
    rintro s r ⟨keep, preserved⟩
    exact ⟨keptExp.trans keep (fun _ h => h) (by decide), preserved⟩
  · exact Derives.skip

def threadLocals : List Var := "item" :: locals

theorem thread_body {source target : Nat → Address}
    (valid : owned.Valid scale) (shape : OwnedMemory.HasShares shares owned.memory)
    (itemEval : (AExpr.thread .threadId).eval caller ctx = some (.u64 (BitVec.ofNat 64 item)))
    (itemBound : item < 2^64) (countBound : count < 2^64)
    (countEval : ∀ s, Unchanged threadLocals caller s →
      (AExpr.mul n (lit intermediateSize)).eval s ctx = some (.u64 (BitVec.ofNat 64 count)))
    (readable : item < count → ∀ i, i < 4 → 0 < shares (source i))
    (writable : item < count → ∀ i, i < 4 → shares (target i) = scale.denominator)
    (locations : ∀ s, Unchanged threadLocals caller s → s "item" = .u64 (BitVec.ofNat 64 item) →
      ∀ i, i < 4 → (address src (v "item") i).eval env s ctx = some (source i) ∧
        (address dst (v "item") i).eval env s ctx = some (target i)) :
    Derives scale table key Stdlib.functions env ctx (fun s r => s = caller ∧ r = owned)
      (Elementwise.body (.mul n (lit intermediateSize)) (active dst src))
      (fun s r => Unchanged threadLocals caller s ∧ Preserved scale shares owned r) R := by
  apply Elementwise.thread_body threadLocals (by simp [threadLocals]) valid shape itemEval itemBound countBound countEval
  intro inside
  have kept : Unchanged threadLocals caller (caller.update "item" (.u64 (BitVec.ofNat 64 item))) :=
    Unchanged.update Unchanged.refl (by simp [threadLocals])
  have checked := active_derivation (table := table) (key := key) (R := R) valid shape
    (readable inside) (writable inside) (fun s keep => locations s
      (kept.trans keep (fun _ h => h) (by simp [threadLocals])) (by simpa using keep "item" (by decide)))
  exact Derives.consequence (fun _ _ h => h) checked
    (fun _ _ h => ⟨h.1.weaken (by simp [threadLocals]), h.2⟩) (fun _ _ h => h)

def body (n : AExpr) (l : Layout AExpr) : Stmt :=
  Elementwise.body (.mul n (lit intermediateSize)) (active (scratch l.gate) (scratch l.up))

theorem program_body : feedForwardGate n l = sequence [
    .call ["g"] "grid.make" [.div (.add (.mul n (lit intermediateSize)) (lit 127)) (lit 128), lit 128],
    .parallelFor "g" (body n l)] := rfl

set_option maxRecDepth 4096 in
theorem fragment : KernelFragment (body n l) Stdlib.functions := by
  unfold body Elementwise.body active sequence read write loadWord
  dsimp only [List.map, sequence]
  repeat first
    | exact ⟨Stdlib.u8ToU64, _, rfl, rfl, Stdlib.u8ToU64_contract⟩
    | exact ⟨Stdlib.u64BitsToF32, _, rfl, rfl, Stdlib.u64BitsToF32_contract⟩
    | exact ⟨Stdlib.f32BitsToU64, _, rfl, rfl, Stdlib.f32BitsToU64_contract⟩
    | exact ⟨Stdlib.u64ToU8, _, rfl, rfl, Stdlib.u64ToU8_contract⟩
    | exact ⟨Stdlib.f32Neg, _, rfl, rfl, Stdlib.f32Neg_contract⟩
    | exact ⟨Stdlib.f32Exp, _, rfl, rfl, Stdlib.f32Exp_contract⟩
    | constructor

/-- Collective certificate for the exact feed-forward gate launch. -/
theorem certificate
    (gridBound : grid.Bounded)
    (memory : OwnedMemory) (valid : memory.Valid Stdlib.TiledMatmul.scale)
    (shares : ThreadKey → Address → Nat)
    (balanced : ∀ a, ((Stdlib.TiledMatmul.gridKeys grid).map fun key => shares key a).sum =
      OwnedCell.amount (memory a))
    (countBound : count < 2^64)
    (countEval : ∀ s, Unchanged threadLocals caller s →
      (AExpr.mul n (lit intermediateSize)).eval s (some ⟨grid, t⟩) = some (.u64 (BitVec.ofNat 64 count)))
    (countUniform : ∀ s t', (AExpr.mul n (lit intermediateSize)).eval s (some ⟨grid, t'⟩) =
      (AExpr.mul n (lit intermediateSize)).eval s (some ⟨grid, t⟩))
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
        (address (scratch l.up) (v "item") i).eval env s (some ⟨grid, ⟨b, tid⟩⟩) = some (source ⟨b.val, tid.val⟩ i) ∧
        (address (scratch l.gate) (v "item") i).eval env s (some ⟨grid, ⟨b, tid⟩⟩) = some (target ⟨b.val, tid.val⟩ i)) :
    Nonempty (KernelCertificate Stdlib.TiledMatmul.scale Stdlib.functions env grid (body n l) caller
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
      have threadProof := thread_body (table := fun _ => False) (key := ⟨b.val, tid.val⟩)
        (R := fun _ _ => False) valid shape
        (by rfl) itemBound countBound
        (fun s keep => (countUniform s ⟨b, tid⟩).trans (countEval s keep))
        (readable b tid) (writable b tid)
        (fun s keep index i hi => locations b tid s keep index i hi)
      refine Derives.consequence (fun _ _ h => h) threadProof ?_ (fun _ _ h => h)
      rintro s r ⟨_, preserved⟩
      exact ⟨preserved.shape, by rw [preserved.sync]; exact finished⟩)

/-- Instantiate the gate certificate from its two disjoint workspace regions. -/
theorem region_certificate
    (gridBound : grid.Bounded)
    (coverage : count ≤ grid.blockCount * grid.threadsPerBlock)
    (countBound : count < 2^64)
    (countEval : (AExpr.mul n (lit intermediateSize)).eval caller none = some (.u64 (BitVec.ofNat 64 count)))
    (countUniform : ∀ s ctx, (AExpr.mul n (lit intermediateSize)).eval s ctx =
      (AExpr.mul n (lit intermediateSize)).eval s none)
    (countInputs : ∀ x, x ∈ n.reads → x ∉ threadLocals)
    (srcBase : (scratch l.up).offset.eval caller none = some (.u64 (BitVec.ofNat 64 sourceBase)))
    (dstBase : (scratch l.gate).offset.eval caller none = some (.u64 (BitVec.ofNat 64 targetBase)))
    (srcUniform : ∀ s ctx, (scratch l.up).offset.eval s ctx = (scratch l.up).offset.eval s none)
    (dstUniform : ∀ s ctx, (scratch l.gate).offset.eval s ctx = (scratch l.gate).offset.eval s none)
    (srcInputs : ∀ x, x ∈ (scratch l.up).offset.reads → x ∉ threadLocals)
    (dstInputs : ∀ x, x ∈ (scratch l.gate).offset.reads → x ∉ threadLocals)
    (srcBinding : env (scratch l.up).memory = some (.global, sourceMemory))
    (dstBinding : env (scratch l.gate).memory = some (.global, targetMemory))
    (srcBound : (sourceBase + count) * 4 < 2^64)
    (dstBound : (targetBase + count) * 4 < 2^64)
    (separate : sourceMemory ≠ targetMemory ∨ sourceBase + count ≤ targetBase ∨ targetBase + count ≤ sourceBase)
    (memory : OwnedMemory) (valid : memory.Valid Stdlib.TiledMatmul.scale)
    (full : ∀ a, OwnedCell.amount (memory a) = 0 ∨ OwnedCell.amount (memory a) = Stdlib.TiledMatmul.scale.denominator)
    (srcPresent : ∀ item, item < count → ∀ i, i < 4 →
      OwnedCell.amount (memory ⟨.global, sourceMemory, BitVec.ofNat 64 ((sourceBase + item) * 4 + i), 0⟩) ≠ 0)
    (dstPresent : ∀ item, item < count → ∀ i, i < 4 →
      OwnedCell.amount (memory ⟨.global, targetMemory, BitVec.ofNat 64 ((targetBase + item) * 4 + i), 0⟩) ≠ 0) :
    Nonempty (KernelCertificate Stdlib.TiledMatmul.scale Stdlib.functions env grid (body n l) caller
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
    · simpa only [source, Nat.add_assoc] using address_eval (scratch l.up) (v "item") i
        ((srcUniform s _).trans ((keep.eval srcInputs).trans srcBase))
        (by simp [v, AExpr.eval, itemEq, Value.localValue]) srcBinding
    · simpa only [target, Nat.add_assoc] using address_eval (scratch l.gate) (v "item") i
        ((dstUniform s _).trans ((keep.eval dstInputs).trans dstBase))
        (by simp [v, AExpr.eval, itemEq, Value.localValue]) dstBinding

def hostLocals : List Var := "g" :: threadLocals

/-- Complete host gate command, including grid construction and padded threads. -/
theorem host
    (positive : 0 < count) (bounded : count+127 < 2^64)
    (countEval : (AExpr.mul n (lit intermediateSize)).eval caller none = some (.u64 (BitVec.ofNat 64 count)))
    (countUniform : ∀ s ctx, (AExpr.mul n (lit intermediateSize)).eval s ctx =
      (AExpr.mul n (lit intermediateSize)).eval s none)
    (countInputs : ∀ x, x ∈ n.reads → x ∉ hostLocals)
    (srcBase : (scratch l.up).offset.eval caller none = some (.u64 (BitVec.ofNat 64 sourceBase)))
    (dstBase : (scratch l.gate).offset.eval caller none = some (.u64 (BitVec.ofNat 64 targetBase)))
    (srcUniform : ∀ s ctx, (scratch l.up).offset.eval s ctx = (scratch l.up).offset.eval s none)
    (dstUniform : ∀ s ctx, (scratch l.gate).offset.eval s ctx = (scratch l.gate).offset.eval s none)
    (srcInputs : ∀ x, x ∈ (scratch l.up).offset.reads → x ∉ hostLocals)
    (dstInputs : ∀ x, x ∈ (scratch l.gate).offset.reads → x ∉ hostLocals)
    (srcBinding : env (scratch l.up).memory = some (.global, sourceMemory))
    (dstBinding : env (scratch l.gate).memory = some (.global, targetMemory))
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
      (feedForwardGate n l)
      (fun s r => s = caller.update "g" (.grid (Elementwise.grid count)) ∧ r.Valid Stdlib.TiledMatmul.scale ∧ r.TokenFree ∧
        OwnedMemory.HasShares (fun a => OwnedCell.amount (owned.memory a)) r.memory ∧ owned.credits ≤ r.credits) R := by
  rw [program_body]
  apply Elementwise.host valid free positive bounded countEval
  let launched := caller.update "g" (.grid (Elementwise.grid count))
  have keep : Unchanged ["g"] caller launched := Unchanged.update Unchanged.refl (by simp)
  have countInputs' : ∀ x, x ∈ n.reads → x ∉ threadLocals :=
    fun x hx h => countInputs x hx (List.mem_cons_of_mem _ h)
  have srcInputs' : ∀ x, x ∈ (scratch l.up).offset.reads → x ∉ threadLocals :=
    fun x hx h => srcInputs x hx (List.mem_cons_of_mem _ h)
  have dstInputs' : ∀ x, x ∈ (scratch l.gate).offset.reads → x ∉ threadLocals :=
    fun x hx h => dstInputs x hx (List.mem_cons_of_mem _ h)
  have countEval' := (keep.eval (expression := .mul n (lit intermediateSize)) (fun x hx h => by
    simp only [lit, AExpr.reads, List.mem_append, List.not_mem_nil, or_false] at hx
    apply countInputs x hx
    simp only [List.mem_cons, List.not_mem_nil, or_false] at h
    subst x; simp [hostLocals])).trans countEval
  have srcBase' := (keep.eval (expression := (scratch l.up).offset) (fun x hx h => srcInputs x hx (by
    simp only [List.mem_cons, List.not_mem_nil, or_false] at h; subst x; simp [hostLocals]))).trans srcBase
  have dstBase' := (keep.eval (expression := (scratch l.gate).offset) (fun x hx h => dstInputs x hx (by
    simp only [List.mem_cons, List.not_mem_nil, or_false] at h; subst x; simp [hostLocals]))).trans dstBase
  apply region_certificate (Elementwise.grid_bounded positive bounded)
    (by change count ≤ (count+127)/128*128; omega) (by omega)
    countEval' countUniform countInputs' srcBase' dstBase' srcUniform dstUniform srcInputs' dstInputs'
    srcBinding dstBinding srcBound dstBound separate owned.memory valid.memory full srcPresent dstPresent

end Gate
end CatenaLean.Models.Qwen3.Proofs
