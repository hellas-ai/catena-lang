import Qwen3.Proofs.Elementwise
import Qwen3.Proofs.Tokens
import Qwen3.Proofs.Distribution

namespace CatenaLean.Models.Qwen3.Proofs
namespace Embedding

def locals : List Var := ["token", "a", "bits", "byte", "temp"]

def active (dst : Tensor) : Stmt := sequence [
  loadWord "token" (tensor "tokens") (.div (v "item") (lit hiddenSize)),
  read "a" (tensor "weights") (matrixIndex (v "token") hiddenSize (.mod (v "item") (lit hiddenSize))),
  write dst (v "item") (v "a")]

theorem active_derivation {token source target : Nat → Address} {bytes : Nat → BitVec 8}
    (valid : owned.Valid scale) (shape : OwnedMemory.HasShares shares owned.memory)
    (tokenCells : ∀ i, i < 4 → ∃ share, owned.memory (token i) = some ⟨bytes i, share⟩)
    (sourceRead : ∀ i, i < 4 → 0 < shares (source i))
    (targetWrite : ∀ i, i < 4 → shares (target i) = scale.denominator)
    (tokenLocations : ∀ s, Unchanged ["token", "byte", "temp"] entry s → ∀ i, i < 4 →
      (address (tensor "tokens") (.div (v "item") (lit hiddenSize)) i).eval env s ctx = some (token i))
    (locations : ∀ s, Unchanged locals entry s → s "token" = .u64 (wordValue bytes 4) → ∀ i, i < 4 →
      (address (tensor "weights") (matrixIndex (v "token") hiddenSize (.mod (v "item") (lit hiddenSize))) i).eval env s ctx = some (source i) ∧
      (address dst (v "item") i).eval env s ctx = some (target i)) :
    Derives scale table key Stdlib.functions env ctx (fun s r => s = entry ∧ r = owned)
      (active dst) (fun s r => Unchanged locals entry s ∧ Preserved scale shares owned r) R := by
  apply Derives.seq (load_word (out := "token") valid (by decide) (by decide) tokenCells
    (fun s keep => tokenLocations s (by
      intro x hx
      simp only [List.mem_cons, List.not_mem_nil, or_false, not_or] at hx
      exact keep x hx.1 hx.2.1 hx.2.2)))
  have kept : Unchanged locals entry (wordPrefix entry "token" bytes 4) := by
    intro x hx
    have ht : x ≠ "token" := fun h => hx (by simp [locals, h])
    have hb : x ≠ "byte" := fun h => hx (by simp [locals, h])
    have hp : x ≠ "temp" := fun h => hx (by simp [locals, h])
    exact wordPrefix_unchanged ht hb hp
  apply Derives.seq (read_footprint (out := "a") valid shape sourceRead
    (fun s keep i hi => (locations s (kept.trans keep (fun _ h => h) (by decide))
      ((keep "token" (by decide)).trans wordPrefix_value) i hi).1))
  apply Derives.pointwise
  rintro s r ⟨⟨a, aEq⟩, keepRead, rEq⟩
  subst r
  have keptRead : Unchanged locals entry s := kept.trans keepRead (fun _ h => h) (by decide)
  have tokenEq := (keepRead "token" (by decide)).trans wordPrefix_value
  apply Derives.seq (Q := fun s r => Unchanged locals entry s ∧ Preserved scale shares owned r)
  · have store := write_footprint (table := table) (thread := key) (R := R) valid shape
      (expression := v "a") (value := a) (by simp [v, AExpr.eval, aEq, Value.localValue])
      targetWrite (fun s keep i hi => (locations s (keptRead.trans keep (fun _ h => h) (by decide))
        ((keep "token" (by decide)).trans tokenEq) i hi).2)
    refine Derives.consequence (fun _ _ h => h) store ?_ (fun _ _ h => h)
    rintro s r ⟨keep, preserved⟩
    exact ⟨keptRead.trans keep (fun _ h => h) (by decide), preserved⟩
  · exact Derives.skip

def threadLocals : List Var := "item" :: locals

def body (n : AExpr) (l : Layout AExpr) : Stmt :=
  Elementwise.body (.mul n (lit hiddenSize)) (active (scratch l.hidden))

theorem program_body : embedding n l = sequence [
    .call ["g"] "grid.make" [.div (.add (.mul n (lit hiddenSize)) (lit 127)) (lit 128), lit 128],
    .parallelFor "g" (body n l)] := rfl

theorem thread_body {token source target : Nat → Address} {bytes : Nat → BitVec 8}
    (valid : owned.Valid scale) (shape : OwnedMemory.HasShares shares owned.memory)
    (itemEval : (AExpr.thread .threadId).eval caller ctx = some (.u64 (BitVec.ofNat 64 item)))
    (itemBound : item < 2^64) (countBound : count < 2^64)
    (countEval : ∀ s, Unchanged threadLocals caller s →
      (AExpr.mul n (lit hiddenSize)).eval s ctx = some (.u64 (BitVec.ofNat 64 count)))
    (tokenCells : item < count → ∀ i, i < 4 → ∃ share, owned.memory (token i) = some ⟨bytes i, share⟩)
    (sourceRead : item < count → ∀ i, i < 4 → 0 < shares (source i))
    (targetWrite : item < count → ∀ i, i < 4 → shares (target i) = scale.denominator)
    (tokenLocations : ∀ s, Unchanged threadLocals caller s → s "item" = .u64 (BitVec.ofNat 64 item) → ∀ i, i < 4 →
      (address (tensor "tokens") (.div (v "item") (lit hiddenSize)) i).eval env s ctx = some (token i))
    (locations : ∀ s, Unchanged threadLocals caller s → s "item" = .u64 (BitVec.ofNat 64 item) →
      s "token" = .u64 (wordValue bytes 4) → ∀ i, i < 4 →
      (address (tensor "weights") (matrixIndex (v "token") hiddenSize (.mod (v "item") (lit hiddenSize))) i).eval env s ctx = some (source i) ∧
      (address (scratch l.hidden) (v "item") i).eval env s ctx = some (target i)) :
    Derives scale table key Stdlib.functions env ctx (fun s r => s = caller ∧ r = owned)
      (body n l) (fun s r => Unchanged threadLocals caller s ∧ Preserved scale shares owned r) R := by
  apply Elementwise.thread_body threadLocals (by simp [threadLocals]) valid shape itemEval itemBound countBound countEval
  intro inside
  have kept : Unchanged threadLocals caller (caller.update "item" (.u64 (BitVec.ofNat 64 item))) :=
    Unchanged.update Unchanged.refl (by simp [threadLocals])
  have checked := active_derivation (table := table) (key := key) (R := R) valid shape
    (tokenCells inside) (sourceRead inside) (targetWrite inside)
    (fun s keep => tokenLocations s (kept.trans keep (fun _ h => h) (by decide))
      (by simpa using keep "item" (by decide)))
    (fun s keep => locations s (kept.trans keep (fun _ h => h) (by simp [threadLocals]))
      (by simpa using keep "item" (by decide)))
  exact Derives.consequence (fun _ _ h => h) checked
    (fun _ _ h => ⟨h.1.weaken (by simp [threadLocals]), h.2⟩) (fun _ _ h => h)

set_option maxRecDepth 4096 in
theorem fragment : KernelFragment (body n l) Stdlib.functions := by
  unfold body Elementwise.body active sequence read write loadWord
  dsimp only [List.map, sequence]
  repeat first
    | exact ⟨Stdlib.u8ToU64, _, rfl, rfl, Stdlib.u8ToU64_contract⟩
    | exact ⟨Stdlib.u64BitsToF32, _, rfl, rfl, Stdlib.u64BitsToF32_contract⟩
    | exact ⟨Stdlib.f32BitsToU64, _, rfl, rfl, Stdlib.f32BitsToU64_contract⟩
    | exact ⟨Stdlib.u64ToU8, _, rfl, rfl, Stdlib.u64ToU8_contract⟩
    | constructor

theorem certificate
    (gridBound : grid.Bounded)
    (memory : OwnedMemory) (valid : memory.Valid Stdlib.TiledMatmul.scale)
    (shares : ThreadKey → Address → Nat)
    (balanced : ∀ a, ((Stdlib.TiledMatmul.gridKeys grid).map fun key => shares key a).sum = OwnedCell.amount (memory a))
    (countBound : count < 2^64)
    (countEval : ∀ s, Unchanged threadLocals caller s → ∀ ctx,
      (AExpr.mul n (lit hiddenSize)).eval s ctx = some (.u64 (BitVec.ofNat 64 count)))
    (token source target : ThreadKey → Nat → Address) (bytes : ThreadKey → Nat → BitVec 8)
    (tokenCells : ∀ (b : Fin grid.blockCount) (tid : Fin grid.threadsPerBlock),
      b.val*grid.threadsPerBlock+tid.val < count → ∀ i, i < 4 →
        ∃ share, memory (token ⟨b.val, tid.val⟩ i) = some ⟨bytes ⟨b.val, tid.val⟩ i, share⟩)
    (tokenRead : ∀ (b : Fin grid.blockCount) (tid : Fin grid.threadsPerBlock),
      b.val*grid.threadsPerBlock+tid.val < count → ∀ i, i < 4 →
        0 < shares ⟨b.val, tid.val⟩ (token ⟨b.val, tid.val⟩ i))
    (sourceRead : ∀ (b : Fin grid.blockCount) (tid : Fin grid.threadsPerBlock),
      b.val*grid.threadsPerBlock+tid.val < count → ∀ i, i < 4 →
        0 < shares ⟨b.val, tid.val⟩ (source ⟨b.val, tid.val⟩ i))
    (targetWrite : ∀ (b : Fin grid.blockCount) (tid : Fin grid.threadsPerBlock),
      b.val*grid.threadsPerBlock+tid.val < count → ∀ i, i < 4 →
        shares ⟨b.val, tid.val⟩ (target ⟨b.val, tid.val⟩ i) = Stdlib.TiledMatmul.scale.denominator)
    (tokenLocations : ∀ (b : Fin grid.blockCount) (tid : Fin grid.threadsPerBlock) s,
      Unchanged threadLocals caller s → s "item" = .u64 (BitVec.ofNat 64 (b.val*grid.threadsPerBlock+tid.val)) →
      ∀ i, i < 4 →
        (address (tensor "tokens") (.div (v "item") (lit hiddenSize)) i).eval env s (some ⟨grid, ⟨b, tid⟩⟩) = some (token ⟨b.val, tid.val⟩ i))
    (locations : ∀ (b : Fin grid.blockCount) (tid : Fin grid.threadsPerBlock) s,
      Unchanged threadLocals caller s → s "item" = .u64 (BitVec.ofNat 64 (b.val*grid.threadsPerBlock+tid.val)) →
      s "token" = .u64 (wordValue (bytes ⟨b.val, tid.val⟩) 4) → ∀ i, i < 4 →
        (address (tensor "weights") (matrixIndex (v "token") hiddenSize (.mod (v "item") (lit hiddenSize))) i).eval env s (some ⟨grid, ⟨b, tid⟩⟩) = some (source ⟨b.val, tid.val⟩ i) ∧
        (address (scratch l.hidden) (v "item") i).eval env s (some ⟨grid, ⟨b, tid⟩⟩) = some (target ⟨b.val, tid.val⟩ i)) :
    Nonempty (KernelCertificate Stdlib.TiledMatmul.scale Stdlib.functions env grid (body n l) caller
      ⟨memory, 0, TokenMap.empty, TokenMap.empty⟩
      (fun s r => s = caller ∧ r.TokenFree ∧ OwnedMemory.HasShares (fun a => OwnedCell.amount (memory a)) r.memory)) := by
  have bounds := gridBound
  simp only [Grid.Bounded, Grid.valid, Bool.and_eq_true, decide_eq_true_eq] at bounds
  simpa only [Nat.mul_zero] using Parallel.certificate_values bounds.1.2 memory valid shares 0 balanced fragment
    (fun b tid owned valid shape finished _ memoryEq => by
      have itemBound : b.val*grid.threadsPerBlock+tid.val < 2^64 := by
        have lim := Nat.mul_le_mul_right grid.threadsPerBlock (Nat.succ_le_of_lt b.isLt)
        have lane := tid.isLt
        simp only [Nat.succ_mul] at lim
        omega
      have cells (inside : b.val*grid.threadsPerBlock+tid.val < count) (i : Nat) (hi : i < 4) :
          ∃ share, owned.memory (token ⟨b.val, tid.val⟩ i) = some ⟨bytes ⟨b.val, tid.val⟩ i, share⟩ := by
        obtain ⟨share, found⟩ := tokenCells b tid inside i hi
        refine ⟨shares ⟨b.val, tid.val⟩ (token ⟨b.val, tid.val⟩ i), ?_⟩
        rw [memoryEq]
        simp [OwnedMemory.withShares, Nat.ne_of_gt (tokenRead b tid inside i hi), found]
      have checked := thread_body (table := fun _ => False) (key := ⟨b.val, tid.val⟩) (R := fun _ _ => False)
        valid shape (by rfl) itemBound countBound (fun s keep => countEval s keep _)
        cells (sourceRead b tid) (targetWrite b tid) (tokenLocations b tid) (locations b tid)
      refine Derives.consequence (fun _ _ h => h) checked ?_ (fun _ _ h => h)
      rintro s r ⟨_, preserved⟩
      exact ⟨preserved.shape, by rw [preserved.sync]; exact finished⟩)

/-- Instantiate embedding permissions using the token-validation result. The
lookup index is the decoded token value, not a clipped or modulo token ID. -/
theorem region_certificate
    (gridBound : grid.Bounded) (coverage : rows*hiddenSize ≤ grid.blockCount*grid.threadsPerBlock)
    (countBound : rows*hiddenSize < 2^64)
    (countEval : (AExpr.mul n (lit hiddenSize)).eval caller none = some (.u64 (BitVec.ofNat 64 (rows*hiddenSize))))
    (countUniform : ∀ s ctx, (AExpr.mul n (lit hiddenSize)).eval s ctx = (AExpr.mul n (lit hiddenSize)).eval s none)
    (countInputs : ∀ x, x ∈ n.reads → x ∉ threadLocals)
    (baseEval : l.hidden.eval caller none = some (.u64 (BitVec.ofNat 64 base)))
    (baseUniform : ∀ s ctx, l.hidden.eval s ctx = l.hidden.eval s none)
    (baseInputs : ∀ x, x ∈ l.hidden.reads → x ∉ threadLocals)
    (tokenBinding : env "tokens" = some (.global, tokens))
    (weightBinding : env "weights" = some (.global, weights))
    (targetBinding : env "workspace" = some (.global, workspace))
    (tokenSeparate : tokens ≠ workspace) (weightSeparate : weights ≠ workspace)
    (regionBound : (base+rows*hiddenSize)*4 < 2^64)
    (memory : OwnedMemory) (valid : memory.Valid Stdlib.TiledMatmul.scale)
    (full : ∀ a, OwnedCell.amount (memory a) = 0 ∨ OwnedCell.amount (memory a) = Stdlib.TiledMatmul.scale.denominator)
    (contents : Nat → Nat → BitVec 8) (validated : TokensValid contents rows)
    (tokenCells : ∀ row, row < rows → ∀ i, i < 4 →
      ∃ share, memory ⟨.global, tokens, BitVec.ofNat 64 (row*4+i), 0⟩ = some ⟨contents row i, share⟩)
    (weightPresent : ∀ word, word < embeddingWords → ∀ i, i < 4 →
      OwnedCell.amount (memory ⟨.global, weights, BitVec.ofNat 64 (word*4+i), 0⟩) ≠ 0)
    (targetPresent : ∀ item, item < rows*hiddenSize → ∀ i, i < 4 →
      OwnedCell.amount (memory ⟨.global, workspace, BitVec.ofNat 64 ((base+item)*4+i), 0⟩) ≠ 0) :
    Nonempty (KernelCertificate Stdlib.TiledMatmul.scale Stdlib.functions env grid (body n l) caller
      ⟨memory, 0, TokenMap.empty, TokenMap.empty⟩
      (fun s r => s = caller ∧ r.TokenFree ∧ OwnedMemory.HasShares (fun a => OwnedCell.amount (memory a)) r.memory)) := by
  have limits := gridBound
  simp only [Grid.Bounded, Grid.valid, Bool.and_eq_true, decide_eq_true_eq] at limits
  let item (key : ThreadKey) := key.block*grid.threadsPerBlock+key.thread
  let bytes (key : ThreadKey) := contents (item key / hiddenSize)
  let token (key : ThreadKey) (i : Nat) : Address := ⟨.global, tokens, BitVec.ofNat 64 ((item key/hiddenSize)*4+i), 0⟩
  let source (key : ThreadKey) (i : Nat) : Address :=
    ⟨.global, weights, BitVec.ofNat 64 (((wordValue (bytes key) 4).toNat*hiddenSize+item key%hiddenSize)*4+i), 0⟩
  let target (key : ThreadKey) (i : Nat) : Address := ⟨.global, workspace, BitVec.ofNat 64 ((base+item key)*4+i), 0⟩
  let writer := Distribution.wordWriter grid workspace base (rows*hiddenSize)
  let permissions := Distribution.shares grid memory writer
  have rowBound {key : ThreadKey} (inside : item key < rows*hiddenSize) : item key/hiddenSize < rows :=
    (Nat.div_lt_iff_lt_mul (by decide)).mpr inside
  have itemBound (b : Fin grid.blockCount) (tid : Fin grid.threadsPerBlock) : item ⟨b.val, tid.val⟩ < 2^64 := by
    have lim := Nat.mul_le_mul_right grid.threadsPerBlock (Nat.succ_le_of_lt b.isLt)
    have lane := tid.isLt
    simp only [Nat.succ_mul] at lim
    dsimp [item]; omega
  apply certificate gridBound memory valid permissions
    (Distribution.balanced gridBound full (fun _ _ h => Distribution.wordWriter_member limits.1.2 coverage h)) countBound
    (fun s keep ctx => (countUniform s ctx).trans ((keep.eval (by
      intro x hx
      simp only [lit, AExpr.reads, List.mem_append, List.not_mem_nil, or_false] at hx
      exact countInputs x hx)).trans countEval)) token source target bytes
  · intro b tid inside i hi
    exact tokenCells _ (rowBound (key := ⟨b.val, tid.val⟩) inside) i hi
  · intro b tid inside i hi
    obtain ⟨share, found⟩ := tokenCells _ (rowBound (key := ⟨b.val, tid.val⟩) inside) i hi
    apply Distribution.readable
    · have positive := (valid.2 _ _ found).1
      simpa only [token, found, OwnedCell.amount, Option.map_some, Option.getD_some] using Nat.ne_of_gt positive
    · exact Distribution.wordWriter_outside (Or.inr (Or.inl tokenSeparate))
  · intro b tid inside i hi
    apply Distribution.readable
    · apply weightPresent
      · exact matrix_index_bound (validated _ (rowBound (key := ⟨b.val, tid.val⟩) inside)) (Nat.mod_lt _ (by decide))
      · exact hi
    · exact Distribution.wordWriter_outside (Or.inr (Or.inl weightSeparate))
  · intro b tid inside i hi
    apply Distribution.writable (targetPresent _ inside i hi)
    have h := Distribution.wordWriter_at (grid := grid) (memory := workspace) inside hi regionBound
    have div : (b.val*grid.threadsPerBlock+tid.val)/grid.threadsPerBlock = b.val := by
      simp [Nat.add_comm, Nat.add_mul_div_right, Nat.div_eq_of_lt tid.isLt, limits.1.2]
    have mod : (b.val*grid.threadsPerBlock+tid.val)%grid.threadsPerBlock = tid.val := by simp [Nat.add_mod, Nat.mod_eq_of_lt tid.isLt]
    simpa only [writer, target, item, div, mod] using h
  · intro b tid s _ itemEq i _
    have index : (AExpr.div (v "item") (lit hiddenSize)).eval s (some ⟨grid, ⟨b, tid⟩⟩) =
        some (.u64 (BitVec.ofNat 64 (item ⟨b.val, tid.val⟩/hiddenSize))) := by
      simp [v, lit, AExpr.eval, itemEq, hiddenSize, Value.localValue, Value.arithmetic, ArithmeticOp.evalUInt,
        BitVec.udiv_def, Nat.mod_eq_of_lt (itemBound b tid), item]
    simpa only [tensor, lit, token, Nat.zero_add] using address_eval (tensor "tokens") _ i rfl index tokenBinding
  · intro b tid s keep itemEq tokenEq i _
    have rem : (AExpr.mod (v "item") (lit hiddenSize)).eval s (some ⟨grid, ⟨b, tid⟩⟩) =
        some (.u64 (BitVec.ofNat 64 (item ⟨b.val, tid.val⟩%hiddenSize))) := by
      simp [v, lit, AExpr.eval, itemEq, hiddenSize, Value.localValue, Value.arithmetic, ArithmeticOp.evalUInt,
        BitVec.umod_def, Nat.mod_eq_of_lt (itemBound b tid), item]
    have index : (matrixIndex (v "token") hiddenSize (.mod (v "item") (lit hiddenSize))).eval s (some ⟨grid, ⟨b, tid⟩⟩) =
        some (.u64 (BitVec.ofNat 64 ((wordValue (bytes ⟨b.val, tid.val⟩) 4).toNat*hiddenSize+item ⟨b.val, tid.val⟩%hiddenSize))) := by
      unfold matrixIndex
      rw [AExpr.eval, rem]
      simp [v, lit, AExpr.eval, tokenEq, Value.localValue, Value.arithmetic, ArithmeticOp.evalUInt, BitVec.ofNat_add, BitVec.ofNat_mul]
    constructor
    · simpa only [source, Nat.zero_add] using address_eval (tensor "weights") _ i rfl index weightBinding
    · exact address_eval (scratch l.hidden) (v "item") i
        ((baseUniform s _).trans ((keep.eval baseInputs).trans baseEval))
        (by simp [v, AExpr.eval, itemEq, Value.localValue, item]) targetBinding

def hostLocals : List Var := "g" :: threadLocals

/-- Complete host embedding command from the validated token bytes. -/
theorem host
    (positive : 0 < rows*hiddenSize) (bounded : rows*hiddenSize+127 < 2^64)
    (countEval : (AExpr.mul n (lit hiddenSize)).eval caller none = some (.u64 (BitVec.ofNat 64 (rows*hiddenSize))))
    (countUniform : ∀ s ctx, (AExpr.mul n (lit hiddenSize)).eval s ctx = (AExpr.mul n (lit hiddenSize)).eval s none)
    (countInputs : ∀ x, x ∈ n.reads → x ∉ hostLocals)
    (baseEval : l.hidden.eval caller none = some (.u64 (BitVec.ofNat 64 base)))
    (baseUniform : ∀ s ctx, l.hidden.eval s ctx = l.hidden.eval s none)
    (baseInputs : ∀ x, x ∈ l.hidden.reads → x ∉ hostLocals)
    (tokenBinding : env "tokens" = some (.global, tokens))
    (weightBinding : env "weights" = some (.global, weights))
    (targetBinding : env "workspace" = some (.global, workspace))
    (tokenSeparate : tokens ≠ workspace) (weightSeparate : weights ≠ workspace)
    (regionBound : (base+rows*hiddenSize)*4 < 2^64)
    (owned : Resource) (valid : owned.Valid Stdlib.TiledMatmul.scale) (free : owned.TokenFree)
    (full : ∀ a, OwnedCell.amount (owned.memory a) = 0 ∨ OwnedCell.amount (owned.memory a) = Stdlib.TiledMatmul.scale.denominator)
    (contents : Nat → Nat → BitVec 8) (validated : TokensValid contents rows)
    (tokenCells : ∀ row, row < rows → ∀ i, i < 4 →
      ∃ share, owned.memory ⟨.global, tokens, BitVec.ofNat 64 (row*4+i), 0⟩ = some ⟨contents row i, share⟩)
    (weightPresent : ∀ word, word < embeddingWords → ∀ i, i < 4 →
      OwnedCell.amount (owned.memory ⟨.global, weights, BitVec.ofNat 64 (word*4+i), 0⟩) ≠ 0)
    (targetPresent : ∀ item, item < rows*hiddenSize → ∀ i, i < 4 →
      OwnedCell.amount (owned.memory ⟨.global, workspace, BitVec.ofNat 64 ((base+item)*4+i), 0⟩) ≠ 0) :
    CommandDerives Stdlib.TiledMatmul.scale Stdlib.functions env none (fun s r => s = caller ∧ r = owned)
      (embedding n l)
      (fun s r => s = caller.update "g" (.grid (Elementwise.grid (rows*hiddenSize))) ∧ r.Valid Stdlib.TiledMatmul.scale ∧ r.TokenFree ∧
        OwnedMemory.HasShares (fun a => OwnedCell.amount (owned.memory a)) r.memory ∧ owned.credits ≤ r.credits) R := by
  rw [program_body]
  apply Elementwise.host valid free positive bounded countEval
  let launched := caller.update "g" (.grid (Elementwise.grid (rows*hiddenSize)))
  have keep : Unchanged ["g"] caller launched := Unchanged.update Unchanged.refl (by simp)
  have countInputs' : ∀ x, x ∈ n.reads → x ∉ threadLocals :=
    fun x hx h => countInputs x hx (List.mem_cons_of_mem _ h)
  have baseInputs' : ∀ x, x ∈ l.hidden.reads → x ∉ threadLocals :=
    fun x hx h => baseInputs x hx (List.mem_cons_of_mem _ h)
  have countEval' := (keep.eval (expression := .mul n (lit hiddenSize)) (fun x hx h => by
    simp only [lit, AExpr.reads, List.mem_append, List.not_mem_nil, or_false] at hx
    apply countInputs x hx
    simp only [List.mem_cons, List.not_mem_nil, or_false] at h
    subst x; simp [hostLocals])).trans countEval
  have baseEval' := (keep.eval (expression := l.hidden) (fun x hx h => baseInputs x hx (by
    simp only [List.mem_cons, List.not_mem_nil, or_false] at h; subst x; simp [hostLocals]))).trans baseEval
  exact region_certificate (Elementwise.grid_bounded positive bounded)
    (by change rows*hiddenSize ≤ (rows*hiddenSize+127)/128*128; omega) (by omega)
    countEval' countUniform countInputs' baseEval' baseUniform baseInputs'
    tokenBinding weightBinding targetBinding tokenSeparate weightSeparate regionBound
    owned.memory valid.memory full contents validated tokenCells weightPresent targetPresent

end Embedding
end CatenaLean.Models.Qwen3.Proofs
