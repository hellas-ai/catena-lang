import Qwen3.Proofs.Kernel
import CatenaLean.Logic.Access

namespace CatenaLean.Models.Qwen3.Proofs
namespace TileMemory

set_option maxRecDepth 4096
variable {scratch : MemRef}

/-- Two 16×16 F32 tiles alternate between per-lane writers and all-lane readers. -/
def next (label : Nat) : Nat := if label = 0 then 1 else 0

def InShared (scratch : MemRef) (block : Nat) (a : Address) : Prop :=
  a.space = .shared ∧ a.memory = scratch ∧ a.blockId = block ∧ a.index.toNat < 2048

instance : Decidable (InShared scratch block a) :=
  inferInstanceAs (Decidable (_ ∧ _ ∧ _ ∧ _))

def shares (scale : PermissionScale) (scratch : MemRef) (label : Nat)
    (key : ThreadKey) (a : Address) : Nat :=
  if InShared scratch key.block a then
    if label = 1 then (if key.thread = 0 then scale.denominator - 256 else 0) + 1
    else if key.thread = a.index.toNat / 4 % 256 then scale.denominator else 0
  else 0

def table (scale : PermissionScale) (scratch : MemRef) : BarrierTable :=
  BarrierTable.byShares (shares scale scratch) next

private theorem sum_marked [DecidableEq α] (keys : List α) (distinct : keys.Nodup)
    (key : α) (amount : Nat) :
    (keys.map (fun t => if t = key then amount else 0)).sum =
      if key ∈ keys then amount else 0 := by
  induction keys with
  | nil => simp
  | cons first rest ih =>
    have unique := List.nodup_cons.mp distinct
    by_cases same : first = key
    · subst first; simp [ih unique.2, unique.1]
    · simp [same, Ne.symm same, ih unique.2]

private theorem sum_add (keys : List α) (f g : α → Nat) :
    (keys.map (fun t => f t + g t)).sum = (keys.map f).sum + (keys.map g).sum := by
  induction keys with
  | nil => simp
  | cons first rest ih => simp [ih]; omega

private theorem sum_constant (keys : List α) (amount : Nat) :
    (keys.map (fun _ => amount)).sum = keys.length * amount := by
  induction keys with
  | nil => simp
  | cons first rest ih => simp [ih, Nat.add_mul, Nat.add_comm]

/-- Every phase distributes exactly one full share per byte, including dormant
words and inactive lanes. This also proves conservation for any retained frame. -/
theorem shares_total (enough : 256 ≤ scale.denominator) (label block : Nat) (a : Address) :
    ((List.finRange 256).map (fun t => shares scale scratch label ⟨block, t.val⟩ a)).sum =
      if InShared scratch block a then scale.denominator else 0 := by
  by_cases inside : InShared scratch block a
  · by_cases reading : label = 1
    · have eq : (fun t : Fin 256 => shares scale scratch label ⟨block, t.val⟩ a) =
          (fun t => (if t = (⟨0, by decide⟩ : Fin 256) then scale.denominator - 256 else 0) + 1) := by
        funext t
        have equal : t.val = 0 ↔ t = (⟨0, by decide⟩ : Fin 256) :=
          ⟨fun h => Fin.ext h, fun h => congrArg Fin.val h⟩
        simp only [shares, inside, reading, ↓reduceIte, equal]
      rw [eq, sum_add, sum_marked _ (List.finRange_nodup _), sum_constant]
      simp only [List.mem_finRange, ↓reduceIte, List.length_finRange, Nat.mul_one, inside]
      omega
    · let owner : Fin 256 := ⟨a.index.toNat / 4 % 256,
        Nat.mod_lt _ (by decide)⟩
      have eq : (fun t : Fin 256 => shares scale scratch label ⟨block, t.val⟩ a) =
          (fun t => if t = owner then scale.denominator else 0) := by
        funext t
        simp [shares, inside, reading, Fin.ext_iff, owner]
      rw [eq, sum_marked _ (List.finRange_nodup _)]
      simp only [List.mem_finRange, inside, ↓reduceIte]
  · have eq : (fun t : Fin 256 => shares scale scratch label ⟨block, t.val⟩ a) =
        (fun _ => 0) := by
      funext t; simp [shares, inside]
    rw [eq, sum_constant]
    simp [inside]

theorem table_valid (lanes : grid.threadsPerBlock = 256) (enough : 256 ≤ scale.denominator) :
    (table scale scratch).Valid scale grid := by
  cases grid with
  | mk blocks threads =>
    dsimp at lanes
    subst threads
    apply BarrierTable.byShares_valid
    intro block label a
    exact (shares_total enough label block.val a).trans (shares_total enough (next label) block.val a).symm

def row (scale : PermissionScale) (scratch : MemRef) (key : ThreadKey) (label : Nat) : BarrierRow :=
  ⟨label, next label, key, OwnedMemory.HasShares (shares scale scratch label key),
    OwnedMemory.HasShares (shares scale scratch (next label) key)⟩

/-- Each reduction barrier is justified by Catena's ordinary barrier rule. -/
theorem barrier_derivation (free : TokenFree F) :
    Derives scale (table scale scratch) key fs env ctx
      (and (BarrierAssertion scale key (row scale scratch key label).input label (label :: rest) F) (pure B))
      (.barrier label)
      (and (BarrierAssertion scale key (row scale scratch key label).output (next label) rest F) (pure B)) R :=
  .barrier (row := row scale scratch key label) ⟨rfl, rfl, rfl⟩ rfl free


/-- Global memory and loop credits stay outside reduction barrier transfers. -/
def Retained (matrices : OwnedMemory) (credits : Nat) : Assertion :=
  fun _ r => r = ⟨matrices, credits, TokenMap.empty, TokenMap.empty⟩

def Own (scale : PermissionScale) (scratch : MemRef) (key : ThreadKey)
    (label : Nat) (protocol : Protocol) (matrices : OwnedMemory) (credits : Nat) : Assertion :=
  BarrierAssertion scale key (OwnedMemory.HasShares (shares scale scratch label key)) label protocol
    (Retained matrices credits)

theorem Own.valid (held : Own scale scratch key label protocol matrices credits s r) : r.Valid scale := by
  obtain ⟨_, _, joined, _, _⟩ := held
  exact joined.combinedValid

theorem Own.state (held : Own scale scratch key label protocol matrices credits s r) :
    Own scale scratch key label protocol matrices credits s' r := held

theorem Own.shared_readable (held : Own scale scratch key label protocol matrices credits s r)
    (positive : 0 < shares scale scratch label key a) :
    0 < OwnedCell.amount (r.memory a) := by
  obtain ⟨shared, rest, joined, ⟨_, shape⟩, _⟩ := held
  have amount := (joined.memory a).amount
  rw [shape a] at amount
  omega

theorem Own.credits_eq (held : Own scale scratch key label protocol matrices credits s r) :
    r.credits = credits := by
  obtain ⟨sh, tail, j, ⟨only, _⟩, ph, tail', j', hp, sy, frame, j'', hs, hf⟩ := held
  change ph = _ at hp
  change sy = _ at hs
  change frame = _ at hf
  subst ph; subst sy; subst frame
  have h := j.credits
  have h' := j'.credits
  have h'' := j''.credits
  have zero := only.2
  dsimp only at h' h''
  omega

private theorem spend_right (joined : Resource.Join scale left right total) (zero : left.credits = 0) :
    Resource.Join scale left {right with credits := right.credits - 1} {total with credits := total.credits - 1} := by
  exact ⟨joined.leftValid, Resource.valid_credits joined.rightValid _,
    Resource.valid_credits joined.combinedValid _, joined.memory,
    by simpa [zero] using congrArg (fun n => n-1) joined.credits, joined.phases, joined.sync⟩

theorem Own.spend (held : Own scale scratch key label protocol matrices credits s r) :
    Own scale scratch key label protocol matrices (credits-1) s {r with credits := r.credits-1} := by
  obtain ⟨sh, tail, j, shape, ph, tail', j', hp, sy, frame, j'', hs, hf⟩ := held
  change ph = _ at hp
  change sy = _ at hs
  change frame = _ at hf
  subst ph; subst sy; subst frame
  exact ⟨sh, _, spend_right j shape.1.2, shape,
    _, _, spend_right j' rfl, rfl, _, _, spend_right j'' rfl, rfl, rfl⟩

theorem Own.global_readable (held : Own scale scratch key label protocol matrices credits s r)
    (positive : 0 < OwnedCell.amount (matrices a)) :
    0 < OwnedCell.amount (r.memory a) := by
  obtain ⟨sh, tail, j, _, ph, tail', j', hp, sy, frame, j'', hs, hf⟩ := held
  change ph = _ at hp
  change sy = _ at hs
  change frame = _ at hf
  subst ph; subst sy; subst frame
  have h := (j.memory a).amount
  have h' := (j'.memory a).amount
  have h'' := (j''.memory a).amount
  dsimp only at h' h''
  change 0 < (Option.map OwnedCell.share (matrices a)).getD 0 at positive
  simp only [OwnedMemory.empty, OwnedCell.amount, Option.map_none, Option.getD_none, Nat.zero_add] at h' h''
  simp only [OwnedCell.amount] at h ⊢
  omega

theorem Own.global_write (held : Own scale scratch key label protocol matrices credits s r)
    (cell : matrices a = some ⟨old, scale.denominator⟩) :
    Own scale scratch key label protocol (matrices.update a ⟨byte, scale.denominator⟩) credits s
      (r.write a byte scale) := by
  obtain ⟨sh, tail, j, shape, ph, tail', j', hp, sy, frame, j'', hs, hf⟩ := held
  change ph = _ at hp
  change sy = _ at hs
  change frame = _ at hf
  subst ph; subst sy; subst frame
  have found' : tail'.memory a = some ⟨old, scale.denominator⟩ := by
    have pair := (j''.memory a).comm
    dsimp only at pair
    rw [cell] at pair
    exact pair.full_left.2
  have found : tail.memory a = some ⟨old, scale.denominator⟩ := by
    have pair := (j'.memory a).comm
    rw [found'] at pair
    exact pair.full_left.2
  exact ⟨sh, _, Resource.join_comm (Resource.framed_write (Resource.join_comm j) found), shape,
    _, _, Resource.join_comm (Resource.framed_write (Resource.join_comm j') found'), rfl,
    _, _, Resource.join_comm (Resource.framed_write (Resource.join_comm j'') cell), rfl, rfl⟩

theorem Own.shared_writable (held : Own scale scratch key label protocol matrices credits s r)
    (full : shares scale scratch label key a = scale.denominator) :
    ∃ byte, r.memory a = some ⟨byte, scale.denominator⟩ := by
  obtain ⟨shared, rest, joined, ⟨_, shape⟩, _⟩ := held
  obtain ⟨old, found⟩ := shape.writable full
  have pair := joined.memory a
  rw [found] at pair
  exact ⟨old, pair.full_left.2⟩

theorem Own.shared_write (held : Own scale scratch key label protocol matrices credits s r)
    (full : shares scale scratch label key a = scale.denominator) :
    Own scale scratch key label protocol matrices credits s (r.write a byte scale) := by
  obtain ⟨shared, rest, joined, ⟨only, shape⟩, frame⟩ := held
  obtain ⟨old, found⟩ := shape.writable full
  exact ⟨shared.write a byte scale, rest, Resource.framed_write joined found,
    ⟨only, shape.write full⟩, frame⟩

theorem Own.store (held : Own scale scratch key label protocol matrices credits s r)
    (full : ∀ i, i < k → shares scale scratch label key (addresses i) = scale.denominator) :
    Own scale scratch key label protocol matrices credits s
      (storeResource scale r addresses value k) := by
  induction k with
  | zero => exact held
  | succ k ih => exact (ih (fun i h => full i (by omega))).shared_write (full k (by omega))

theorem thread_barrier :
    Derives scale (table scale scratch) key Stdlib.functions env ctx
      (and (Own scale scratch key label (label :: rest) matrices credits) (pure B)) (.barrier label)
      (and (Own scale scratch key (next label) rest matrices credits) (pure B)) R :=
  barrier_derivation (by rintro _ _ rfl; exact ⟨rfl, rfl⟩)

/-- Fractional shared-word reads retain the barrier resources and global frame. -/
theorem read_shared_fractional {addresses : Nat → Address}
    (positive : ∀ i, i < 4 → 0 < shares scale scratch label key (addresses i))
    (locations : ∀ s, Unchanged ["bits", "byte", "temp"] entry s →
      ∀ i, i < 4 → (address t index i).eval env s ctx = some (addresses i)) :
    Derives scale (table scale scratch) key Stdlib.functions env ctx
      (fun s r => s = entry ∧ Own scale scratch key label protocol matrices credits s r)
      (read out t index)
      (fun s r => (∃ value, s out = .f32 value) ∧
        Unchanged [out, "bits", "byte", "temp"] entry s ∧
        Own scale scratch key label protocol matrices credits s r) R := by
  apply Derives.pointwise
  rintro s r ⟨rfl, held⟩
  have shape : OwnedMemory.HasShares (fun a => OwnedCell.amount (r.memory a)) r.memory := fun _ => rfl
  have readable (i : Nat) (hi : i < 4) : 0 < OwnedCell.amount (r.memory (addresses i)) := by
    exact held.shared_readable (positive i hi)
  have load := read_footprint (table := table scale scratch) (thread := key) (out := out) (R := R)
    held.valid shape readable locations
  refine Derives.consequence (fun _ _ h => h) load ?_ (fun _ _ h => h)
  rintro s' r' ⟨typed, keep, rfl⟩
  exact ⟨typed, keep, held.state⟩

theorem read_shared {addresses : Nat → Address}
    (writable : ∀ i, i < 4 → shares scale scratch label key (addresses i) = scale.denominator)
    (locations : ∀ s, Unchanged ["bits", "byte", "temp"] entry s →
      ∀ i, i < 4 → (address t index i).eval env s ctx = some (addresses i)) :
    Derives scale (table scale scratch) key Stdlib.functions env ctx
      (fun s r => s = entry ∧ Own scale scratch key label protocol matrices credits s r)
      (read out t index)
      (fun s r => (∃ value, s out = .f32 value) ∧
        Unchanged [out, "bits", "byte", "temp"] entry s ∧
        Own scale scratch key label protocol matrices credits s r) R :=
  read_shared_fractional (fun i hi => by rw [writable i hi]; exact scale.positive) locations

theorem write_shared {addresses : Nat → Address}
    (evaluates : expression.eval entry ctx = some (.f32 value))
    (writable : ∀ i, i < 4 → shares scale scratch label key (addresses i) = scale.denominator)
    (locations : ∀ s, Unchanged ["bits", "byte"] entry s →
      ∀ i, i < 4 → (address t index i).eval env s ctx = some (addresses i)) :
    Derives scale (table scale scratch) key Stdlib.functions env ctx
      (fun s r => s = entry ∧ Own scale scratch key label protocol matrices credits s r)
      (write t index expression)
      (fun s r => Unchanged ["bits", "byte"] entry s ∧
        Own scale scratch key label protocol matrices credits s r) R := by
  apply Derives.pointwise
  rintro s r ⟨rfl, held⟩
  have store := write_float (table := table scale scratch) (thread := key) (R := R)
    held.valid evaluates (fun i hi => held.shared_writable (writable i hi))
    (fun s' keep => locations s' (by
      intro x outside
      simp only [List.mem_cons, List.not_mem_nil, or_false, not_or] at outside
      exact keep x outside.1 outside.2))
  refine Derives.consequence (fun _ _ h => h) store ?_ (fun _ _ h => h)
  rintro s' r' ⟨rfl, rfl⟩
  refine ⟨?_, (held.store writable).state⟩
  intro x outside
  simp only [List.mem_cons, List.not_mem_nil, or_false, not_or] at outside
  exact storePrefix_unchanged outside.1 outside.2

def addressAt (scratch : MemRef) (block word byte : Nat) : Address :=
  ⟨.shared, scratch, BitVec.ofNat 64 (word*4+byte), block⟩

theorem shared_address (binding : env "shared" = some (.shared, scratch))
    (indexEq : index.eval s (some ctx) = some (.u64 (BitVec.ofNat 64 word))) :
    (address (tensor "shared") index byte).eval env s (some ctx) =
      some (addressAt scratch ctx.2.blockId.val word byte) := by
  simp [address, tensor, lit, Location.eval, AExpr.eval, binding, indexEq,
    Value.arithmetic, ArithmeticOp.evalUInt, addressAt, BitVec.ofNat_mul, BitVec.ofNat_add]

theorem Own.memory_parts {protocol : Protocol}
    (held : Own scale scratch key label protocol matrices credits s r) :
    ∃ shared, OwnedMemory.HasShares (shares scale scratch label key) shared ∧
      OwnedMemory.Join scale shared matrices r.memory := by
  obtain ⟨shared, tail, joined, ⟨_, shape⟩, ph, rest, phases, rfl,
    sy, retained, syncs, rfl, rfl⟩ := held
  have tailEq := OwnedMemory.join_unique phases.memory
    (OwnedMemory.join_comm (OwnedMemory.join_empty phases.rightValid.memory))
  have restEq := OwnedMemory.join_unique syncs.memory
    (OwnedMemory.join_comm (OwnedMemory.join_empty syncs.rightValid.memory))
  exact ⟨shared.memory, shape, by simpa only [tailEq, restEq] using joined.memory⟩

theorem Own.of_memory {protocol : Protocol}
    (valid : total.Valid scale) (joined : OwnedMemory.Join scale shared matrices total)
    (shape : OwnedMemory.HasShares (shares scale scratch label key) shared) :
    Own scale scratch key label protocol matrices credits s
      ⟨total, credits, TokenMap.singleton key label, TokenMap.singleton key protocol⟩ := by
  have sharedValid := OwnedMemory.valid_left joined valid
  have matrixValid := OwnedMemory.valid_left (OwnedMemory.join_comm joined) valid
  have emptyValid := OwnedMemory.empty_valid scale
  have resourceValid (mem : OwnedMemory) (mv : mem.Valid scale) (n : Nat)
      (ph : TokenMap Nat) (sy : TokenMap Protocol)
      (pf : ph.Finite) (sf : sy.Finite) (pu : ph.Uniform) (su : sy.Uniform) :
      (Resource.mk mem n ph sy).Valid scale := ⟨mv, pf, sf, pu, su⟩
  let mp : Resource := ⟨shared, 0, TokenMap.empty, TokenMap.empty⟩
  let ph : Resource := ⟨OwnedMemory.empty, 0, TokenMap.singleton key label, TokenMap.empty⟩
  let sy : Resource := ⟨OwnedMemory.empty, 0, TokenMap.empty, TokenMap.singleton key protocol⟩
  let kept : Resource := ⟨matrices, credits, TokenMap.empty, TokenMap.empty⟩
  let rest : Resource := ⟨matrices, credits, TokenMap.empty, TokenMap.singleton key protocol⟩
  let tail : Resource := ⟨matrices, credits, TokenMap.singleton key label, TokenMap.singleton key protocol⟩
  have vm : mp.Valid scale := resourceValid _ sharedValid _ _ _
    TokenMap.empty_finite TokenMap.empty_finite TokenMap.empty_uniform TokenMap.empty_uniform
  have vp : ph.Valid scale := resourceValid _ emptyValid _ _ _
    (TokenMap.singleton_finite _ _) TokenMap.empty_finite (TokenMap.singleton_uniform _ _) TokenMap.empty_uniform
  have vs : sy.Valid scale := resourceValid _ emptyValid _ _ _
    TokenMap.empty_finite (TokenMap.singleton_finite _ _) TokenMap.empty_uniform (TokenMap.singleton_uniform _ _)
  have vk : kept.Valid scale := resourceValid _ matrixValid _ _ _
    TokenMap.empty_finite TokenMap.empty_finite TokenMap.empty_uniform TokenMap.empty_uniform
  have vr : rest.Valid scale := resourceValid _ matrixValid _ _ _
    TokenMap.empty_finite (TokenMap.singleton_finite _ _) TokenMap.empty_uniform (TokenMap.singleton_uniform _ _)
  have vt : tail.Valid scale := resourceValid _ matrixValid _ _ _
    (TokenMap.singleton_finite _ _) (TokenMap.singleton_finite _ _)
    (TokenMap.singleton_uniform _ _) (TokenMap.singleton_uniform _ _)
  have vw : (Resource.mk total credits (TokenMap.singleton key label)
      (TokenMap.singleton key protocol)).Valid scale := resourceValid _ valid _ _ _
    (TokenMap.singleton_finite _ _) (TokenMap.singleton_finite _ _)
    (TokenMap.singleton_uniform _ _) (TokenMap.singleton_uniform _ _)
  refine ⟨mp, tail, ⟨vm, vt, vw, joined, by simp [mp, tail],
    TokenMap.join_comm (TokenMap.join_empty _), TokenMap.join_comm (TokenMap.join_empty _)⟩,
    ⟨⟨⟨rfl, rfl⟩, rfl⟩, shape⟩, ph, rest, ?_, rfl, sy, kept, ?_, rfl, rfl⟩
  · exact ⟨vp, vr, vt, OwnedMemory.join_comm (OwnedMemory.join_empty matrixValid), by simp [ph, rest, tail],
      TokenMap.join_empty _, TokenMap.join_comm (TokenMap.join_empty _)⟩
  · exact ⟨vs, vk, vr, OwnedMemory.join_comm (OwnedMemory.join_empty matrixValid), by simp [sy, kept, rest],
      TokenMap.join_empty _, TokenMap.join_empty _⟩

/-- Each lane owns its word in both tiles during the loading phase. -/
theorem lane_writable (laneBound : lane < 256) (tileBound : tile < 2) (byteBound : byte < 4) :
    shares scale scratch 0 ⟨block, lane⟩ (addressAt scratch block (tile*256+lane) byte) = scale.denominator := by
  have small : (tile*256+lane)*4+byte < 2^64 := by omega
  have inside : InShared scratch block (addressAt scratch block (tile*256+lane) byte) := by
    simp [InShared, addressAt, Nat.mod_eq_of_lt small]; omega
  have owner : ((tile*256+lane)*4+byte)/4%256 = lane := by omega
  simp only [shares, inside, ↓reduceIte]
  simp [addressAt, Nat.mod_eq_of_lt small, owner]

/-- The loaded tiles are readable by every lane until the reuse barrier. -/
theorem tile_readable (wordBound : word < 512) (byteBound : byte < 4) :
    0 < shares scale scratch 1 ⟨block, lane⟩ (addressAt scratch block word byte) := by
  have small : word*4+byte < 2^64 := by omega
  have inside : InShared scratch block (addressAt scratch block word byte) := by
    simp [InShared, addressAt, Nat.mod_eq_of_lt small]; omega
  simp only [shares, inside, ↓reduceIte]
  split <;> omega

end TileMemory
end CatenaLean.Models.Qwen3.Proofs
