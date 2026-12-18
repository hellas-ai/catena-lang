import CatenaLean.Stdlib.TiledMatmul.Proofs.Resources

namespace CatenaLean.Stdlib.TiledMatmul

/-- Both shared tiles belong to the block, with one cell per writer in each half. -/
def InShared (scratch : MemRef) (width : Nat) (key : ThreadKey) (a : Address) : Prop :=
  a.space = .shared ∧ a.memory = scratch ∧ a.blockId = key.block ∧ a.index.toNat < 2 * width
instance : Decidable (InShared scratch width key a) :=
  inferInstanceAs (Decidable (_ ∧ _ ∧ _ ∧ _))

def writerShares (scratch : MemRef) (width : Nat) (key : ThreadKey) (a : Address) : Nat :=
  if InShared scratch width key a ∧ a.index.toNat % width = key.thread then scale.denominator else 0

/-- All block threads can read both tiles. Thread zero retains the excess fraction. -/
def readerShares (scratch : MemRef) (width : Nat) (key : ThreadKey) (a : Address) : Nat :=
  if InShared scratch width key a then
    (if key.thread = 0 then scale.denominator - width else 0) + 1
  else 0

def barrierShares (scratch : MemRef) (width label : Nat) : ThreadKey → Address → Nat :=
  if label = 0 then writerShares scratch width else readerShares scratch width

def nextPhase (label : Nat) : Nat := if label = 0 then 1 else 0

def barrierTable (scratch : MemRef) (width : Nat) : BarrierTable :=
  BarrierTable.byShares (barrierShares scratch width) nextPhase

theorem sum_marked [DecidableEq α] (keys : List α) (distinct : keys.Nodup)
    (key : α) (amount : Nat) :
    (keys.map (fun t => if t = key then amount else 0)).sum =
      if key ∈ keys then amount else 0 := by
  induction keys with
  | nil => simp
  | cons first rest ih =>
    have unique := List.nodup_cons.mp distinct
    by_cases same : first = key
    · subst first
      simp [ih unique.2, unique.1]
    · simp [same, Ne.symm same, ih unique.2]

theorem sum_add (keys : List α) (f g : α → Nat) :
    (keys.map (fun t => f t + g t)).sum = (keys.map f).sum + (keys.map g).sum := by
  induction keys with
  | nil => rfl
  | cons first rest ih => simp [ih]; omega

theorem sum_ones (keys : List α) : (keys.map (fun _ => 1)).sum = keys.length := by
  induction keys with
  | nil => rfl
  | cons _ _ ih => simp [ih]; omega

theorem sum_zeros (keys : List α) : (keys.map (fun _ => 0)).sum = 0 := by
  induction keys with
  | nil => rfl
  | cons _ _ ih => simp [ih]

theorem writers_total (positive : 0 < width) :
    ((List.finRange width).map (fun t => writerShares scratch width ⟨block, t.val⟩ a)).sum =
      if InShared scratch width ⟨block, 0⟩ a then scale.denominator else 0 := by
  by_cases inside : InShared scratch width ⟨block, 0⟩ a
  · let owner : Fin width := ⟨a.index.toNat % width, Nat.mod_lt _ positive⟩
    have same : (fun t : Fin width => writerShares scratch width ⟨block, t.val⟩ a) =
        (fun t => if t = owner then scale.denominator else 0) := by
      funext t
      have shape : InShared scratch width ⟨block, t.val⟩ a := inside
      simp only [writerShares, shape, true_and]
      have equal : a.index.toNat % width = t.val ↔ t = owner := by
        constructor
        · intro h; apply Fin.ext; exact h.symm
        · intro h; subst t; rfl
      simp only [equal]
    rw [same, sum_marked _ (List.finRange_nodup _)]
    simp [inside, List.finRange]
  · have none : (fun t : Fin width => writerShares scratch width ⟨block, t.val⟩ a) =
        (fun _ => 0) := by
      funext t
      have shape : ¬ InShared scratch width ⟨block, t.val⟩ a := inside
      simp [writerShares, shape]
    rw [none]
    simp [inside, sum_zeros]

private theorem readers_total (positive : 0 < width) (bounded : width ≤ scale.denominator) :
    ((List.finRange width).map (fun t => readerShares scratch width ⟨block, t.val⟩ a)).sum =
      if InShared scratch width ⟨block, 0⟩ a then scale.denominator else 0 := by
  by_cases inside : InShared scratch width ⟨block, 0⟩ a
  · let first : Fin width := ⟨0, positive⟩
    have same : (fun t : Fin width => readerShares scratch width ⟨block, t.val⟩ a) =
        (fun t => (if t = first then scale.denominator - width else 0) + 1) := by
      funext t
      have shape : InShared scratch width ⟨block, t.val⟩ a := inside
      simp only [readerShares, shape, ↓reduceIte]
      have equal : t.val = 0 ↔ t = first := by
        constructor
        · intro h; apply Fin.ext; exact h
        · intro h; subst t; rfl
      simp only [equal]
    rw [same, sum_add, sum_marked _ (List.finRange_nodup _), sum_ones]
    simp only [List.length_finRange]
    have member : first ∈ List.finRange width := by simp [List.finRange]
    simp only [member, inside, ↓reduceIte]
    omega
  · have none : (fun t : Fin width => readerShares scratch width ⟨block, t.val⟩ a) =
        (fun _ => 0) := by
      funext t
      have shape : ¬ InShared scratch width ⟨block, t.val⟩ a := inside
      simp [readerShares, shape]
    rw [none]
    simp [inside, sum_zeros]

/-- Both barriers conserve ownership for every block and every retained memory frame. -/
theorem barrierTable_valid (positive : 0 < grid.threadsPerBlock)
    (bounded : grid.threadsPerBlock ≤ scale.denominator) :
    (barrierTable scratch grid.threadsPerBlock).Valid scale grid := by
  apply BarrierTable.byShares_valid
  intro block label address
  by_cases zero : label = 0
  · subst label
    simp only [barrierShares, nextPhase, ↓reduceIte, Nat.one_ne_zero]
    rw [writers_total positive, readers_total positive bounded]
  · simp only [barrierShares, nextPhase, zero, ↓reduceIte]
    rw [readers_total positive bounded, writers_total positive]

def barrierRow (scratch : MemRef) (width : Nat) (thread : ThreadKey) (label : Nat) : BarrierRow :=
  ⟨label, nextPhase label, thread,
    OwnedMemory.HasShares (barrierShares scratch width label thread),
    OwnedMemory.HasShares (barrierShares scratch width (nextPhase label) thread)⟩

/-- The kernel's two barrier instructions use the ordinary document rule. -/
theorem barrier_derivation (free : TokenFree F) :
    Derives scale (barrierTable scratch width) thread fs env ctx
      (and (BarrierAssertion scale thread
        (barrierRow scratch width thread label).input label (label :: rest) F) (pure B))
      (.barrier label)
      (and (BarrierAssertion scale thread
        (barrierRow scratch width thread label).output (nextPhase label) rest F) (pure B)) R :=
  .barrier (row := barrierRow scratch width thread label) ⟨rfl, rfl, rfl⟩ rfl free

theorem shared_readable (inside : InShared scratch width thread address) :
    0 < readerShares scratch width thread address := by
  simp only [readerShares, inside, ↓reduceIte]
  split <;> omega

theorem shared_writable (inside : InShared scratch width thread address)
    (owner : address.index.toNat % width = thread.thread) :
    writerShares scratch width thread address = scale.denominator := by
  simp [writerShares, inside, owner]

/-- Matrices and loop credits stay outside the shared-memory barrier transfer. -/
def Retained (matrices : OwnedMemory) (credits : Nat) : Assertion :=
  fun _ r => r = ⟨matrices, credits, TokenMap.empty, TokenMap.empty⟩

def ThreadOwn (scratch : MemRef) (width : Nat) (key : ThreadKey)
    (label : Nat) (protocol : Protocol) (matrices : OwnedMemory) (credits : Nat) : Assertion :=
  BarrierAssertion scale key
    (OwnedMemory.HasShares (barrierShares scratch width label key)) label protocol
    (Retained matrices credits)

/-- Exclusive shared-cell writers, with the remaining barrier protocol and loop credits. -/
abbrev WriterPhase (scratch : MemRef) (width : Nat) (key : ThreadKey)
    (protocol : Protocol) (matrices : OwnedMemory) (credits : Nat) : Assertion :=
  ThreadOwn scratch width key 0 protocol matrices credits

/-- Shared-cell readers after the first barrier; matrix ownership stays in the frame. -/
abbrev ReaderPhase (scratch : MemRef) (width : Nat) (key : ThreadKey)
    (protocol : Protocol) (matrices : OwnedMemory) (credits : Nat) : Assertion :=
  ThreadOwn scratch width key 1 protocol matrices credits

theorem retained_free : TokenFree (Retained matrices credits) := by
  rintro _ _ rfl
  exact ⟨rfl, rfl⟩

variable {credits : Nat}

theorem ThreadOwn.valid (held : ThreadOwn scratch width key label protocol matrices credits s r) :
    r.Valid scale := by
  obtain ⟨_, _, joined, _, _⟩ := held
  exact joined.combinedValid

theorem ThreadOwn.credit_count (held : ThreadOwn scratch width key label protocol matrices credits s r) :
    r.credits = credits := by
  obtain ⟨shared, tail, joined, ⟨only, _⟩, ph, rest, phases, rfl,
    sy, retained, syncs, rfl, rfl⟩ := held
  have h1 := joined.credits
  have h2 := phases.credits
  have h3 := syncs.credits
  dsimp at h2 h3
  rw [only.2] at h1
  omega

private theorem join_credits_right (joined : Resource.Join scale left right total)
    (zero : left.credits = 0) (credits : Nat) :
    Resource.Join scale left {right with credits := credits} {total with credits := credits} :=
  { joined with rightValid := Resource.valid_credits joined.rightValid credits
                combinedValid := Resource.valid_credits joined.combinedValid credits
                credits := by simp [zero] }

theorem ThreadOwn.withCredits
    (held : ThreadOwn scratch width key label protocol matrices credits s r) (next : Nat) :
    ThreadOwn scratch width key label protocol matrices next s {r with credits := next} := by
  obtain ⟨shared, tail, joined, ⟨only, shape⟩, ph, rest, phases, rfl,
    sy, retained, syncs, rfl, rfl⟩ := held
  exact ⟨shared, {tail with credits := next}, join_credits_right joined only.2 next,
    ⟨only, shape⟩, _, {rest with credits := next}, join_credits_right phases rfl next,
    rfl, _, _, join_credits_right syncs rfl next, rfl, rfl⟩

theorem ThreadOwn.shared_write
    (held : ThreadOwn scratch width key label protocol matrices credits s r)
    (full : barrierShares scratch width label key address = scale.denominator) :
    ThreadOwn scratch width key label protocol matrices credits s (r.write address byte scale) := by
  obtain ⟨shared, tail, joined, ⟨only, shape⟩, rest⟩ := held
  obtain ⟨old, found⟩ := shape.writable full
  exact ⟨shared.write address byte scale, tail, Resource.framed_write joined found,
    ⟨only, shape.write full⟩, rest⟩

theorem ThreadOwn.shared_readable
    (held : ThreadOwn scratch width key label protocol matrices credits s r)
    (positive : 0 < barrierShares scratch width label key address) :
    ∃ cell, r.memory address = some cell := by
  obtain ⟨shared, tail, joined, ⟨_, shape⟩, _⟩ := held
  obtain ⟨cell, found⟩ := shape.readable positive
  have pair := joined.memory address
  rw [found] at pair
  obtain ⟨cell', found', _⟩ := CellJoin.left_value pair
  exact ⟨cell', found'⟩

theorem ThreadOwn.shared_writable
    (held : ThreadOwn scratch width key label protocol matrices credits s r)
    (full : barrierShares scratch width label key address = scale.denominator) :
    ∃ byte, r.memory address = some ⟨byte, scale.denominator⟩ := by
  obtain ⟨shared, tail, joined, ⟨_, shape⟩, _⟩ := held
  obtain ⟨old, found⟩ := shape.writable full
  have pair := joined.memory address
  rw [found] at pair
  have absent := CellJoin.full_left pair
  exact ⟨old, absent.2⟩

theorem ThreadOwn.state (held : ThreadOwn scratch width key label protocol matrices credits s r) :
    ThreadOwn scratch width key label protocol matrices credits s' r := held

theorem ThreadOwn.memory_parts
    (held : ThreadOwn scratch width key label protocol matrices credits s r) :
    ∃ shared, OwnedMemory.HasShares (barrierShares scratch width label key) shared ∧
      OwnedMemory.Join scale shared matrices r.memory := by
  obtain ⟨shared, tail, joined, ⟨_, shape⟩, ph, rest, phases, rfl,
    sy, retained, syncs, rfl, rfl⟩ := held
  have tailEq := OwnedMemory.join_unique phases.memory
    (OwnedMemory.join_comm (OwnedMemory.join_empty phases.rightValid.memory))
  have restEq := OwnedMemory.join_unique syncs.memory
    (OwnedMemory.join_comm (OwnedMemory.join_empty syncs.rightValid.memory))
  exact ⟨shared.memory, shape, by simpa only [tailEq, restEq] using joined.memory⟩

theorem ThreadOwn.matrix_readable
    (held : ThreadOwn scratch width key label protocol matrices credits s r)
    (found : matrices address = some cell) : ∃ cell', r.memory address = some cell' := by
  obtain ⟨shared, _, joined⟩ := held.memory_parts
  have pair := (joined address).comm
  rw [found] at pair
  obtain ⟨cell', found', _⟩ := pair.left_value
  exact ⟨cell', found'⟩

theorem ThreadOwn.finished_protocol
    (held : ThreadOwn scratch width key label protocol matrices credits s r) :
    r.sync key = some protocol := by
  obtain ⟨shared, tail, joined, _, ph, rest, phases, _,
    sy, retained, syncs, rfl, _⟩ := held
  apply joined.sync.right_lookup
  apply phases.sync.right_lookup
  apply syncs.sync.left_lookup
  simp [TokenMap.singleton]

theorem ThreadOwn.matrix_writable
    (held : ThreadOwn scratch width key label protocol matrices credits s r)
    (found : matrices address = some ⟨old, scale.denominator⟩) :
    r.memory address = some ⟨old, scale.denominator⟩ := by
  obtain ⟨_, _, joined⟩ := held.memory_parts
  have pair := (joined address).comm
  rw [found] at pair
  exact pair.full_left.2

theorem ThreadOwn.matrix_write
    (held : ThreadOwn scratch width key label protocol matrices credits s r)
    (found : matrices address = some ⟨old, scale.denominator⟩) :
    ThreadOwn scratch width key label protocol
      (matrices.update address ⟨byte, scale.denominator⟩) credits s (r.write address byte scale) := by
  obtain ⟨shared, tail, joined, memory, ph, rest, phases, rfl,
    sy, retained, syncs, rfl, rfl⟩ := held
  have fullRest : rest.memory address = some ⟨old, scale.denominator⟩ := by
    have pair := (syncs.memory address).comm
    change CellJoin scale (matrices address) _ _ at pair
    rw [found] at pair
    exact pair.full_left.2
  have fullTail : tail.memory address = some ⟨old, scale.denominator⟩ := by
    have pair := (phases.memory address).comm
    rw [fullRest] at pair
    exact pair.full_left.2
  exact ⟨shared, tail.write address byte scale,
    Resource.join_comm (Resource.framed_write (Resource.join_comm joined) fullTail), memory,
    _, rest.write address byte scale,
    Resource.join_comm (Resource.framed_write (Resource.join_comm phases) fullRest), rfl,
    _, _, Resource.join_comm (Resource.framed_write (Resource.join_comm syncs) found), rfl, rfl⟩

theorem thread_barrier :
    Derives scale (barrierTable scratch width) key fs env ctx
      (and (ThreadOwn scratch width key label (label :: rest) matrices credits) (pure B))
      (.barrier label)
      (and (ThreadOwn scratch width key (nextPhase label) rest matrices credits) (pure B)) R :=
  barrier_derivation retained_free

/-- Construct the thread's assertion from a concrete permission split. -/
theorem ThreadOwn.of_memory
    (valid : total.Valid scale) (joined : OwnedMemory.Join scale shared matrices total)
    (shape : OwnedMemory.HasShares (barrierShares scratch width label key) shared) :
    ThreadOwn scratch width key label protocol matrices credits s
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

end CatenaLean.Stdlib.TiledMatmul
