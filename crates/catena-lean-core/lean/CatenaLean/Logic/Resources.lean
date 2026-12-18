import CatenaLean.Language.Heap

namespace CatenaLean

/-- A proof chooses a common denominator. A share `n` denotes `n / denominator`.
This admits arbitrary rational shares with a common finite denominator. -/
structure PermissionScale where
  denominator : Nat
  positive : 0 < denominator

def PermissionScale.unit : PermissionScale := ⟨1, by decide⟩

/-- The byte value and permission share owned at one address. -/
structure OwnedCell where
  value : BitVec 8
  share : Nat
  deriving Repr, DecidableEq

/-- Logical ownership of memory cells, separate from the runtime heap. -/
abbrev OwnedMemory := Address → Option OwnedCell

def OwnedCell.Valid (scale : PermissionScale) (cell : OwnedCell) : Prop :=
  0 < cell.share ∧ cell.share ≤ scale.denominator

/-- Section C: overlapping cells agree on values and their shares add. -/
inductive CellJoin (scale : PermissionScale) :
    Option OwnedCell → Option OwnedCell → Option OwnedCell → Prop where
  | empty : CellJoin scale none none none
  | left : cell.Valid scale → CellJoin scale (some cell) none (some cell)
  | right : cell.Valid scale → CellJoin scale none (some cell) (some cell)
  | both : 0 < left → 0 < right → left + right ≤ scale.denominator →
      CellJoin scale (some ⟨value, left⟩) (some ⟨value, right⟩) (some ⟨value, left + right⟩)

theorem CellJoin.comm (h : CellJoin scale p q r) : CellJoin scale q p r := by
  cases h with
  | empty => exact .empty
  | left h => exact .right h
  | right h => exact .left h
  | both hp hq hsum => simpa [Nat.add_comm] using CellJoin.both hq hp (by (try dsimp only at *); omega)

theorem CellJoin.valid (h : CellJoin scale p q r) :
    ∀ cell, r = some cell → cell.Valid scale := by
  cases h <;> intro cell heq
  · cases heq
  · cases heq; assumption
  · cases heq; assumption
  · cases heq; change 0 < _ + _ ∧ _ + _ ≤ _; constructor <;> omega

theorem CellJoin.unique (h : CellJoin scale p q r) (h' : CellJoin scale p q r') : r = r' := by
  cases h <;> cases h' <;> rfl

theorem CellJoin.empty_result (h : CellJoin scale none none r) : r = none := by
  cases h
  rfl

theorem CellJoin.no_write_read
    (h : CellJoin scale (some ⟨v, scale.denominator⟩) (some ⟨w, share⟩) result) : False := by
  cases h with
  | both _ positive bound => omega

theorem CellJoin.full_left
    (h : CellJoin scale (some ⟨v, scale.denominator⟩) other combined) :
    other = none ∧ combined = some ⟨v, scale.denominator⟩ := by
  cases h with
  | left _ => exact ⟨rfl, rfl⟩
  | both _ positive bound => omega

theorem CellJoin.left_value (h : CellJoin scale (some cell) q r) :
    ∃ combined, r = some combined ∧ combined.value = cell.value ∧ cell.share ≤ combined.share := by
  cases h with
  | left _ => exact ⟨_, rfl, rfl, Nat.le_refl _⟩
  | both _ _ _ => exact ⟨_, rfl, rfl, Nat.le_add_right _ _⟩

theorem CellJoin.assoc (hab : CellJoin scale a b ab) (habc : CellJoin scale ab c abc) :
    ∃ bc, CellJoin scale b c bc ∧ CellJoin scale a bc abc := by
  cases hab with
  | empty => exact ⟨_, habc, by cases habc <;> first | exact .empty | exact .right (by assumption)⟩
  | left ha =>
    cases habc with
    | left _ => exact ⟨none, .empty, .left ha⟩
    | both h₁ h₂ hsum => exact ⟨_, .right ⟨h₂, by (try dsimp only at *); omega⟩, .both h₁ h₂ hsum⟩
  | right hb =>
    refine ⟨abc, habc, ?_⟩
    cases habc with
    | left _ => exact .right hb
    | both h₁ h₂ hsum => exact .right ⟨by dsimp; omega, hsum⟩
  | both ha hb hab =>
    cases habc with
    | left _ => exact ⟨_, .left ⟨hb, by (try dsimp only at *); omega⟩, .both ha hb hab⟩
    | both hab hc hsum =>
      refine ⟨_, .both hb hc (by (try dsimp only at *); omega), ?_⟩
      simpa [Nat.add_assoc] using CellJoin.both ha (Nat.add_pos_left hb _) (by (try dsimp only at *); omega : _ + (_ + _) ≤ scale.denominator)

def OwnedMemory.Finite (p : OwnedMemory) : Prop :=
  ∃ support : List Address, ∀ address, p address ≠ none → address ∈ support

def OwnedMemory.Valid (scale : PermissionScale) (p : OwnedMemory) : Prop :=
  p.Finite ∧ ∀ address cell, p address = some cell → cell.Valid scale

def OwnedMemory.Join (scale : PermissionScale) (p q r : OwnedMemory) : Prop :=
  ∀ address, CellJoin scale (p address) (q address) (r address)

def OwnedMemory.empty : OwnedMemory := fun _ => none

def OwnedMemory.singleton (address : Address) (value : BitVec 8) (share : Nat) : OwnedMemory :=
  fun other => if other = address then some ⟨value, share⟩ else none

theorem OwnedMemory.empty_valid (scale : PermissionScale) : empty.Valid scale := by
  refine ⟨⟨[], ?_⟩, ?_⟩
  · intro address h; exact False.elim (h rfl)
  · intro address cell h; cases h

theorem OwnedMemory.singleton_valid (hshare : 0 < share ∧ share ≤ scale.denominator) :
    (singleton address value share).Valid scale := by
  constructor
  · refine ⟨[address], ?_⟩
    intro other h
    by_cases heq : other = address
    · simp [heq]
    · exact False.elim (h (by simp [singleton, heq]))
  · intro other cell h
    simp only [singleton] at h
    split at h
    · cases h; exact hshare
    · cases h

theorem OwnedMemory.split_singleton (ha : 0 < a) (hb : 0 < b)
    (hsum : a + b ≤ scale.denominator) :
    Join scale (singleton address value a) (singleton address value b)
      (singleton address value (a + b)) := by
  intro other
  by_cases heq : other = address
  · simp only [singleton, heq, ↓reduceIte]
    exact .both ha hb hsum
  · simp only [singleton, heq, ↓reduceIte]
    exact .empty

theorem OwnedMemory.join_comm (h : Join scale p q r) : Join scale q p r :=
  fun address => (h address).comm

theorem OwnedMemory.join_unique (h : Join scale p q r) (h' : Join scale p q r') : r = r' := by
  funext address
  exact (h address).unique (h' address)

theorem OwnedMemory.join_assoc (hab : Join scale a b ab) (habc : Join scale ab c abc) :
    ∃ bc, Join scale b c bc ∧ Join scale a bc abc := by
  classical
  let witnesses := fun address => (hab address).assoc (habc address)
  exact ⟨fun address => Classical.choose (witnesses address),
    fun address => (Classical.choose_spec (witnesses address)).1,
    fun address => (Classical.choose_spec (witnesses address)).2⟩

theorem OwnedMemory.join_empty (h : p.Valid scale) : Join scale p empty p := by
  intro address
  cases heq : p address with
  | none => exact .empty
  | some cell => exact .left (h.2 address cell heq)

theorem OwnedMemory.join_valid (hp : p.Valid scale) (hq : q.Valid scale)
    (h : Join scale p q r) : r.Valid scale := by
  obtain ⟨ps, hps⟩ := hp.1
  obtain ⟨qs, hqs⟩ := hq.1
  constructor
  · refine ⟨ps ++ qs, ?_⟩
    intro address hr
    cases hj : p address with
    | some cell => exact List.mem_append_left _ (hps address (by simp [hj]))
    | none =>
      have hq : q address ≠ none := by
        intro heq
        have hc := h address
        rw [hj, heq] at hc
        exact hr hc.empty_result
      exact List.mem_append_right _ (hqs address hq)
  · intro address cell heq
    exact (h address).valid cell heq

/-- The combined ownership describes exactly the bytes in the runtime heap. -/
def OwnedMemory.Realizes (p : OwnedMemory) (heap : Heap) : Prop :=
  ∀ address, heap.read address = (p address).map OwnedCell.value

theorem OwnedMemory.owned_read {p : OwnedMemory} {heap : Heap} (h : p.Realizes heap) (owned : p address = some cell) :
    heap.read address = some cell.value := by rw [h address, owned]; rfl

/-- The read justification in F.1 is valid in every compatible memory frame. -/
theorem OwnedMemory.framed_read (joined : Join scale owned frame total)
    (concrete : total.Realizes heap) (cell : owned address = some permission) :
    heap.read address = some permission.value := by
  have h := joined address
  rw [cell] at h
  obtain ⟨combined, found, value, _⟩ := h.left_value
  simpa [value] using OwnedMemory.owned_read concrete found

def OwnedMemory.update (p : OwnedMemory) (address : Address) (cell : OwnedCell) : OwnedMemory :=
  fun other => if other = address then some cell else p other

/-- Full ownership permits replacing a byte without changing any framed cell. -/
theorem OwnedMemory.framed_write (joined : Join scale owned frame total)
    (cell : owned address = some ⟨oldValue, scale.denominator⟩) :
    Join scale (owned.update address ⟨newValue, scale.denominator⟩) frame
      (total.update address ⟨newValue, scale.denominator⟩) := by
  intro other
  by_cases heq : other = address
  · subst other
    have h := joined address
    rw [cell] at h
    have frameEmpty := h.full_left.1
    simp only [update, ↓reduceIte, frameEmpty]
    exact .left ⟨scale.positive, Nat.le_refl _⟩
  · simpa [update, heq] using joined other

/-- Relate the logical update to the existing concrete byte-heap operation. -/
theorem OwnedMemory.realizes_write {total : OwnedMemory} {heap final : Heap}
    (concrete : total.Realizes heap) (write : heap.write address byte = some final) :
    (total.update address ⟨byte, share⟩).Realizes final := by
  unfold Heap.write at write
  split at write
  next present =>
    cases write
    intro other
    by_cases heq : other = address
    · subst other
      simp [Heap.read, update, present]
    · simpa [Heap.read, update, heq] using concrete other
  next absent => cases write

/-- Tokens agree within a block, not across unrelated blocks. -/
structure ThreadKey where
  block : Nat
  thread : Nat
  deriving Repr, DecidableEq

abbrev Protocol := List Nat
abbrev TokenMap (α : Type) := ThreadKey → Option α

def TokenMap.empty : TokenMap α := fun _ => none

def TokenMap.singleton (key : ThreadKey) (value : α) : TokenMap α :=
  fun other => if other = key then some value else none

def TokenMap.Finite (tokens : TokenMap α) : Prop :=
  ∃ support : List ThreadKey, ∀ key, tokens key ≠ none → key ∈ support

def TokenMap.Uniform (tokens : TokenMap α) : Prop :=
  ∀ a b x y, a.block = b.block → tokens a = some x → tokens b = some y → x = y

def TokenMap.Disjoint (left right : TokenMap α) : Prop :=
  ∀ key, left key = none ∨ right key = none

def TokenMap.union (left right : TokenMap α) : TokenMap α :=
  fun key => (left key).or (right key)

theorem TokenMap.singleton_value (h : singleton key value other = some found) :
    other = key ∧ found = value := by
  simp only [singleton] at h
  split at h <;> simp_all

theorem TokenMap.union_value (h : union left right key = some value) :
    left key = some value ∨ right key = some value := by
  cases heq : left key with
  | none => exact .inr (by simpa [union, heq] using h)
  | some x => exact .inl (by simpa [union, heq] using h)

def TokenMap.Join (left right combined : TokenMap α) : Prop :=
  Disjoint left right ∧ combined = union left right

theorem TokenMap.empty_finite : (empty : TokenMap α).Finite :=
  ⟨[], fun _ h => False.elim (h rfl)⟩

theorem TokenMap.empty_uniform : (empty : TokenMap α).Uniform := by
  intro a b x y _ h _
  cases h

theorem TokenMap.singleton_finite (key : ThreadKey) (value : α) :
    (singleton key value).Finite := by
  refine ⟨[key], ?_⟩
  intro other h
  by_cases heq : other = key
  · simp [heq]
  · exact False.elim (h (by simp [singleton, heq]))

theorem TokenMap.join_empty (tokens : TokenMap α) : Join tokens empty tokens := by
  refine ⟨fun _ => .inr rfl, ?_⟩
  funext key
  simp [union, empty]

theorem TokenMap.join_comm (h : Join left right combined) : Join right left combined := by
  refine ⟨fun key => (h.1 key).symm, ?_⟩
  rw [h.2]
  funext key
  rcases h.1 key with hl | hr
  · simp [union, hl]
  · simp [union, hr]

theorem TokenMap.union_finite (hl : left.Finite) (hr : right.Finite) : (union left right).Finite := by
  obtain ⟨ls, hls⟩ := hl
  obtain ⟨rs, hrs⟩ := hr
  refine ⟨ls ++ rs, ?_⟩
  intro key h
  cases heq : left key with
  | some x => exact List.mem_append_left _ (hls key (by simp [heq]))
  | none =>
    apply List.mem_append_right _ (hrs key ?_)
    simpa [union, heq] using h

theorem TokenMap.join_assoc (hab : Join a b ab) (habc : Join ab c abc) :
    Join b c (union b c) ∧ Join a (union b c) abc := by
  have hbc : Disjoint b c := by
    intro key
    rcases habc.1 key with h | h
    · left
      rw [hab.2] at h
      simpa only [union, Option.or_eq_none_iff] using (show (b key = none) from by
        cases ha : a key <;> simp_all [union])
    · exact .inr h
  refine ⟨⟨hbc, rfl⟩, ?_, ?_⟩
  · intro key
    rcases hab.1 key with ha | hb
    · exact .inl ha
    · rcases habc.1 key with hab0 | hc
      · left
        rw [hab.2] at hab0
        cases ha : a key <;> simp_all [union]
      · right; simp [union, hb, hc]
  · rw [habc.2, hab.2]
    funext key
    simp only [union]
    cases a key <;> rfl

theorem TokenMap.uniform_left (h : Join left right combined) (hu : combined.Uniform) : left.Uniform := by
  intro a b x y hab ha hb
  apply hu a b x y hab
  · simp [h.2, union, ha]
  · simp [h.2, union, hb]

theorem TokenMap.uniform_right (h : Join left right combined) (hu : combined.Uniform) : right.Uniform :=
  TokenMap.uniform_left (TokenMap.join_comm h) hu

theorem TokenMap.singleton_uniform (key : ThreadKey) (value : α) :
    (singleton key value).Uniform := by
  intro a b x y _ ha hb
  simp only [singleton] at ha hb
  split at ha <;> split at hb <;> simp_all

theorem TokenMap.protocol_agreement
    (h : Join left right combined) (hu : combined.Uniform)
    (ha : left a = some p) (hb : right b = some q) (sameBlock : a.block = b.block) : p = q := by
  apply hu a b p q sameBlock
  · simp [h.2, union, ha]
  · rcases h.1 b with hl | hr
    · simp [h.2, union, hl, hb]
    · rw [hr] at hb; cases hb

/-- Section C: memory, work credits, access phases, and remaining protocols. -/
structure Resource where
  memory : OwnedMemory
  credits : Nat
  phases : TokenMap Nat
  sync : TokenMap Protocol

def Resource.empty : Resource := ⟨OwnedMemory.empty, 0, TokenMap.empty, TokenMap.empty⟩

structure Resource.Valid (scale : PermissionScale) (r : Resource) : Prop where
  memory : r.memory.Valid scale
  phasesFinite : r.phases.Finite
  syncFinite : r.sync.Finite
  phasesUniform : r.phases.Uniform
  syncUniform : r.sync.Uniform

/-- Combine compatible ownership, for example a callee's ownership and its caller's frame. -/
structure Resource.Join (scale : PermissionScale) (left right combined : Resource) : Prop where
  leftValid : left.Valid scale
  rightValid : right.Valid scale
  combinedValid : combined.Valid scale
  memory : OwnedMemory.Join scale left.memory right.memory combined.memory
  credits : combined.credits = left.credits + right.credits
  phases : TokenMap.Join left.phases right.phases combined.phases
  sync : TokenMap.Join left.sync right.sync combined.sync

def Resource.TokenFree (r : Resource) : Prop :=
  r.phases = TokenMap.empty ∧ r.sync = TokenMap.empty

def Resource.MemoryOnly (r : Resource) : Prop := r.TokenFree ∧ r.credits = 0

theorem Resource.empty_valid (scale : PermissionScale) : empty.Valid scale :=
  ⟨OwnedMemory.empty_valid scale, TokenMap.empty_finite, TokenMap.empty_finite,
    TokenMap.empty_uniform, TokenMap.empty_uniform⟩

theorem Resource.join_empty (h : r.Valid scale) : Join scale r empty r :=
  ⟨h, empty_valid scale, h, OwnedMemory.join_empty h.memory,
    (Nat.add_zero _).symm, TokenMap.join_empty _, TokenMap.join_empty _⟩

theorem Resource.join_comm (h : Join scale left right combined) : Join scale right left combined := by
  obtain ⟨hl, hr, hc, hm, hk, hp, hs⟩ := h
  exact ⟨hr, hl, hc, OwnedMemory.join_comm hm, by (try dsimp only at *); omega, TokenMap.join_comm hp, TokenMap.join_comm hs⟩

theorem Resource.join_assoc (hab : Join scale a b ab) (habc : Join scale ab c abc) :
    ∃ bc, Join scale b c bc ∧ Join scale a bc abc := by
  obtain ⟨ha, hb, _, hmab, hkab, hpab, hsab⟩ := hab
  obtain ⟨_, hc, habcValid, hmabc, hkabc, hpabc, hsabc⟩ := habc
  obtain ⟨memory, hmbc, hma⟩ := OwnedMemory.join_assoc hmab hmabc
  obtain ⟨hpbc, hpa⟩ := TokenMap.join_assoc hpab hpabc
  obtain ⟨hsbc, hsa⟩ := TokenMap.join_assoc hsab hsabc
  let bc : Resource := ⟨memory, b.credits + c.credits,
    TokenMap.union b.phases c.phases, TokenMap.union b.sync c.sync⟩
  have hbc : bc.Valid scale :=
    ⟨OwnedMemory.join_valid hb.memory hc.memory hmbc,
      TokenMap.union_finite hb.phasesFinite hc.phasesFinite,
      TokenMap.union_finite hb.syncFinite hc.syncFinite,
      TokenMap.uniform_right hpa habcValid.phasesUniform,
      TokenMap.uniform_right hsa habcValid.syncUniform⟩
  exact ⟨bc, ⟨hb, hc, hbc, hmbc, rfl, hpbc, hsbc⟩,
    ⟨ha, hbc, habcValid, hma, by dsimp [bc]; omega, hpa, hsa⟩⟩

/-- The ownership contradiction used for race freedom in section F. -/
theorem Resource.no_write_read (h : Join scale left right combined)
    (hw : left.memory address = some ⟨v, scale.denominator⟩)
    (hr : right.memory address = some ⟨w, share⟩) : False := by
  have hc := h.memory address
  rw [hw, hr] at hc
  exact hc.no_write_read

/-- A completed thread and a waiting thread cannot own compatible protocols. -/
theorem Resource.no_finished_waiter (h : Join scale left right combined)
    (done : left.sync a = some []) (waiting : right.sync b = some (label :: rest))
    (sameBlock : a.block = b.block) : False := by
  have agree := TokenMap.protocol_agreement h.sync h.combinedValid.syncUniform done waiting sameBlock
  cases agree

/-- Section C: finite resource composition used by separating conjunction. -/
inductive Resource.Sum (scale : PermissionScale) : List Resource → Resource → Prop where
  | nil : Sum scale [] empty
  | cons : Join scale first rest total → Sum scale others rest → Sum scale (first :: others) total

inductive OwnedMemory.Sum (scale : PermissionScale) : List OwnedMemory → OwnedMemory → Prop where
  | nil : Sum scale [] empty
  | cons : Join scale first rest total → Sum scale others rest → Sum scale (first :: others) total

theorem Resource.Sum.memory (h : Sum scale resources total) :
    OwnedMemory.Sum scale (resources.map Resource.memory) total.memory := by
  induction h with
  | nil => exact .nil
  | cons join _ ih => exact .cons join.memory ih

theorem Resource.Sum.credits (h : Sum scale resources total) :
    total.credits = (resources.map Resource.credits).sum := by
  induction h with
  | nil => rfl
  | cons join _ ih => simpa [ih] using join.credits

theorem OwnedMemory.Sum.unique (h : Sum scale heaps total) (h' : Sum scale heaps other) : total = other := by
  induction h generalizing other with
  | nil => cases h'; rfl
  | cons join _ ih =>
    cases h' with
    | cons join' rest' =>
      have heq := ih rest'
      cases heq
      exact OwnedMemory.join_unique join join'

theorem Resource.join_unique (h : Join scale a b c) (h' : Join scale a b d) : c = d := by
  have hm := OwnedMemory.join_unique h.memory h'.memory
  have hk := h.credits.trans h'.credits.symm
  have hp := h.phases.2.trans h'.phases.2.symm
  have hs := h.sync.2.trans h'.sync.2.symm
  cases c; cases d; simp_all

theorem Resource.Sum.unique (h : Sum scale resources total) (h' : Sum scale resources other) : total = other := by
  induction h generalizing other with
  | nil => cases h'; rfl
  | cons join _ ih =>
    cases h' with
    | cons join' rest' =>
      have heq := ih rest'
      cases heq
      exact Resource.join_unique join join'

/-- Updating an owned cell does not change its finite support. -/
theorem OwnedMemory.update_valid {p : OwnedMemory} {value : OwnedCell} (valid : p.Valid scale)
    (cell : value.Valid scale) : (p.update address value).Valid scale := by
  obtain ⟨support, finite⟩ := valid.1
  constructor
  · refine ⟨address :: support, ?_⟩
    intro other present
    by_cases eq : other = address
    · simp [eq]
    · exact List.mem_cons_of_mem _ (finite other (by simpa [update, eq] using present))
  · intro other found eq
    by_cases same : other = address
    · simp [update, same] at eq
      cases eq
      exact cell
    · exact valid.2 other found (by simpa [update, same] using eq)

def Resource.write (r : Resource) (address : Address) (byte : BitVec 8)
    (scale : PermissionScale) : Resource :=
  { r with memory := r.memory.update address ⟨byte, scale.denominator⟩ }

theorem Resource.write_valid {r : Resource} (valid : r.Valid scale) : (r.write address byte scale).Valid scale :=
  { valid with memory := OwnedMemory.update_valid valid.memory ⟨scale.positive, Nat.le_refl _⟩ }

/-- F.2 for writes: the same frame joins after the full-share cell is updated. -/
theorem Resource.framed_write (joined : Join scale owned frame total)
    (cell : owned.memory address = some ⟨old, scale.denominator⟩) :
    Join scale (owned.write address byte scale) frame (total.write address byte scale) :=
  { joined with
    leftValid := write_valid joined.leftValid
    combinedValid := write_valid joined.combinedValid
    memory := OwnedMemory.framed_write joined.memory cell }

theorem Heap.write_exists {heap : Heap} (read : heap.read address = some old) (byte : BitVec 8) :
    ∃ final, heap.write address byte = some final := by
  unfold Heap.read at read
  split at read
  · simp [Heap.write, *]
  · cases read

theorem CellJoin.valid_left (joined : CellJoin scale p q result) :
    ∀ cell, p = some cell → cell.Valid scale := by
  cases joined <;> intro cell found
  · cases found
  · cases found; assumption
  · cases found
  · cases found; constructor <;> dsimp at * <;> omega

theorem Resource.valid_credits {r : Resource} (valid : r.Valid scale) (credits : Nat) :
    Resource.Valid scale { r with credits := credits } :=
  ⟨valid.memory, valid.phasesFinite, valid.syncFinite, valid.phasesUniform, valid.syncUniform⟩

/-- A subheap of a finite joined heap remains a valid finite permission heap. -/
theorem OwnedMemory.valid_left (joined : Join scale left right total)
    (valid : total.Valid scale) : left.Valid scale := by
  obtain ⟨support, finite⟩ := valid.1
  constructor
  · refine ⟨support, ?_⟩
    intro address present
    cases found : left address with
    | none => exact False.elim (present found)
    | some cell =>
      have h := joined address
      rw [found] at h
      obtain ⟨combined, eq, _, _⟩ := h.left_value
      exact finite address (by simp [eq])
  · intro address cell found
    exact (joined address).valid_left cell found

theorem OwnedMemory.Sum.valid_members (summed : Sum scale heaps total)
    (valid : total.Valid scale) : ∀ p ∈ heaps, p.Valid scale := by
  induction summed with
  | nil => simp
  | cons joined rest ih =>
    intro p member
    rcases List.mem_cons.mp member with eq | member
    · subst p
      exact OwnedMemory.valid_left joined valid
    · exact ih (OwnedMemory.valid_left (OwnedMemory.join_comm joined) valid) p member

/-- Consuming one loop credit preserves every compatible frame. -/
theorem Resource.consume_credit (joined : Join scale owned frame total)
    (positive : 0 < owned.credits) :
    Join scale { owned with credits := owned.credits - 1 } frame
      { total with credits := total.credits - 1 } := by
  refine ⟨valid_credits joined.leftValid _, joined.rightValid, valid_credits joined.combinedValid _,
    joined.memory, ?_, joined.phases, joined.sync⟩
  have credits := joined.credits
  dsimp
  omega

/-- A collective release updates tokens of one block only. -/
def TokenMap.mapBlock (block : Nat) (f : α → α) (tokens : TokenMap α) : TokenMap α :=
  fun key => if key.block = block then (tokens key).map f else tokens key

theorem TokenMap.mapBlock_finite (finite : tokens.Finite) :
    (mapBlock block f tokens).Finite := by
  obtain ⟨support, finite⟩ := finite
  refine ⟨support, ?_⟩
  intro key present
  apply finite key
  intro absent
  exact present (by simp [mapBlock, absent])

theorem TokenMap.mapBlock_uniform (uniform : tokens.Uniform) :
    (mapBlock block f tokens).Uniform := by
  intro a b x y same ha hb
  by_cases inside : a.block = block
  · have insideB : b.block = block := same.symm.trans inside
    simp only [mapBlock, inside, insideB, ↓reduceIte] at ha hb
    cases ea : tokens a with
    | none => simp [ea] at ha
    | some xa =>
      cases eb : tokens b with
      | none => simp [eb] at hb
      | some xb =>
        have eq := uniform a b xa xb same ea eb
        simp only [ea, Option.map_some, Option.some.injEq] at ha
        simp only [eb, Option.map_some, Option.some.injEq] at hb
        exact ha.symm.trans ((congrArg f eq).trans hb)
  · have outsideB : b.block ≠ block := fun h => inside (same.trans h)
    simp only [mapBlock, inside, outsideB, ↓reduceIte] at ha hb
    exact uniform a b x y same ha hb

theorem TokenMap.mapBlock_join (joined : Join a b total) :
    Join (mapBlock block f a) (mapBlock block f b) (mapBlock block f total) := by
  constructor
  · intro key
    rcases joined.1 key with ha | hb
    · exact .inl (by simp [mapBlock, ha])
    · exact .inr (by simp [mapBlock, hb])
  · rw [joined.2]
    funext key
    by_cases inside : key.block = block
    · simp only [mapBlock, inside, ↓reduceIte, union]
      cases a key <;> rfl
    · simp [mapBlock, inside, union]

@[simp] theorem TokenMap.mapBlock_empty {f : α → α} :
    mapBlock block f (empty : TokenMap α) = empty := by
  funext key
  simp [mapBlock, empty]

/-- Phase changes and protocol consumption occur only at collective release. -/
def Resource.release (r : Resource) (block nextPhase : Nat) : Resource :=
  { r with
    phases := TokenMap.mapBlock block (fun _ => nextPhase) r.phases
    sync := TokenMap.mapBlock block List.tail r.sync }

theorem Resource.release_valid {r : Resource} (valid : r.Valid scale) :
    (r.release block nextPhase).Valid scale :=
  ⟨valid.memory, TokenMap.mapBlock_finite valid.phasesFinite,
    TokenMap.mapBlock_finite valid.syncFinite,
    TokenMap.mapBlock_uniform valid.phasesUniform, TokenMap.mapBlock_uniform valid.syncUniform⟩

theorem Resource.release_join (joined : Join scale a b total) :
    Join scale (a.release block nextPhase) (b.release block nextPhase)
      (total.release block nextPhase) :=
  ⟨release_valid joined.leftValid, release_valid joined.rightValid,
    release_valid joined.combinedValid, joined.memory, joined.credits,
    TokenMap.mapBlock_join joined.phases, TokenMap.mapBlock_join joined.sync⟩

@[simp] theorem Resource.release_empty : empty.release block nextPhase = empty := by
  simp [release, empty]

theorem Resource.release_tokenFree {r : Resource} (free : r.TokenFree) : r.release block nextPhase = r := by
  obtain ⟨phases, sync⟩ := free
  cases r
  simp_all [release]

/-- The token portion of F.3 preserves collective compatibility and work credits. -/
theorem Resource.Sum.release (summed : Sum scale resources total) :
    Sum scale (resources.map (fun r => r.release block nextPhase)) (total.release block nextPhase) := by
  induction summed with
  | nil => simpa using (Sum.nil : Sum scale [] empty)
  | cons joined rest ih => exact .cons (release_join joined) ih

theorem Resource.valid_memory {r : Resource} (valid : r.Valid scale)
    {p : OwnedMemory} (memory : p.Valid scale) : Resource.Valid scale { r with memory := p } :=
  ⟨memory, valid.phasesFinite, valid.syncFinite, valid.phasesUniform, valid.syncUniform⟩

/-- Replace a family's memories while retaining its credits and protocol tokens. -/
theorem Resource.Sum.replace_memory {keys : List α} {resources : α → Resource}
    {memories : α → OwnedMemory}
    (summed : Sum scale (keys.map resources) total)
    (memorySum : OwnedMemory.Sum scale (keys.map memories) memoryTotal)
    (memoryValid : memoryTotal.Valid scale) :
    Sum scale (keys.map fun key => { resources key with memory := memories key })
      { total with memory := memoryTotal } := by
  induction keys generalizing total memoryTotal with
  | nil =>
    cases summed
    cases memorySum
    exact .nil
  | cons key keys ih =>
    cases summed with
    | cons joined rest =>
      cases memorySum with
      | cons memoryJoin memoryRest =>
        have leftValid := OwnedMemory.valid_left memoryJoin memoryValid
        have rightValid := OwnedMemory.valid_left (OwnedMemory.join_comm memoryJoin) memoryValid
        exact .cons
          ⟨valid_memory joined.leftValid leftValid, valid_memory joined.rightValid rightValid,
            valid_memory joined.combinedValid memoryValid, memoryJoin,
            joined.credits, joined.phases, joined.sync⟩
          (ih rest memoryRest rightValid)

theorem Resource.Sum.valid (summed : Sum scale resources total) : total.Valid scale := by
  cases summed with
  | nil => exact empty_valid scale
  | cons joined _ => exact joined.combinedValid

def OwnedCell.amount (cell : Option OwnedCell) : Nat :=
  (cell.map OwnedCell.share).getD 0

theorem CellJoin.amount (joined : CellJoin scale p q result) :
    OwnedCell.amount result = OwnedCell.amount p + OwnedCell.amount q := by
  cases joined <;> simp [OwnedCell.amount]

theorem OwnedMemory.Sum.amount (summed : Sum scale heaps total) (address : Address) :
    OwnedCell.amount (total address) =
      (heaps.map fun p => OwnedCell.amount (p address)).sum := by
  induction summed with
  | nil => rfl
  | cons joined rest ih =>
    simpa [ih] using (joined address).amount

private theorem sum_append (a b : List Nat) : (a ++ b).sum = a.sum + b.sum := by
  induction a with
  | nil => simp
  | cons x xs ih => simp [ih, Nat.add_assoc]

theorem Resource.Sum.valid_members (summed : Sum scale resources total) :
    ∀ r ∈ resources, r.Valid scale := by
  intro r member
  induction summed with
  | nil => cases member
  | cons joined rest ih =>
    rcases List.mem_cons.mp member with eq | member
    · subst r; exact joined.leftValid
    · exact ih member

/-- Race freedom for any two distinct positions in a compatible thread family. -/
theorem Resource.Sum.no_write_read
    (summed : Sum scale (before ++ writer :: between ++ reader :: after) total)
    (write : writer.memory address = some ⟨v, scale.denominator⟩)
    (read : reader.memory address = some ⟨w, share⟩) : False := by
  have amount := summed.memory.amount address
  simp only [List.map_append, List.map_cons, List.map_map, sum_append,
    List.sum_cons, write, read, OwnedCell.amount, Option.map_some, Option.getD_some] at amount
  have readerValid := summed.valid_members reader (by simp)
  have positive := (readerValid.memory.2 address ⟨w, share⟩ read).1
  have bound : OwnedCell.amount (total.memory address) ≤ scale.denominator := by
    cases found : total.memory address with
    | none => simp [OwnedCell.amount]
    | some cell => exact (summed.valid.memory.2 address cell found).2
  dsimp at positive
  simp only [OwnedCell.amount] at bound
  omega

theorem TokenMap.Join.left_lookup (joined : Join a b total) (found : a key = some value) :
    total key = some value := by simp [joined.2, union, found]

theorem TokenMap.Join.right_lookup (joined : Join a b total) (found : b key = some value) :
    total key = some value := (TokenMap.join_comm joined).left_lookup found

theorem Resource.Sum.sync_lookup (summed : Sum scale resources total)
    (member : r ∈ resources) (found : r.sync key = some protocol) :
    total.sync key = some protocol := by
  induction summed with
  | nil => cases member
  | cons joined rest ih =>
    rcases List.mem_cons.mp member with eq | member
    · subst r
      exact joined.sync.left_lookup found
    · exact joined.sync.right_lookup (ih member)

/-- No block can mix a completed participant with a participant awaiting a barrier. -/
theorem Resource.Sum.no_finished_waiter (summed : Sum scale resources total)
    (finishedMember : finished ∈ resources) (waitingMember : waiting ∈ resources)
    (done : finished.sync a = some []) (wait : waiting.sync b = some (label :: rest))
    (sameBlock : a.block = b.block) : False := by
  have agree := summed.valid.syncUniform a b [] (label :: rest) sameBlock
    (summed.sync_lookup finishedMember done) (summed.sync_lookup waitingMember wait)
  cases agree

/-- All waiting participants in one block agree on their next barrier label. -/
theorem Resource.Sum.waiters_agree (summed : Sum scale resources total)
    (firstMember : first ∈ resources) (secondMember : second ∈ resources)
    (firstWait : first.sync a = some (firstLabel :: firstRest))
    (secondWait : second.sync b = some (secondLabel :: secondRest))
    (sameBlock : a.block = b.block) : firstLabel = secondLabel := by
  have agree := summed.valid.syncUniform a b _ _ sameBlock
    (summed.sync_lookup firstMember firstWait) (summed.sync_lookup secondMember secondWait)
  exact (List.cons.inj agree).1

end CatenaLean
