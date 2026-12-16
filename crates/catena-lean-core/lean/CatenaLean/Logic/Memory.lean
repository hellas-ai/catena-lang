import CatenaLean.Logic.Resources

namespace CatenaLean

/-- Keep a cell's value while selecting a permission amount; zero means no ownership. -/
def OwnedMemory.withShares (source : OwnedMemory) (shares : Address → Nat) : OwnedMemory :=
  fun address => if shares address = 0 then none
    else (source address).map (fun cell => { cell with share := shares address })

private theorem CellJoin.select {source : Option OwnedCell} {left right : Nat} (valid : ∀ cell, source = some cell → cell.Valid scale)
    (sum : left + right = OwnedCell.amount source) :
    CellJoin scale
      (if left = 0 then none else source.map (fun cell => { cell with share := left }))
      (if right = 0 then none else source.map (fun cell => { cell with share := right })) source := by
  cases source with
  | none => simp [OwnedCell.amount] at sum; simp; exact .empty
  | some cell =>
    have hv := valid cell rfl
    simp only [OwnedCell.amount, Option.map_some, Option.getD_some] at sum
    by_cases hl : left = 0 <;> by_cases hr : right = 0
    · simp [hl, hr] at sum
      have positive := hv.1
      omega
    · subst left
      have equal : right = cell.share := by omega
      subst right
      simpa [Nat.ne_of_gt hv.1] using CellJoin.right (scale := scale) hv
    · subst right
      have equal : left = cell.share := by omega
      subst left
      simpa [Nat.ne_of_gt hv.1] using CellJoin.left (scale := scale) hv
    · simp only [hl, hr, ↓reduceIte, Option.map_some]
      cases cell with | mk value share =>
        simp only at sum hv ⊢
        subst share
        exact .both (by omega) (by omega) hv.2

variable {source : OwnedMemory} {outer inner : Address → Nat}

private theorem OwnedMemory.withShares_id
    (valid : ∀ address cell, source address = some cell → cell.Valid scale) :
    source.withShares (fun a => OwnedCell.amount (source a)) = source := by
  funext a
  cases found : source a with
  | none => simp [withShares, found, OwnedCell.amount]
  | some cell =>
    have h := valid a cell found
    simp [withShares, found, OwnedCell.amount, Nat.ne_of_gt h.1]

theorem OwnedMemory.withShares_comp (bounded : ∀ a, inner a ≤ outer a) :
    (source.withShares outer).withShares inner = source.withShares inner := by
  funext a
  by_cases hi : inner a = 0
  · simp [withShares, hi]
  · have ho : outer a ≠ 0 := by have h := bounded a; omega
    simp [withShares, hi, ho, Option.map_map, Function.comp_def]

theorem OwnedMemory.withShares_amount (bounded : ∀ a, inner a ≤ OwnedCell.amount (source a)) :
    ∀ a, OwnedCell.amount (source.withShares inner a) = inner a := by
  intro a
  have bound := bounded a
  cases found : source a with
  | none =>
    have zero : inner a = 0 := by simp [OwnedCell.amount, found] at bound; exact bound
    simp [withShares, zero, OwnedCell.amount]
  | some cell =>
    by_cases zero : inner a = 0 <;> simp [withShares, zero, found, OwnedCell.amount]

private theorem OwnedMemory.withShares_validCells
    (valid : ∀ a cell, source a = some cell → cell.Valid scale)
    (bounded : ∀ a, inner a ≤ OwnedCell.amount (source a)) :
    ∀ a cell, source.withShares inner a = some cell → cell.Valid scale := by
  intro a cell found
  have bound := bounded a
  unfold withShares at found
  split at found
  · cases found
  · rename_i positive
    cases old : source a with
    | none => simp [old] at found
    | some original =>
      simp only [old, Option.map_some, Option.some.injEq] at found
      subst cell
      have h := valid a original old
      simp [OwnedCell.amount, old] at bound
      change 0 < inner a ∧ inner a ≤ scale.denominator
      exact ⟨by omega, Nat.le_trans bound h.2⟩

theorem List.member_le_sum_nat {n : Nat} {numbers : List Nat} (member : n ∈ numbers) : n ≤ numbers.sum := by
  induction numbers with
  | nil => cases member
  | cons first rest ih =>
    rcases List.mem_cons.mp member with rfl | member
    · simp
    · have bound := ih member
      simp only [List.sum_cons]
      omega

/-- Any value-preserving partition of permission amounts has the same combined memory. -/
theorem OwnedMemory.sum_withShares (shares : List (Address → Nat))
    (valid : ∀ a cell, source a = some cell → cell.Valid scale)
    (balanced : ∀ a, (shares.map (fun share => share a)).sum = OwnedCell.amount (source a)) :
    Sum scale (shares.map source.withShares) source := by
  induction shares generalizing source with
  | nil =>
    have empty : source = OwnedMemory.empty := by
      funext a
      have balance := balanced a
      cases found : source a with
      | none => rfl
      | some cell =>
        have h := valid a cell found
        simp [OwnedCell.amount, found] at balance
        have positive := h.1
        omega
    subst source
    exact .nil
  | cons first rest ih =>
    let remaining := fun a => (rest.map (fun share => share a)).sum
    have remainingBound : ∀ a, remaining a ≤ OwnedCell.amount (source a) := by
      intro a
      have h := balanced a
      simp only [List.map_cons, List.sum_cons] at h
      dsimp [remaining]
      omega
    have tail := ih (source := source.withShares remaining)
      (withShares_validCells valid remainingBound)
      (fun a => (withShares_amount remainingBound a).symm)
    have same : rest.map (source.withShares remaining).withShares = rest.map source.withShares := by
      apply List.map_inj_left.mpr
      intro share member
      apply withShares_comp
      intro a
      exact List.member_le_sum_nat (List.mem_map.mpr ⟨share, member, rfl⟩)
    rw [same] at tail
    apply Sum.cons (rest := source.withShares remaining) ?_ tail
    intro a
    exact CellJoin.select (valid a) (balanced a)

private theorem OwnedMemory.join_assoc_rev
    (right : OwnedMemory.Join scale b c bc) (joined : OwnedMemory.Join scale a bc total) :
    ∃ ab, OwnedMemory.Join scale a b ab ∧ OwnedMemory.Join scale ab c total := by
  obtain ⟨ab, left, whole⟩ := OwnedMemory.join_assoc
    (OwnedMemory.join_comm right) (OwnedMemory.join_comm joined)
  exact ⟨ab, OwnedMemory.join_comm left, OwnedMemory.join_comm whole⟩

/-- Splitting each participant also splits the collective sum. -/
theorem OwnedMemory.Sum.split {keys : List α} {combined incoming retained : α → OwnedMemory}
    (summed : OwnedMemory.Sum scale (keys.map combined) total)
    (split : ∀ t ∈ keys, OwnedMemory.Join scale (incoming t) (retained t) (combined t)) :
    ∃ owned frame, OwnedMemory.Sum scale (keys.map incoming) owned ∧
      OwnedMemory.Sum scale (keys.map retained) frame ∧ OwnedMemory.Join scale owned frame total := by
  induction keys generalizing total with
  | nil =>
    cases summed
    exact ⟨_, _, .nil, .nil, OwnedMemory.join_empty (OwnedMemory.empty_valid _)⟩
  | cons key keys ih =>
    cases summed with
    | cons joined rest =>
      obtain ⟨owned, frame, ownSum, frameSum, restJoin⟩ :=
        ih rest
          (fun t member => split t (List.mem_cons_of_mem _ member))
      obtain ⟨tail, retainedTail, incomingTail⟩ := OwnedMemory.join_assoc (split key (by simp)) joined
      obtain ⟨middle, first, last⟩ := OwnedMemory.join_assoc_rev restJoin retainedTail
      obtain ⟨allFrame, frameJoin, frameWhole⟩ :=
        OwnedMemory.join_assoc (OwnedMemory.join_comm first) last
      obtain ⟨allOwned, ownJoin, whole⟩ := OwnedMemory.join_assoc_rev frameWhole incomingTail
      exact ⟨allOwned, allFrame, .cons ownJoin ownSum, .cons frameJoin frameSum, whole⟩

/-- Pair two compatible families without changing their collective ownership. -/
theorem OwnedMemory.Sum.merge {keys : List α} {left right : α → OwnedMemory}
    (distinct : keys.Nodup)
    (leftSum : Sum scale (keys.map left) leftTotal)
    (rightSum : Sum scale (keys.map right) rightTotal)
    (joined : Join scale leftTotal rightTotal total) :
    ∃ combined : α → OwnedMemory,
      (∀ key ∈ keys, Join scale (left key) (right key) (combined key)) ∧
      Sum scale (keys.map combined) total := by
  classical
  induction keys generalizing leftTotal rightTotal total with
  | nil =>
    cases leftSum
    cases rightSum
    have equal := join_unique joined (join_empty (empty_valid scale))
    subst total
    exact ⟨fun _ => empty, by simp, .nil⟩
  | cons key keys ih =>
    have unique := List.nodup_cons.mp distinct
    cases leftSum with | @cons _ leftTail _ _ leftJoin leftRest =>
      cases rightSum with | @cons _ rightTail _ _ rightJoin rightRest =>
        obtain ⟨rest, tailRight, firstRest⟩ := join_assoc leftJoin joined
        obtain ⟨middle, tailFirst, middleRest⟩ := join_assoc_rev rightJoin tailRight
        obtain ⟨tails, tailJoin, rightTails⟩ := join_assoc (join_comm tailFirst) middleRest
        obtain ⟨head, headJoin, whole⟩ := join_assoc_rev rightTails firstRest
        obtain ⟨remaining, pairs, sum⟩ := ih unique.2 leftRest rightRest tailJoin
        let combined := fun other => if other = key then head else remaining other
        refine ⟨combined, ?_, ?_⟩
        · intro other member
          rcases List.mem_cons.mp member with rfl | member
          · simpa [combined] using headJoin
          · have different : other ≠ key := by intro equal; subst other; exact unique.1 member
            simpa [combined, different] using pairs other member
        · have tailEq : keys.map combined = keys.map remaining := by
            apply List.map_inj_left.mpr
            intro other member
            have different : other ≠ key := by intro equal; subst other; exact unique.1 member
            simp [combined, different]
          simp only [List.map_cons, combined, ↓reduceIte]
          change Sum scale (head :: keys.map combined) total
          rw [tailEq]
          exact .cons whole sum

theorem OwnedMemory.Sum.validCells (summed : Sum scale memories total) :
    ∀ a cell, total a = some cell → cell.Valid scale := by
  cases summed with
  | nil => intro a cell found; cases found
  | cons joined _ => intro a cell found; exact (joined a).valid cell found

/-- A footprint records permission amounts but imposes no requirement on byte values. -/
def OwnedMemory.HasShares (shares : Address → Nat) (memory : OwnedMemory) : Prop :=
  ∀ address, OwnedCell.amount (memory address) = shares address

theorem List.finRange_nodup (n : Nat) : (List.finRange n).Nodup := by
  apply List.pairwise_iff_getElem.mpr
  intro i j hi hj less eq
  have vals := congrArg Fin.val eq
  simp at vals
  omega

/-- Remove one cell while retaining all other permissions. -/
def OwnedMemory.without (p : OwnedMemory) (address : Address) : OwnedMemory :=
  fun other => if other = address then none else p other

theorem OwnedMemory.without_valid {p : OwnedMemory} (valid : p.Valid scale) :
    (p.without address).Valid scale := by
  constructor
  · obtain ⟨support, finite⟩ := valid.1
    refine ⟨support, ?_⟩
    intro other present
    by_cases same : other = address
    · simp [without, same] at present
    · exact finite other (by simpa [without, same] using present)
  · intro other cell found
    by_cases same : other = address
    · simp [without, same] at found
    · exact valid.2 other cell (by simpa [without, same] using found)

theorem OwnedMemory.extract (valid : p.Valid scale) (found : p address = some cell) :
    Join scale (singleton address cell.value cell.share) (p.without address) p := by
  intro other
  by_cases same : other = address
  · subst other
    simpa [singleton, without, found] using CellJoin.left (valid.2 address cell found)
  · simpa [singleton, without, same] using
      (show CellJoin scale none (p other) (p other) from by
        cases h : p other with
        | none => exact .empty
        | some c => exact .right (valid.2 other c h))

/-- Extracting a cell leaves credits and protocol tokens in the retained resource. -/
theorem Resource.extract (valid : r.Valid scale) (found : r.memory address = some cell) :
    Resource.Join scale
      ⟨OwnedMemory.singleton address cell.value cell.share, 0, TokenMap.empty, TokenMap.empty⟩
      {r with memory := r.memory.without address} r := by
  refine ⟨?_, ?_, valid, OwnedMemory.extract valid.memory found, by simp, ?_, ?_⟩
  · exact ⟨OwnedMemory.singleton_valid (valid.memory.2 address cell found),
      TokenMap.empty_finite, TokenMap.empty_finite, TokenMap.empty_uniform, TokenMap.empty_uniform⟩
  · exact { valid with memory := OwnedMemory.without_valid valid.memory }
  · exact TokenMap.join_comm (TokenMap.join_empty _)
  · exact TokenMap.join_comm (TokenMap.join_empty _)

theorem OwnedMemory.HasShares.readable (shape : HasShares shares p)
    (positive : 0 < shares address) : ∃ cell, p address = some cell := by
  have h := shape address
  cases found : p address with
  | none => simp [found, OwnedCell.amount] at h; omega
  | some cell => exact ⟨cell, rfl⟩

theorem OwnedMemory.HasShares.writable {scale : PermissionScale} (shape : HasShares shares p)
    (full : shares address = scale.denominator) :
    ∃ byte, p address = some ⟨byte, scale.denominator⟩ := by
  obtain ⟨cell, found⟩ := shape.readable (by rw [full]; exact scale.positive)
  have amount := shape address
  simp only [found, OwnedCell.amount, Option.map_some, Option.getD_some, full] at amount
  cases cell
  simp_all

/-- A full-share write changes values, not the permission footprint. -/
theorem OwnedMemory.HasShares.write {scale : PermissionScale} (shape : HasShares shares p)
    (full : shares address = scale.denominator) :
    HasShares shares (p.update address ⟨byte, scale.denominator⟩) := by
  intro other
  by_cases same : other = address
  · subst other
    simpa [OwnedMemory.update, OwnedCell.amount] using full.symm
  · simpa [OwnedMemory.update, same] using shape other

theorem OwnedMemory.withShares_valid (valid : source.Valid scale)
    (bounded : ∀ a, inner a ≤ OwnedCell.amount (source a)) : (source.withShares inner).Valid scale := by
  refine ⟨?_, withShares_validCells valid.2 bounded⟩
  obtain ⟨support, finite⟩ := valid.1
  refine ⟨support, ?_⟩
  intro address present
  apply finite address
  intro absent
  apply present
  simp [withShares, absent]

theorem OwnedMemory.join_withShares {left right : Address → Nat}
    (valid : source.Valid scale)
    (bounded : ∀ a, left a + right a ≤ OwnedCell.amount (source a)) :
    Join scale (source.withShares left) (source.withShares right)
      (source.withShares (fun a => left a + right a)) := by
  have selected : Join scale
      ((source.withShares (fun a => left a + right a)).withShares left)
      ((source.withShares (fun a => left a + right a)).withShares right)
      (source.withShares (fun a => left a + right a)) := by
    intro address
    exact CellJoin.select ((withShares_valid valid bounded).2 address)
      ((withShares_amount bounded address).symm)
  rw [withShares_comp (fun a => Nat.le_add_right (left a) (right a)),
    withShares_comp (fun a => Nat.le_add_left (right a) (left a))] at selected
  exact selected

end CatenaLean
