import CatenaLean.Logic.Memory

namespace CatenaLean

/-- Section D: a row contains only memory assertions. Logical parameters are
instantiated before choosing the row, independently for each thread. -/
structure BarrierRow where
  label : Nat
  nextPhase : Nat
  owner : ThreadKey
  input : OwnedMemory → Prop
  output : OwnedMemory → Prop

abbrev BarrierTable := BarrierRow → Prop

/-- Join each participant's contribution to its retained frame, then join participants. -/
def OwnedMemory.FramedSum (scale : PermissionScale)
    (owned frames : Fin count → OwnedMemory) (total : OwnedMemory) : Prop :=
  ∃ combined : Fin count → OwnedMemory,
    (∀ t, OwnedMemory.Join scale (owned t) (frames t) (combined t)) ∧
    OwnedMemory.Sum scale ((List.finRange count).map combined) total

/-- Section E: all independently instantiated rows for a block must redistribute
the same permission heap and preserve compatibility with every retained frame. -/
def BarrierTable.Valid (table : BarrierTable) (scale : PermissionScale) (grid : Grid) : Prop :=
  ∀ (block : Fin grid.blockCount) (label : Nat)
    (rows : Fin grid.threadsPerBlock → BarrierRow)
    (incoming frames : Fin grid.threadsPerBlock → OwnedMemory)
    (ownedTotal total : OwnedMemory),
    (∀ t, table (rows t) ∧ (rows t).label = label ∧
      (rows t).owner = ⟨block.val, t.val⟩) →
    (∀ t, (rows t).input (incoming t)) →
    OwnedMemory.Sum scale ((List.finRange grid.threadsPerBlock).map incoming) ownedTotal →
    OwnedMemory.FramedSum scale incoming frames total →
    ∃ (phase : Nat) (outgoing : Fin grid.threadsPerBlock → OwnedMemory),
      (∀ t, (rows t).nextPhase = phase ∧ (rows t).output (outgoing t)) ∧
      OwnedMemory.Sum scale ((List.finRange grid.threadsPerBlock).map outgoing) ownedTotal ∧
      OwnedMemory.FramedSum scale outgoing frames total

/-- Collective conservation is enough to preserve every participant's retained frame. -/
theorem OwnedMemory.FramedSum.repartition {count : Nat}
    {incoming frames outgoing : Fin count → OwnedMemory}
    (framed : FramedSum scale incoming frames total)
    (before : Sum scale ((List.finRange count).map incoming) owned)
    (after : Sum scale ((List.finRange count).map outgoing) owned) :
    FramedSum scale outgoing frames total := by
  obtain ⟨combined, pairs, sum⟩ := framed
  obtain ⟨owned', retained, before', framesSum, joined⟩ :=
    sum.split (fun key _ => pairs key)
  have equal := before.unique before'
  subst owned'
  obtain ⟨combined', pairs', sum'⟩ := after.merge (List.finRange_nodup _) framesSum joined
  exact ⟨combined', fun key => pairs' key (by simp [List.finRange]), sum'⟩

/-- A memory-only table specified by permission amounts at each phase. -/
def BarrierTable.byShares (shares : Nat → ThreadKey → Address → Nat)
    (next : Nat → Nat) : BarrierTable := fun row =>
  row.nextPhase = next row.label ∧
  row.input = OwnedMemory.HasShares (shares row.label row.owner) ∧
  row.output = OwnedMemory.HasShares (shares (next row.label) row.owner)

/-- Redistribution preserves byte values and needs no protocol agreement premise. -/
theorem BarrierTable.byShares_valid
    (conserved : ∀ (block : Fin grid.blockCount) label address,
      ((List.finRange grid.threadsPerBlock).map
        (fun t => shares label ⟨block.val, t.val⟩ address)).sum =
      ((List.finRange grid.threadsPerBlock).map
        (fun t => shares (next label) ⟨block.val, t.val⟩ address)).sum) :
    (byShares shares next).Valid scale grid := by
  intro block label rows incoming frames owned total selected inputs sum framed
  let weights := fun t : Fin grid.threadsPerBlock => shares (next label) ⟨block.val, t.val⟩
  have inputShares : ∀ t, OwnedMemory.HasShares (shares label ⟨block.val, t.val⟩) (incoming t) := by
    intro t
    have h := inputs t
    rw [(selected t).1.2.1, (selected t).2.1, (selected t).2.2] at h
    exact h
  have balanced : ∀ address,
      ((List.finRange grid.threadsPerBlock).map (fun t => weights t address)).sum =
        OwnedCell.amount (owned address) := by
    intro address
    rw [sum.amount]
    simp only [List.map_map, Function.comp_def]
    have same : ((List.finRange grid.threadsPerBlock).map
        (fun t => OwnedCell.amount (incoming t address))) =
      ((List.finRange grid.threadsPerBlock).map (fun t => shares label ⟨block.val, t.val⟩ address)) := by
      apply List.map_inj_left.mpr
      intro t _
      exact inputShares t address
    rw [same, conserved block label address]
  let outgoing := fun t => owned.withShares (weights t)
  have after : OwnedMemory.Sum scale ((List.finRange grid.threadsPerBlock).map outgoing) owned := by
    simpa [outgoing, List.map_map, Function.comp_def] using
      OwnedMemory.sum_withShares ((List.finRange grid.threadsPerBlock).map weights)
        sum.validCells (by simpa [List.map_map, Function.comp_def] using balanced)
  refine ⟨next label, outgoing, ?_, after, framed.repartition sum after⟩
  intro t
  constructor
  · rw [(selected t).1.1, (selected t).2.1]
  · rw [(selected t).1.2.2, (selected t).2.1, (selected t).2.2]
    intro address
    apply OwnedMemory.withShares_amount (inner := weights t)
    intro a
    rw [← balanced a]
    exact List.member_le_sum_nat (List.mem_map.mpr ⟨t, by simp [List.finRange], rfl⟩)

/-- Memory part of collective redistribution: concrete memory is unchanged.
Token updates and continuation derivations belong to the collective soundness proof. -/
theorem BarrierTable.redistribute_memory {table : BarrierTable} {scale : PermissionScale} {grid : Grid}
    (valid : table.Valid scale grid)
    (block : Fin grid.blockCount) (label : Nat)
    (rows : Fin grid.threadsPerBlock → BarrierRow)
    (incoming frames : Fin grid.threadsPerBlock → OwnedMemory)
    (ownedTotal total : OwnedMemory) (heap : Heap)
    (selected : ∀ t, table (rows t) ∧ (rows t).label = label ∧
      (rows t).owner = ⟨block.val, t.val⟩)
    (inputs : ∀ t, (rows t).input (incoming t))
    (owned : OwnedMemory.Sum scale ((List.finRange grid.threadsPerBlock).map incoming) ownedTotal)
    (framed : OwnedMemory.FramedSum scale incoming frames total)
    (concrete : total.Realizes heap) :
    ∃ phase outgoing,
      (∀ t, (rows t).nextPhase = phase ∧ (rows t).output (outgoing t)) ∧
      OwnedMemory.Sum scale ((List.finRange grid.threadsPerBlock).map outgoing) ownedTotal ∧
      OwnedMemory.FramedSum scale outgoing frames total ∧ total.Realizes heap := by
  obtain ⟨phase, outgoing, outputs, conserved, compatible⟩ :=
    valid block label rows incoming frames ownedTotal total selected inputs owned framed
  exact ⟨phase, outgoing, outputs, conserved, compatible, concrete⟩

/-- A table that changes no ownership is collectively valid. -/
def BarrierTable.identity : BarrierTable := fun row =>
  row.nextPhase = row.label ∧ ∀ heap, row.input heap → row.output heap

theorem BarrierTable.identity_valid (scale : PermissionScale) (grid : Grid) :
    identity.Valid scale grid := by
  intro block label rows incoming frames ownedTotal total selected inputs owned framed
  refine ⟨label, incoming, ?_, owned, framed⟩
  intro t
  exact ⟨(selected t).1.1.trans (selected t).2.1, (selected t).1.2 _ (inputs t)⟩

/-- F.3 at the resource level: redistribute memory and update a block's tokens,
retaining each participant's credits and each memory frame. -/
theorem BarrierTable.redistribute_resources {table : BarrierTable} {scale : PermissionScale} {grid : Grid}
    (valid : table.Valid scale grid)
    (block : Fin grid.blockCount) (label : Nat)
    (rows : Fin grid.threadsPerBlock → BarrierRow)
    (incoming frames : Fin grid.threadsPerBlock → OwnedMemory)
    (participants : Fin grid.threadsPerBlock → Resource) (ownedTotal : OwnedMemory) (total : Resource)
    (selected : ∀ t, table (rows t) ∧ (rows t).label = label ∧
      (rows t).owner = ⟨block.val, t.val⟩)
    (inputs : ∀ t, (rows t).input (incoming t))
    (owned : OwnedMemory.Sum scale ((List.finRange grid.threadsPerBlock).map incoming) ownedTotal)
    (framed : ∀ t, OwnedMemory.Join scale (incoming t) (frames t) (participants t).memory)
    (summed : Resource.Sum scale ((List.finRange grid.threadsPerBlock).map participants) total)
    (concrete : total.memory.Realizes heap) :
    ∃ phase outgoing, ∃ (resumed : Fin grid.threadsPerBlock → Resource),
      (∀ t, (rows t).nextPhase = phase ∧ (rows t).output (outgoing t)) ∧
      OwnedMemory.Sum scale ((List.finRange grid.threadsPerBlock).map outgoing) ownedTotal ∧
      (∀ t, OwnedMemory.Join scale (outgoing t) (frames t) (resumed t).memory) ∧
      Resource.Sum scale ((List.finRange grid.threadsPerBlock).map resumed)
        (total.release block.val phase) ∧
      (∀ t, (resumed t).credits = (participants t).credits ∧
        (resumed t).phases = TokenMap.mapBlock block.val (fun _ => phase) (participants t).phases ∧
        (resumed t).sync = TokenMap.mapBlock block.val List.tail (participants t).sync) ∧
      (total.release block.val phase).memory.Realizes heap := by
  have framedSum : OwnedMemory.FramedSum scale incoming frames total.memory :=
    ⟨fun t => (participants t).memory, framed, by simpa [List.map_map, Function.comp_def] using summed.memory⟩
  obtain ⟨phase, outgoing, outputs, conserved, combined, compatible, combinedSum⟩ :=
    valid block label rows incoming frames ownedTotal total.memory selected inputs owned framedSum
  let resumed := fun t => { (participants t).release block.val phase with memory := combined t }
  refine ⟨phase, outgoing, resumed, outputs, conserved, compatible, ?_, ?_, concrete⟩
  · have released : Resource.Sum scale
        ((List.finRange grid.threadsPerBlock).map fun t => (participants t).release block.val phase)
        (total.release block.val phase) := by
      simpa [List.map_map, Function.comp_def] using (summed.release (block := block.val) (nextPhase := phase))
    exact released.replace_memory combinedSum summed.valid.memory
  · intro t
    exact ⟨rfl, rfl, rfl⟩

end CatenaLean
