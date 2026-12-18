import Qwen3.Proofs.ABI
import CatenaLean.Logic.Memory

namespace CatenaLean.Models.Qwen3.Proofs
namespace Ownership

/-- Read-only cells are shared; a writable cell has exactly one participant.
The map is per byte, so disjoint tensor regions in one workspace allocation can
have different permissions within the same launch. -/
def share (scale : PermissionScale) (count : Nat) (writer : Option (Fin count))
    (tid : Fin count) : Nat :=
  match writer with
  | some owner => if tid = owner then scale.denominator else 0
  | none => (if tid.val = 0 then scale.denominator - count else 0) + 1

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

private theorem sum_add_one (keys : List α) (f : α → Nat) :
    (keys.map (fun t => f t + 1)).sum = (keys.map f).sum + keys.length := by
  induction keys with
  | nil => rfl
  | cons first rest ih => simp [ih]; omega

theorem share_total (positive : 0 < count) (bounded : count ≤ scale.denominator)
    (writer : Option (Fin count)) :
    ((List.finRange count).map (share scale count writer)).sum = scale.denominator := by
  cases writer with
  | some owner =>
    change ((List.finRange count).map (fun tid => if tid = owner then scale.denominator else 0)).sum = _
    rw [sum_marked _ (List.finRange_nodup _)]
    simp only [List.mem_finRange, ↓reduceIte]
  | none =>
    let first : Fin count := ⟨0, positive⟩
    have eq (tid : Fin count) : tid.val = 0 ↔ tid = first :=
      ⟨fun h => Fin.ext h, fun h => congrArg Fin.val h⟩
    change ((List.finRange count).map (fun tid => (if tid.val = 0 then scale.denominator - count else 0) + 1)).sum = _
    simp only [eq]
    rw [sum_add_one, sum_marked _ (List.finRange_nodup _)]
    simp only [List.mem_finRange, ↓reduceIte, List.length_finRange]
    omega

/-- Split full input permissions without assuming anything about byte values. -/
def weights (scale : PermissionScale) (cells : List Address)
    (writers : Address → Option (Fin count)) (tid : Fin count) (a : Address) : Nat :=
  if a ∈ cells then share scale count (writers a) tid else 0

theorem weights_total (positive : 0 < count) (bounded : count ≤ scale.denominator) :
    ((List.finRange count).map (fun tid => weights scale cells writers tid a)).sum =
      if a ∈ cells then scale.denominator else 0 := by
  by_cases member : a ∈ cells
  · simp only [weights, member, ↓reduceIte]
    exact share_total positive bounded _
  · simp only [weights, member, ↓reduceIte]
    have h : ∀ keys : List (Fin count), (keys.map (fun _ => (0 : Nat))).sum = 0 := by
      intro keys; induction keys <;> simp_all
    exact h _

theorem partition (positive : 0 < count) (bounded : count ≤ scale.denominator)
    (cells : List Address) (bytes : Address → BitVec 8)
    (writers : Address → Option (Fin count)) :
    let memory := (Resource.empty.allocate scale cells bytes).memory
    OwnedMemory.Sum scale ((List.finRange count).map fun tid =>
      memory.withShares (weights scale cells writers tid)) memory := by
  dsimp only
  have valid := (Resource.allocate_valid (Resource.empty_valid scale) (cells := cells) (initial := bytes)).memory
  have total := OwnedMemory.sum_withShares
    ((List.finRange count).map (weights scale cells writers)) valid.2 (by
      intro a
      simp only [List.map_map, Function.comp_def]
      rw [weights_total positive bounded]
      by_cases member : a ∈ cells <;>
        simp [Resource.allocate, member, Resource.empty, OwnedMemory.empty, OwnedCell.amount])
  simpa only [List.map_map, Function.comp_def] using total

theorem readable (member : a ∈ cells) (readOnly : writers a = none) :
    0 < weights scale cells writers tid a := by
  simp only [weights, member, ↓reduceIte, readOnly, share]
  split <;> omega

theorem writable (member : a ∈ cells) (owner : writers a = some tid) :
    weights scale cells writers tid a = scale.denominator := by
  simp [weights, member, owner, share]

/-- Two distinct participants cannot both have write ownership of the same byte. -/
theorem exclusive (different : left ≠ right) (owner : writers a = some left) :
    weights scale cells writers right a = 0 := by
  by_cases member : a ∈ cells <;> simp [weights, member, owner, share, Ne.symm different]

/-- Fully reassemble the ABI allocations after a kernel, allowing output values
 to change while requiring every participant to return its original shares. -/
theorem collect (positive : 0 < count) (bounded : count ≤ scale.denominator)
    (parts : Fin count → OwnedMemory)
    (shapes : ∀ tid, OwnedMemory.HasShares (weights scale cells writers tid) (parts tid))
    (summed : OwnedMemory.Sum scale ((List.finRange count).map parts) total)
    (member : a ∈ cells) :
    ∃ byte, total a = some ⟨byte, scale.denominator⟩ := by
  have amount := summed.amount a
  simp only [List.map_map, Function.comp_def] at amount
  have eq : ((List.finRange count).map fun tid => OwnedCell.amount (parts tid a)).sum =
      ((List.finRange count).map fun tid => weights scale cells writers tid a).sum := by
    congr 1
    apply List.map_inj_left.mpr
    intro tid _
    exact shapes tid a
  rw [eq, weights_total positive bounded, ite_eq_left member] at amount
  cases found : total a with
  | none => simp [found, OwnedCell.amount] at amount; exact (Nat.ne_of_gt scale.positive amount.symm).elim
  | some cell =>
    have same : cell.share = scale.denominator := by simpa [found, OwnedCell.amount] using amount
    exact ⟨cell.value, by cases cell; simp_all⟩

end Ownership
end CatenaLean.Models.Qwen3.Proofs
