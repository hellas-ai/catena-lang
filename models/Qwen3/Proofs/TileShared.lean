import Qwen3.Proofs.TileLaunch

namespace CatenaLean.Models.Qwen3.Proofs
namespace TileShared
open Stdlib.TiledMatmul
variable {scratch : MemRef}
variable {owned result : Resource} {initial : Address → BitVec 8}

def cells (scratch : MemRef) (grid : Grid) : List Address :=
  (List.range grid.blockCount).flatMap fun block => (List.range 2048).map
    fun index => ⟨.shared, scratch, BitVec.ofNat 64 index, block⟩

set_option maxRecDepth 2048 in
theorem member : a ∈ cells scratch grid ↔
    a.space = .shared ∧ a.memory = scratch ∧ a.blockId < grid.blockCount ∧ a.index.toNat < 2048 := by
  constructor
  · intro h
    obtain ⟨block, hb, hi⟩ := List.mem_flatMap.mp h
    obtain ⟨index, indexBound, rfl⟩ := List.mem_map.mp hi
    have bound := List.mem_range.mp indexBound
    exact ⟨rfl, rfl, List.mem_range.mp hb, by simpa [Nat.mod_eq_of_lt (show index < 2^64 by omega)] using bound⟩
  · rintro ⟨space, name, block, index⟩
    apply List.mem_flatMap.mpr
    refine ⟨a.blockId, List.mem_range.mpr block, ?_⟩
    apply List.mem_map.mpr
    refine ⟨a.index.toNat, List.mem_range.mpr index, ?_⟩
    cases a
    simp_all

theorem shares_total (lanes : grid.threadsPerBlock = 256) (label : Nat) :
    ((gridKeys grid).map fun key => TileMemory.shares scale scratch label key a).sum =
      if a ∈ cells scratch grid then scale.denominator else 0 := by
  rw [gridKeys_sum]
  cases grid with
  | mk blocks threads =>
    dsimp at lanes
    subst threads
    simp only [TileMemory.shares_total (scale := scale) (by decide)]
    by_cases inside : a ∈ cells scratch ⟨blocks, 256⟩
    · obtain ⟨space, name, blockBound, index⟩ := member.mp inside
      let owner : Fin blocks := ⟨a.blockId, blockBound⟩
      have eq (b : Fin blocks) : TileMemory.InShared scratch b.val a ↔ b = owner := by
        simp [TileMemory.InShared, space, name, index, owner, Fin.ext_iff, eq_comm]
      simp only [eq]
      rw [sum_marked _ (List.finRange_nodup _)]
      simp only [List.mem_finRange, inside, ↓reduceIte]
    · have outside (b : Fin blocks) : ¬ TileMemory.InShared scratch b.val a := by
        rintro ⟨space, name, block, index⟩
        apply inside
        exact member.mpr ⟨space, name, by rw [block]; exact b.isLt, index⟩
      simp only [outside, ↓reduceIte, sum_zeros, inside]

/-- Allocate arbitrary shared bytes and conserve all global and shared permissions. -/
theorem balanced (lanes : grid.threadsPerBlock = 256)
    (globalShares : ThreadKey → Address → Nat)
    (globalSum : ∀ a, ((gridKeys grid).map fun key => globalShares key a).sum = OwnedCell.amount (owned.memory a))
    (fresh : ∀ a ∈ cells scratch grid, owned.memory a = none) (label : Nat) :
    ∀ a, ((gridKeys grid).map fun key => globalShares key a + TileMemory.shares scale scratch label key a).sum =
      OwnedCell.amount ((owned.allocate scale (cells scratch grid) initial).memory a) := by
  intro a
  rw [sum_add, globalSum, shares_total lanes label]
  by_cases inside : a ∈ cells scratch grid
  · simp [Resource.allocate, inside, fresh a inside, OwnedCell.amount]
  · simp [Resource.allocate, inside]

theorem dispose (fresh : ∀ a ∈ cells scratch grid, owned.memory a = none)
    (shape : OwnedMemory.HasShares
      (fun a => OwnedCell.amount ((owned.allocate scale (cells scratch grid) initial).memory a)) result.memory) :
    OwnedMemory.HasShares (fun a => OwnedCell.amount (owned.memory a)) (result.dispose (cells scratch grid)).memory := by
  intro a
  by_cases inside : a ∈ cells scratch grid
  · simp [Resource.dispose, inside, fresh a inside, OwnedCell.amount]
  · simpa [Resource.dispose, Resource.allocate, inside] using shape a

theorem matching {layout : SharedLayout} (matched : layout.Matches [("shared", 2048)]) :
    ∃ scratch, layout = ⟨[("shared", scratch, 2048)]⟩ := by
  obtain ⟨regions, unique⟩ := matched
  cases layout with | mk entries =>
    cases entries with
    | nil => cases regions
    | cons first tail =>
      cases first with | mk name pair =>
        cases pair with | mk scratch size =>
          simp only [List.map_cons, List.cons.injEq, Prod.mk.injEq, List.map_eq_nil_iff] at regions
          obtain ⟨⟨rfl, rfl⟩, rfl⟩ := regions
          exact ⟨scratch, rfl⟩

theorem layout_cells : (SharedLayout.mk [("shared", scratch, 2048)]).cells grid = cells scratch grid := by
  simp [SharedLayout.cells, cells]

/-- Connect a shared-memory kernel certificate to the actual allocation scope.
Fresh identities and arbitrary initial shared bytes are quantified by the rule. -/
theorem allocated
    (gridValue : caller "g" = .grid grid) (bounded : grid.Bounded)
    (certify : ∀ scratch, (∀ a ∈ cells scratch grid, owned.memory a = none) → ∀ initial,
      Nonempty (KernelCertificate scale Stdlib.functions (env.bind "shared" (.shared, scratch)) grid body caller
        (owned.allocate scale (cells scratch grid) initial)
        (fun s r => s = caller ∧ r.TokenFree ∧ OwnedMemory.HasShares
          (fun a => OwnedCell.amount ((owned.allocate scale (cells scratch grid) initial).memory a)) r.memory))) :
    CommandDerives scale Stdlib.functions env ctx (fun s r => s = caller ∧ r = owned)
      (.parallelFor "g" body [⟨"shared", lit 2048⟩])
      (fun s r => s = caller ∧ r.TokenFree ∧
        OwnedMemory.HasShares (fun a => OwnedCell.amount (owned.memory a)) r.memory) R := by
  apply CommandDerives.allocatedParallelFor
  refine ⟨by simp, ?_⟩
  rintro s r ⟨rfl, rfl⟩
  refine ⟨grid, [("shared", 2048)], gridValue, bounded, ?_, by simp, ?_⟩
  · simp [SharedDecl.evaluate, lit, AExpr.eval]
  · intro layout matched fresh initial
    obtain ⟨scratch, rfl⟩ := matching matched
    simp only [layout_cells] at fresh ⊢
    obtain ⟨checked⟩ := certify scratch fresh initial
    change Nonempty (KernelCertificate scale Stdlib.functions (env.bind "shared" (.shared, scratch)) grid body s
      (r.allocate scale (cells scratch grid) initial) _)
    refine ⟨{ checked with collect := ?_ }⟩
    intro blocks total layout summed finished
    obtain ⟨stateEq, free, shape⟩ := checked.collect blocks total layout summed finished
    exact ⟨stateEq, free, dispose fresh shape⟩

end TileShared
end CatenaLean.Models.Qwen3.Proofs
