import CatenaLean.Language.Syntax

namespace CatenaLean

/-- Evaluated sizes, before any thread starts. -/
def SharedDecl.evaluate (declarations : List SharedDecl) (store : State) :
    Option (List (MemRef × Nat)) := do
  if !(declarations.map (fun d => d.name)).Nodup then none else
    declarations.mapM fun declaration => do
      let .u64 size ← declaration.size.eval store none | none
      pure (declaration.name, size.toNat)

/-- A launch chooses fresh identities for its block-local regions. -/
structure SharedLayout where
  regions : List (MemRef × MemRef × Nat)
  deriving Repr, DecidableEq

/-- Assign a common fresh prefix to the region names of a launch. -/
def SharedLayout.named (sizes : List (MemRef × Nat)) (stem : String) : SharedLayout :=
  ⟨sizes.map fun (name, size) => (name, ⟨stem ++ name.name⟩, size)⟩

def SharedLayout.Matches (layout : SharedLayout) (sizes : List (MemRef × Nat)) : Prop :=
  layout.regions.map (fun (name, _, size) => (name, size)) = sizes ∧
  (layout.regions.map (fun (_, memory, _) => memory)).Nodup

def SharedLayout.memories (layout : SharedLayout) (env : MemoryEnv) : MemoryEnv :=
  layout.regions.foldr (fun (name, memory, _) env => env.bind name (.shared, memory)) env

def SharedLayout.cells (layout : SharedLayout) (grid : Grid) : List Address :=
  layout.regions.flatMap fun (_, memory, size) =>
    (List.range grid.blockCount).flatMap fun block =>
      (List.range size).map fun index => ⟨.shared, memory, BitVec.ofNat 64 index, block⟩

def SharedLayout.Fresh (layout : SharedLayout) (heap : Heap) : Prop :=
  ∀ region ∈ layout.regions, ∀ address ∈ heap.domain,
    address.space = .shared → address.memory ≠ region.2.1

theorem SharedLayout.fresh_cells {layout : SharedLayout} (fresh : layout.Fresh heap) :
    ∀ address ∈ layout.cells grid, address ∉ heap.domain := by
  intro address member old
  obtain ⟨region, regionMember, member⟩ := List.mem_flatMap.mp member
  obtain ⟨block, _, member⟩ := List.mem_flatMap.mp member
  obtain ⟨index, _, rfl⟩ := List.mem_map.mp member
  exact fresh region regionMember _ old rfl rfl

/-- Initial bytes are arbitrary; allocation promises no initialization value. -/
def Heap.allocate (heap : Heap) (cells : List Address) (initial : Address → BitVec 8) : Heap :=
  ⟨cells ++ heap.domain, fun address => if address ∈ cells then initial address else heap.value address⟩

/-- Remove only this launch's cells, preserving writes to the caller's memory. -/
def Heap.release (heap : Heap) (cells : List Address) : Heap :=
  { heap with domain := heap.domain.filter (fun address => address ∉ cells) }

private def memoryNames (addresses : List Address) : String :=
  addresses.foldr (fun a rest => a.memory.name ++ rest) ""

private theorem memoryNames_length (member : a ∈ addresses) :
    a.memory.name.length ≤ (memoryNames addresses).length := by
  induction addresses with
  | nil => cases member
  | cons first rest ih =>
    simp only [List.mem_cons] at member
    simp only [memoryNames, List.foldr_cons, String.length_append]
    rcases member with rfl | member
    · omega
    · have h := ih member; unfold memoryNames at h; omega

private theorem stem_injective (stem : String) {a b : MemRef}
    (equal : (⟨stem ++ a.name⟩ : MemRef) = ⟨stem ++ b.name⟩) : a = b := by
  cases a with | mk a =>
    cases b with | mk b =>
      congr 1
      exact (String.append_right_inj stem).mp (congrArg MemRef.name equal)

private theorem stem_nodup (stem : String) (names : List MemRef)
    (unique : names.Nodup) :
    (names.map (fun name => (⟨stem ++ name.name⟩ : MemRef))).Nodup := by
  induction names with
  | nil => simp
  | cons name rest ih =>
    simp only [List.nodup_cons] at unique
    simp only [List.map_cons, List.nodup_cons]
    refine ⟨?_, ih unique.2⟩
    intro member
    obtain ⟨other, member, equal⟩ := List.mem_map.mp member
    exact unique.1 ((stem_injective stem equal) ▸ member)

theorem SharedLayout.named_matches (sizes : List (MemRef × Nat)) (stem : String)
    (unique : (sizes.map Prod.fst).Nodup) : (SharedLayout.named sizes stem).Matches sizes := by
  refine ⟨?_, ?_⟩
  · simp [SharedLayout.named, Function.comp_def]
  · simpa [SharedLayout.named, List.map_map, Function.comp_def] using
      stem_nodup stem (sizes.map Prod.fst) unique

/-- Fresh names always exist, even when the caller retains other shared regions. -/
theorem SharedLayout.exists_fresh (sizes : List (MemRef × Nat))
    (unique : (sizes.map Prod.fst).Nodup) (heap : Heap) :
    ∃ layout : SharedLayout, layout.Matches sizes ∧ layout.Fresh heap := by
  let stem := "_" ++ memoryNames heap.domain
  let layout := SharedLayout.named sizes stem
  refine ⟨layout, SharedLayout.named_matches sizes stem unique, ?_⟩
  · intro region member address old _ equal
    obtain ⟨pair, _, rfl⟩ := List.mem_map.mp member
    have bound := memoryNames_length old
    rw [equal] at bound
    change (stem ++ pair.1.name).length ≤ (memoryNames heap.domain).length at bound
    simp only [stem, String.length_append] at bound
    have one : "_".length = 1 := rfl
    omega

variable {heap : Heap} {cells : List Address} {address : Address}
  {initial : Address → BitVec 8}

@[simp] theorem Heap.read_allocate_old (fresh : ∀ a ∈ cells, a ∉ heap.domain)
    (member : address ∈ heap.domain) :
    (heap.allocate cells initial).read address = heap.read address := by
  have outside : address ∉ cells := fun h => fresh address h member
  simp [Heap.read, Heap.allocate, member, outside]

@[simp] theorem Heap.read_allocate_new (member : address ∈ cells) :
    (heap.allocate cells initial).read address = some (initial address) := by
  simp [Heap.read, Heap.allocate, member]

@[simp] theorem Heap.read_release_removed (member : address ∈ cells) :
    (heap.release cells).read address = none := by
  simp [Heap.read, Heap.release, member]

@[simp] theorem Heap.read_release_other (outside : address ∉ cells) :
    (heap.release cells).read address = heap.read address := by
  simp [Heap.read, Heap.release, outside]

end CatenaLean
