import CatenaLean.Logic.Launch

namespace CatenaLean

/-- Fresh cells enter with full permission and no additional work credits. -/
def Resource.allocate (r : Resource) (scale : PermissionScale) (cells : List Address)
    (initial : Address → BitVec 8) : Resource :=
  { r with memory := fun a => if a ∈ cells then some ⟨initial a, scale.denominator⟩ else r.memory a }

def Resource.dispose (r : Resource) (cells : List Address) : Resource :=
  { r with memory := fun a => if a ∈ cells then none else r.memory a }

variable {r owned frame total : Resource} {scale : PermissionScale}
  {cells : List Address} {initial : Address → BitVec 8} {heap : Heap}

theorem Resource.allocate_valid (valid : r.Valid scale) :
    (r.allocate scale cells initial).Valid scale := by
  apply Resource.valid_memory valid
  constructor
  · obtain ⟨support, finite⟩ := valid.memory.1
    refine ⟨cells ++ support, ?_⟩
    intro a present
    by_cases member : a ∈ cells
    · exact List.mem_append_left _ member
    · exact List.mem_append_right _ (finite a (by simpa [allocate, member] using present))
  · intro a cell present
    by_cases member : a ∈ cells
    · simp [allocate, member] at present
      cases present
      exact ⟨scale.positive, Nat.le_refl _⟩
    · exact valid.memory.2 a cell (by simpa [allocate, member] using present)

theorem Resource.dispose_valid (valid : r.Valid scale) :
    (r.dispose cells).Valid scale := by
  apply Resource.valid_memory valid
  constructor
  · obtain ⟨support, finite⟩ := valid.memory.1
    refine ⟨support, ?_⟩
    intro a present
    by_cases member : a ∈ cells
    · simp [dispose, member] at present
    · exact finite a (by simpa [dispose, member] using present)
  · intro a cell present
    by_cases member : a ∈ cells
    · simp [dispose, member] at present
    · exact valid.memory.2 a cell (by simpa [dispose, member] using present)

theorem Resource.allocate_join (joined : Resource.Join scale owned frame total)
    (fresh : ∀ a ∈ cells, total.memory a = none) :
    Resource.Join scale (owned.allocate scale cells initial) frame
      (total.allocate scale cells initial) := by
  refine ⟨allocate_valid joined.leftValid, joined.rightValid,
    allocate_valid joined.combinedValid, ?_, joined.credits, joined.phases, joined.sync⟩
  intro a
  by_cases member : a ∈ cells
  · have h := joined.memory a
    rw [fresh a member] at h
    have absent : frame.memory a = none := by
      generalize heq : owned.memory a = left at h
      generalize heq : frame.memory a = right at h ⊢
      cases h
      rfl
    simp only [allocate, member, ↓reduceIte, absent]
    exact .left ⟨scale.positive, Nat.le_refl _⟩
  · simpa [allocate, member] using joined.memory a

theorem Resource.allocate_realizes (concrete : total.memory.Realizes heap) :
    (total.allocate scale cells initial).memory.Realizes (heap.allocate cells initial) := by
  intro a
  by_cases member : a ∈ cells
  · simp [allocate, Heap.read, Heap.allocate, member]
  · simpa [allocate, Heap.read, Heap.allocate, member] using concrete a

theorem Resource.dispose_join (joined : Resource.Join scale owned frame total)
    (outside : ∀ a ∈ cells, frame.memory a = none) :
    Resource.Join scale (owned.dispose cells) frame (total.dispose cells) := by
  refine ⟨dispose_valid joined.leftValid, joined.rightValid,
    dispose_valid joined.combinedValid, ?_, joined.credits, joined.phases, joined.sync⟩
  intro a
  by_cases member : a ∈ cells
  · simp only [dispose, member, ↓reduceIte, outside a member]
    exact .empty
  · simpa [dispose, member] using joined.memory a

theorem Resource.dispose_realizes (concrete : total.memory.Realizes heap) :
    (total.dispose cells).memory.Realizes (heap.release cells) := by
  intro a
  by_cases member : a ∈ cells
  · simp [dispose, Heap.read, Heap.release, member]
  · simpa [dispose, Heap.read, Heap.release, member] using concrete a

/-- The scope takes ordinary grid steps, then removes its private cells. -/
theorem Total.sharedScope (safe : Total post state heap) :
    Total (fun result final => ∃ before, post result before ∧ final = before.release cells)
      (.sharedScope cells state) heap := by
  induction safe with
  | done held =>
    refine .step ⟨_, _, .sharedDone⟩ ?_
    intro next final step
    cases step with
    | sharedStep step => cases step
    | sharedDone => exact .done ⟨_, held, rfl⟩
  | step progress successors ih =>
    obtain ⟨next, final, step⟩ := progress
    refine .step ⟨_, _, .sharedStep step⟩ ?_
    intro next final step
    cases step with
    | sharedStep step => exact ih _ _ step
    | sharedDone => cases step
    | sharedAbort => cases step

/-- A launch certificate must work for fresh identities and arbitrary initial bytes. -/
def AllocatedLaunch (scale : PermissionScale) (fs : Functions) (env : MemoryEnv)
    (name : Var) (body : Stmt) (declarations : List SharedDecl) (P Q : Assertion) : Prop :=
  declarations ≠ [] ∧ ∀ s owned, P s owned →
    ∃ grid sizes, s name = .grid grid ∧ grid.Bounded ∧
      SharedDecl.evaluate declarations s = some sizes ∧ (sizes.map Prod.fst).Nodup ∧
      ∀ (layout : SharedLayout), layout.Matches sizes →
        (∀ a ∈ layout.cells grid, owned.memory a = none) →
        ∀ initial, Nonempty (KernelCertificate scale fs (layout.memories env)
          grid body s (owned.allocate scale (layout.cells grid) initial)
          (fun final resource => Q final (resource.dispose (layout.cells grid))))

theorem valid_allocatedParallelFor
    (prepare : AllocatedLaunch scale fs env name body declarations P Q) :
    Valid scale fs env ctx P (.parallelFor name body declarations) Q R := by
  intro s owned frame total heap joined concrete pre
  obtain ⟨nonempty, prepare⟩ := prepare
  obtain ⟨grid, sizes, lookup, bounded, sizesEq, unique, certificates⟩ := prepare s owned pre
  obtain ⟨layout, matching, fresh⟩ := SharedLayout.exists_fresh sizes unique heap
  refine .step ⟨_, _, .parallelAllocate lookup bounded nonempty sizesEq matching fresh
    (initial := fun _ => 0)⟩ ?_
  intro next final step
  cases step with
  | parallelLaunch => exact False.elim (nonempty rfl)
  | parallelFault invalid => exact False.elim (invalid ⟨grid, sizes, lookup, bounded, sizesEq⟩)
  | parallelAllocate actual bound ne evaluated matched fresh =>
    rename_i actualSizes actualGrid initial actualLayout
    have same := Value.grid.inj (lookup.symm.trans actual)
    subst actualGrid
    have same := Option.some.inj (sizesEq.symm.trans evaluated)
    subst actualSizes
    have absent : ∀ a ∈ actualLayout.cells grid, total.memory a = none := by
      intro a member
      have h := concrete a
      have outside := SharedLayout.fresh_cells fresh a member
      simp only [Heap.read, outside, ↓reduceIte] at h
      cases found : total.memory a with
      | none => rfl
      | some cell => simp [found] at h
    have parts : ∀ a ∈ actualLayout.cells grid,
        owned.memory a = none ∧ frame.memory a = none := by
      intro a member
      have h := joined.memory a
      rw [absent a member] at h
      generalize owned.memory a = left at h ⊢
      generalize frame.memory a = right at h ⊢
      cases h
      exact ⟨rfl, rfl⟩
    obtain ⟨certificate⟩ := certificates actualLayout matched (fun a h => (parts a h).1) initial
    have safe := certificate.sound (R := fun _ _ => False) bounded
      (Resource.allocate_join joined absent) (Resource.allocate_realizes concrete)
    apply safe.sharedScope.mono
    rintro result final ⟨before, returned, rfl⟩
    obtain ⟨resource, combined, joined', concrete', credits, post⟩ := returned
    refine ⟨resource.dispose (actualLayout.cells grid), combined.dispose (actualLayout.cells grid),
      Resource.dispose_join joined' (fun a h => (parts a h).2),
      Resource.dispose_realizes concrete', credits, ?_⟩
    cases result with
    | normal s => exact post
    | returned values => exact False.elim post

end CatenaLean
