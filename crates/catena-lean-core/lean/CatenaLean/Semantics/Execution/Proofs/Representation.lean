import CatenaLean.Semantics.Execution.State
namespace CatenaLean.Execution

@[simp] theorem storeState_put (s : Store) (x : Var) (v : Value) :
    storeState (put s x v) = (storeState s).update x v := by
  funext y
  by_cases same : x = y
  · subst y; simp [storeState, put, State.update]
  · have xy : (x == y) = false := beq_eq_false_iff_ne.mpr same
    have pred : (fun a : String × Value => decide ((a.1 != x) = true ∧ (a.1 == y) = true)) =
        (fun a => a.1 == y) := by
      funext a
      apply Bool.eq_iff_iff.mpr
      simp only [decide_eq_true_eq, bne_iff_ne, beq_iff_eq]
      constructor
      · exact And.right
      · intro h
        exact ⟨by intro eq; exact same (eq.symm.trans h), h⟩
    simp only [storeState, put, List.find?_cons, xy, List.find?_filter, pred,
      State.update, ite_eq_right (Ne.symm same)]

@[simp] theorem storeState_bindValues (s : Store) (xs : List Var) (vs : List Value) :
    storeState (bindValues s xs vs) = (storeState s).bind xs vs := by
  induction xs generalizing s vs with
  | nil => simp [bindValues, State.bind]
  | cons x xs ih =>
    cases vs with
    | nil => simp [bindValues, State.bind]
    | cons v vs =>
      change storeState (bindValues (if v.localValue.isSome then put s x v else s) xs vs) = _
      rw [ih]
      cases v <;> simp [State.bind, Value.localValue, storeState_put]

/-- Concrete cells represent only allocated bytes; values outside the domain are
unobservable and need not equal the abstract heap's retained values. -/
def RepresentsHeap (cells : Cells) (heap : Heap) : Prop :=
  ∀ a, read cells a = heap.read a

@[simp] theorem read_isSome (cells : Cells) (a : Address) :
    (read cells a).isSome = decide (a ∈ cells.map Prod.fst) := by
  apply Bool.eq_iff_iff.mpr
  simp [read, List.isSome_find?, List.any_eq_true, List.mem_map]

@[simp] theorem read_ofCells (cells : Cells) (a : Address) :
    (Heap.ofCells cells).read a = read cells a := by
  have found := read_isSome cells a
  unfold Heap.read Heap.ofCells
  change (if a ∈ cells.map Prod.fst then some ((read cells a).getD 0) else none) = _
  cases hr : read cells a <;> simp_all

theorem represents_ofCells (cells : Cells) : RepresentsHeap cells (Heap.ofCells cells) :=
  fun a => (read_ofCells cells a).symm

theorem RepresentsHeap.domain (represented : RepresentsHeap cells heap) (a : Address) :
    a ∈ cells.map Prod.fst ↔ a ∈ heap.domain := by
  have same := congrArg Option.isSome (represented a)
  have abstractDomain : (heap.read a).isSome = decide (a ∈ heap.domain) := by
    by_cases h : a ∈ heap.domain <;> simp [Heap.read, h]
  rw [read_isSome, abstractDomain] at same
  simpa using Bool.eq_iff_iff.mp same

private theorem read_update (cells : Cells) (a b : Address) (v : BitVec 8) :
    read (cells.map fun (k,w) => (k, if a == k then v else w)) b =
      (read cells b).map (fun w => if a == b then v else w) := by
  unfold read
  rw [List.find?_map]
  simp only [Function.comp_def, Option.map_map]
  cases hf : cells.find? (fun cell => cell.1 == b) with
  | none => simp
  | some pair =>
    have hb := List.find?_some hf
    obtain ⟨k,w⟩ := pair
    have eq : k = b := by simpa using hb
    subst k
    simp

theorem write_represents (represented : RepresentsHeap cells heap)
    (written : write cells a v = some next) :
    ∃ final, heap.write a v = some final ∧ RepresentsHeap next final := by
  unfold write at written
  split at written
  next found =>
    cases written
    have allocated : a ∈ heap.domain := by
      apply (represented.domain a).mp
      simpa [List.any_eq_true, List.mem_map] using found
    refine ⟨⟨heap.domain, fun b => if b = a then v else heap.value b⟩, ?_, ?_⟩
    · simp [Heap.write, allocated]
    intro b
    rw [read_update, represented]
    by_cases same : b = a
    · subst b; simp [Heap.read, allocated]
    · simp [Heap.read, same, Ne.symm same]
  next missing => cases written

theorem write_missing (represented : RepresentsHeap cells heap)
    (missing : write cells address value = none) : heap.write address value = none := by
  have absent : address ∉ heap.domain := by
    intro member
    have concrete := (represented.domain address).mpr member
    have found : cells.any (·.1 == address) = true := by
      simpa [List.any_eq_true, List.mem_map] using concrete
    simp [write, found] at missing
  simp [Heap.write, absent]

@[simp] theorem read_allocate (cells : Cells) (fresh : List Address) (a : Address) :
    read (allocate cells fresh) a = if a ∈ fresh then some 0 else read cells a := by
  induction fresh with
  | nil => simp [allocate]
  | cons b rest ih =>
    by_cases same : b = a
    · subst b; simp [allocate, read]
    · have ba : (b == a) = false := beq_eq_false_iff_ne.mpr same
      simp only [allocate, List.map_cons, List.cons_append, read, List.find?_cons, ba] at *
      simpa [same, Ne.symm same] using ih

theorem allocate_represents (represented : RepresentsHeap cells heap) (fresh : List Address) :
    RepresentsHeap (allocate cells fresh) (heap.allocate fresh (fun _ => 0)) := by
  intro a
  rw [read_allocate, represented]
  by_cases member : a ∈ fresh <;> simp [Heap.allocate, Heap.read, member]

@[simp] theorem read_release (cells : Cells) (removed : List Address) (a : Address) :
    read (release cells removed) a = if a ∈ removed then none else read cells a := by
  unfold read release
  rw [List.find?_filter]
  by_cases member : a ∈ removed
  · have pred : (fun x : Address × BitVec 8 =>
        decide ((!removed.contains x.1) = true ∧ (x.1 == a) = true)) = fun _ => false := by
      funext x
      apply Bool.eq_iff_iff.mpr
      simp only [decide_eq_true_eq, Bool.not_eq_true', List.contains_eq_mem, beq_iff_eq,
        Bool.false_eq_true, iff_false, not_and]
      intro missing same
      subst a
      simp [member] at missing
    rw [pred]
    simp [member]
  · have pred : (fun x : Address × BitVec 8 =>
        decide ((!removed.contains x.1) = true ∧ (x.1 == a) = true)) = fun x => x.1 == a := by
      funext x
      apply Bool.eq_iff_iff.mpr
      simp only [decide_eq_true_eq, Bool.not_eq_true', List.contains_eq_mem, beq_iff_eq]
      constructor
      · exact And.right
      · intro same
        subst a
        simp [member]
    rw [pred]
    simp [member]

theorem release_represents (represented : RepresentsHeap cells heap) (removed : List Address) :
    RepresentsHeap (release cells removed) (heap.release removed) := by
  intro a
  rw [read_release, represented]
  by_cases member : a ∈ removed <;> simp [Heap.release, Heap.read, member]

@[simp] theorem store_ofArguments (parameters : List Parameter) (values : List Value) :
    storeState (Local.ofArguments parameters values).store =
      State.bind (fun _ => 0) (parameters.map Parameter.name) values := by
  exact storeState_bindValues [] (parameters.map Parameter.name) values

@[simp] theorem memories_ofArguments (parameters : List Parameter) (values : List Value) :
    memoryEnv (Local.ofArguments parameters values) = MemoryEnv.bindArgs parameters values := by
  induction parameters generalizing values with
  | nil => rfl
  | cons p ps ih =>
    cases values with
    | nil => rfl
    | cons v vs =>
      funext name
      have tail := congrFun (ih vs) name
      cases binding : v.memoryBinding with
      | none => simpa [Local.ofArguments, memoryEnv, MemoryEnv.bindArgs, binding] using tail
      | some pair =>
        obtain ⟨space, target⟩ := pair
        by_cases same : (⟨p.name⟩ : MemRef) = name
        · subst name
          simp [Local.ofArguments, memoryEnv, MemoryEnv.bindArgs, MemoryEnv.bind, binding]
        · have different : ((⟨p.name⟩ : MemRef) == name) = false := beq_eq_false_iff_ne.mpr same
          simpa [Local.ofArguments, memoryEnv, MemoryEnv.bindArgs, MemoryEnv.bind,
            binding, different, Ne.symm same] using tail

/-- The concrete shared bindings implement the abstract layout's environment
extension, including shadowing of caller bindings. -/
theorem layout_memories (layout : SharedLayout) (caller : Local) :
    memoryEnv {caller with memories := (layout.regions.map (fun (n, m, _) => (n, .shared, m)) ++ caller.memories)} =
      layout.memories (memoryEnv caller) := by
  obtain ⟨regions⟩ := layout
  induction regions with
  | nil => rfl
  | cons region rest ih =>
    obtain ⟨name, target, size⟩ := region
    funext query
    have tail := congrFun ih query
    by_cases same : name = query
    · subst query
      simp [memoryEnv, SharedLayout.memories, MemoryEnv.bind]
    · have different : (name == query) = false := beq_eq_false_iff_ne.mpr same
      simpa [memoryEnv, SharedLayout.memories, MemoryEnv.bind, different, Ne.symm same] using tail

/-- Evaluating region sizes preserves the DSL names and their uniqueness. -/
theorem evaluated_sizes (evaluated : SharedDecl.evaluate declarations store = some sizes) :
    sizes.map Prod.fst = declarations.map SharedDecl.name ∧ (sizes.map Prod.fst).Nodup := by
  let compute : SharedDecl → Option (MemRef × Nat) := fun declaration => do
    let .u64 size ← declaration.size.eval store none | none
    pure (declaration.name, size.toNat)
  have names : ∀ (declarations : List SharedDecl) (sizes : List (MemRef × Nat)),
      declarations.mapM compute = some sizes →
      sizes.map Prod.fst = declarations.map SharedDecl.name := by
    intro declarations
    induction declarations with
    | nil =>
      intro sizes h
      simp at h
      subst sizes
      rfl
    | cons declaration rest ih =>
      intro sizes h
      cases value : declaration.size.eval store none with
      | none => simp [List.mapM_cons, compute, value] at h
      | some v =>
        cases v <;> try { simp [List.mapM_cons, compute, value] at h }
        case u64 size =>
          have head : compute declaration = some (declaration.name, size.toNat) := by simp [compute, value]
          cases tail : rest.mapM compute with
          | none => simp [List.mapM_cons, head, tail] at h
          | some results =>
            simp only [List.mapM_cons, head, tail, bind, Option.bind, pure, Pure.pure] at h
            cases h
            simpa using congrArg (List.cons declaration.name) (ih _ tail)
  by_cases unique : (declarations.map SharedDecl.name).Nodup
  · simp only [SharedDecl.evaluate, unique, decide_true, Bool.not_true, Bool.false_eq_true, ite_false] at evaluated
    have raw : declarations.mapM compute = some sizes := by
      rw [← evaluated]
      congr 1
    have same := names _ _ raw
    exact ⟨same, same.symm ▸ unique⟩
  · simp [SharedDecl.evaluate, unique] at evaluated

private theorem joined_length (member : name ∈ names) : name.length ≤ (String.join names).length := by
  induction names with
  | nil => cases member
  | cons first rest ih =>
    rw [String.join_cons, String.length_append]
    rcases List.mem_cons.mp member with rfl | member
    · omega
    · have bound := ih member; omega

/-- The deterministic allocator's names are fresh for every represented heap;
no assumption about the concrete cell order is needed. -/
theorem allocation_names_fresh (represented : RepresentsHeap cells heap)
    (sizes : List (MemRef × Nat)) :
    (SharedLayout.named sizes ("_" ++ String.join ((sharedNames cells).mergeSort (· ≤ ·)))).Fresh heap := by
  intro region member address old shared same
  obtain ⟨pair, _, rfl⟩ := List.mem_map.mp member
  have concrete := (represented.domain address).mpr old
  obtain ⟨cell, member, equal⟩ := List.mem_map.mp concrete
  have named : address.memory.name ∈ sharedNames cells := by
    simp only [sharedNames, List.mem_eraseDups, List.mem_filterMap]
    refine ⟨cell, member, ?_⟩
    simp [equal, shared]
  have sorted : address.memory.name ∈ (sharedNames cells).mergeSort (· ≤ ·) := by
    simpa using named
  have bound := joined_length sorted
  rw [same] at bound
  simp only [String.length_append] at bound
  have one : "_".length = 1 := rfl
  omega

end CatenaLean.Execution
