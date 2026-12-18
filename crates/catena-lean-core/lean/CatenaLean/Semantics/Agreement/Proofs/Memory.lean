import CatenaLean.Semantics.Agreement.Proofs.Local

namespace CatenaLean

private theorem read_write_other {heap updated : Heap} (written : heap.write address byte = some updated)
    (different : other ≠ address) : updated.read other = heap.read other := by
  unfold Heap.write at written
  split at written
  · cases written
    simp [Heap.read, different]
  · cases written

private theorem write_commute {heap left right : Heap}
    (first : heap.write a x = some left) (second : heap.write b y = some right)
    (different : a ≠ b) :
    ∃ joined, left.write b y = some joined ∧ right.write a x = some joined := by
  unfold Heap.write at first second
  split at first
  next aPresent =>
    split at second
    next bPresent =>
      cases first
      cases second
      refine ⟨{heap with value := fun c => if c = a then x else if c = b then y else heap.value c}, ?_, ?_⟩
      · simp only [Heap.write, bPresent, ↓reduceIte, Option.some.injEq, Heap.mk.injEq, true_and]
        funext c
        by_cases ca : c = a <;> by_cases cb : c = b <;> simp_all
      · simp [Heap.write, aPresent]
    next => cases second
  next => cases first

/-- The selected local step either leaves memory unchanged or performs its one
exposed write. Frame traversal does not introduce additional memory effects. -/
theorem LocalStep.heap_effect (step : LocalStep state heap next final) (kernel : state.Kernel) :
    final = heap ∨ ∃ address byte, EnabledAccess state address true ∧
      heap.write address byte = some final := by
  induction step with
  | write located evaluated written => exact .inr ⟨_, _, .write located, written⟩
  | sequenceStep inner ih =>
    rcases ih kernel.1 with same | ⟨address, byte, access, written⟩
    · exact .inl same
    · exact .inr ⟨address, byte, .sequence access, written⟩
  | callStep inner ih =>
    rcases ih kernel with same | ⟨address, byte, access, written⟩
    · exact .inl same
    · exact .inr ⟨address, byte, .callFrame access, written⟩
  | _ => simp_all [ThreadState.Kernel, KernelFragment]

/-- A write to an address not accessed by a local step commutes with that step. -/
theorem LocalStep.after_independent_write
    (step : LocalStep state heap next final) (kernel : state.Kernel)
    (written : heap.write address byte = some changed)
    (independent : ∀ writing, ¬ EnabledAccess state address writing) :
    ∃ joined, LocalStep state changed next joined ∧ final.write address byte = some joined := by
  induction step generalizing changed with
  | @read a value fs x location store env context heap located found =>
    have different : a ≠ address := by
      intro same; subst address
      exact independent false (.read located)
    refine ⟨changed, .read located ?_, written⟩
    rw [read_write_other written different]
    exact found
  | readFault failed =>
    refine ⟨changed, .readFault ?_, written⟩
    rcases failed with absent | ⟨a, located, missing⟩
    · exact .inl absent
    · refine .inr ⟨a, located, ?_⟩
      have different : a ≠ address := by
        intro same; subst address
        exact independent false (.read located)
      rw [read_write_other written different]
      exact missing
  | @write a final fs location value store env context heap v located evaluated updated =>
    have different : a ≠ address := by
      intro same; subst address
      exact independent true (.write located)
    obtain ⟨joined, left, right⟩ := write_commute updated written different
    exact ⟨joined, .write located evaluated right, left⟩
  | @writeFault fs location value store env context heap failed =>
    refine ⟨changed, .writeFault ?_, written⟩
    rintro ⟨a, b, result, located, evaluated, update⟩
    have present : a ∈ heap.domain := by
      unfold Heap.write at update
      split at update
      · simpa only [Heap.write_domain written] using ‹a ∈ changed.domain›
      · cases update
    have old : ∃ result, heap.write a b = some result := by simp [Heap.write, present]
    obtain ⟨result, update⟩ := old
    exact failed ⟨a, b, result, located, evaluated, update⟩
  | sequenceStep inner ih =>
    obtain ⟨joined, step, update⟩ := ih kernel.1 written (fun w h => independent w (.sequence h))
    exact ⟨joined, .sequenceStep step, update⟩
  | callStep inner ih =>
    obtain ⟨joined, step, update⟩ := ih kernel written (fun w h => independent w (.callFrame h))
    exact ⟨joined, .callStep step, update⟩
  | _ =>
    simp only [ThreadState.Kernel, KernelFragment] at kernel
    all_goals try contradiction
    all_goals refine ⟨changed, ?_, written⟩
    all_goals constructor <;> assumption

/-- Independent participants can take their selected steps in either order,
producing identical local controls and the same heap. -/
theorem LocalStep.independent_diamond
    (left : LocalStep l heap ln hl) (right : LocalStep r heap rn hr)
    (lk : l.Kernel) (rk : r.Kernel)
    (lr : ∀ a, EnabledAccess l a true → ∀ writing, ¬ EnabledAccess r a writing)
    (rl : ∀ a, EnabledAccess r a true → ∀ writing, ¬ EnabledAccess l a writing) :
    ∃ joined, LocalStep l hr ln joined ∧ LocalStep r hl rn joined := by
  rcases left.heap_effect lk with leftPure | ⟨a, x, leftAccess, leftWrite⟩
  · subst hl
    rcases right.heap_effect rk with rightPure | ⟨b, y, rightAccess, rightWrite⟩
    · subst hr; exact ⟨heap, left, right⟩
    · obtain ⟨joined, replay, same⟩ := left.after_independent_write lk rightWrite (rl b rightAccess)
      have equal := Option.some.inj (same.symm.trans rightWrite)
      subst joined
      exact ⟨hr, replay, right⟩
  · obtain ⟨joined, replayRight, finalRight⟩ :=
      right.after_independent_write rk leftWrite (lr a leftAccess)
    rcases right.heap_effect rk with rightPure | ⟨b, y, rightAccess, rightWrite⟩
    · subst hr
      have equal := Option.some.inj (finalRight.symm.trans leftWrite)
      subst joined
      exact ⟨hl, left, replayRight⟩
    · have different : a ≠ b := by
        intro same; subst b
        exact lr a leftAccess true rightAccess
      obtain ⟨common, leftThenRight, rightThenLeft⟩ := write_commute leftWrite rightWrite different
      obtain ⟨other, replayLeft, finalLeft⟩ :=
        left.after_independent_write lk rightWrite (rl b rightAccess)
      have leftEqual := Option.some.inj (finalLeft.symm.trans leftThenRight)
      have rightEqual := Option.some.inj (finalRight.symm.trans rightThenLeft)
      subst other
      subst joined
      exact ⟨common, replayLeft, replayRight⟩

end CatenaLean
