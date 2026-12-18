import CatenaLean.Semantics.Agreement.Proofs.Memory

namespace CatenaLean

private theorem split_index {xs : List α} (atIndex : xs[index]? = some value) :
    ∃ before after, xs = before ++ value :: after ∧
      ∀ replacement, xs.set index replacement = before ++ replacement :: after := by
  induction xs generalizing index with
  | nil => simp at atIndex
  | cons x xs ih =>
    cases index with
    | zero =>
      simp only [List.getElem?_cons_zero, Option.some.injEq] at atIndex
      subst value
      exact ⟨[], xs, rfl, fun _ => rfl⟩
    | succ index =>
      obtain ⟨before, after, same, update⟩ := ih atIndex
      refine ⟨x :: before, after, by simp [same], ?_⟩
      intro replacement
      simp [List.set, update]

private theorem race_prefix (race : Races (.parallel [threads] caller)) :
    Races (.parallel [head :: threads] caller) := by
  cases race with
  | conflict shape write access =>
    apply Races.conflict (before := head :: _) (write := write) (access := access)
    simpa using congrArg (List.cons head) shape
  | conflictReverse shape access write =>
    apply Races.conflictReverse (before := head :: _) (write := write) (access := access)
    simpa using congrArg (List.cons head) shape
  | nested member inner => exact .nested (by simpa using List.mem_cons_of_mem head member) inner

private theorem independent_at {i j : Nat} (left : threads[i]? = some l) (right : threads[j]? = some r)
    (different : i ≠ j) (safe : ¬ Races (.parallel [threads] caller)) :
    ∀ a, EnabledAccess l a true → ∀ writing, ¬ EnabledAccess r a writing := by
  induction threads generalizing i j with
  | nil => simp at left
  | cons head tail ih =>
    cases i with
    | zero =>
      cases j with
      | zero => exact False.elim (different rfl)
      | succ j =>
        simp only [List.getElem?_cons_zero, Option.some.injEq] at left
        subst l
        change tail[j]? = some r at right
        obtain ⟨before, after, shape, _⟩ := split_index right
        intro a write writing access
        apply safe
        exact .conflict (before := []) (between := before) (after := after) (by simp [shape]) write access
    | succ i =>
      cases j with
      | zero =>
        simp only [List.getElem?_cons_zero, Option.some.injEq] at right
        subst r
        change tail[i]? = some l at left
        obtain ⟨before, after, shape, _⟩ := split_index left
        intro a write writing access
        exact safe (.conflictReverse (before := []) (between := before) (after := after)
          (by simp [shape]) access write)
      | succ j =>
        exact ih left right (by omega) (fun race => safe (race_prefix race))

private theorem parallel_index (selected : threads[index]? = some active)
    (step : LocalStep active heap next final) :
    LocalStep (.parallel [threads] caller) heap (.parallel [threads.set index next] caller) final := by
  obtain ⟨before, after, original, update⟩ := split_index selected
  rw [update, original]
  simpa using LocalStep.parallelThread [] [] before after step

/-- The diamond for two participant choices follows from local determinism or
from race freedom and commuting independent memory accesses. -/
theorem parallel_participant_diamond
    (leftAt : threads[i]? = some l) (rightAt : threads[j]? = some r)
    (left : LocalStep l heap ln hl) (right : LocalStep r heap rn hr)
    (kernel : ∀ t ∈ threads, t.Kernel) (standard : ∀ t ∈ threads, t.Standard)
    (safe : ¬ Races (.parallel [threads] caller)) :
    ∃ joined final,
      LocalSteps (.parallel [threads.set i ln] caller) hl joined final ∧
      LocalSteps (.parallel [threads.set j rn] caller) hr joined final := by
  have lm := List.mem_of_getElem? leftAt
  have rm := List.mem_of_getElem? rightAt
  by_cases same : i = j
  · subst j
    have equal := Option.some.inj (leftAt.symm.trans rightAt)
    subst r
    obtain ⟨rfl,rfl⟩ := left.kernel_deterministic right (kernel l lm) (standard l lm)
    exact ⟨_, _, ⟨0,.refl⟩, ⟨0,.refl⟩⟩
  · obtain ⟨joined, replayLeft, replayRight⟩ := left.independent_diamond right (kernel l lm) (kernel r rm)
      (independent_at leftAt rightAt same safe) (independent_at rightAt leftAt (Ne.symm same) safe)
    have leftAfter : (threads.set j rn)[i]? = some l := by
      rw [List.getElem?_set_ne (Ne.symm same)]
      exact leftAt
    have rightAfter : (threads.set i ln)[j]? = some r := by
      rw [List.getElem?_set_ne same]
      exact rightAt
    refine ⟨.parallel [(threads.set i ln).set j rn] caller, joined,
      ⟨1, .cons (parallel_index rightAfter replayRight) .refl⟩, ⟨1, ?_⟩⟩
    rw [List.set_comm ln rn same]
    exact .cons (parallel_index leftAfter replayLeft) .refl

private theorem offers_unique (left : Offers state l ln) (right : Offers state r rn) :
    l = r ∧ ln = rn := by
  induction left generalizing r rn with
  | barrier => cases right; exact ⟨rfl,rfl⟩
  | sequence inner ih =>
    cases right with
    | sequence other => obtain ⟨rfl,rfl⟩ := ih other; exact ⟨rfl,rfl⟩
  | call inner ih =>
    cases right with
    | call other => obtain ⟨rfl,rfl⟩ := ih other; exact ⟨rfl,rfl⟩

private theorem all_offers_unique (left : AllOffer l threads ln) (right : AllOffer r threads rn) :
    ln = rn := by
  induction left generalizing rn with
  | nil => cases right; rfl
  | cons head tail ih =>
    cases right with
    | cons other rest =>
      have same := (offers_unique head other).2
      simp [same, ih rest]

private theorem all_offer_at {index : Nat} (offers : AllOffer label threads nexts)
    (selected : threads[index]? = some active) : ∃ next, Offers active label next := by
  induction offers generalizing index with
  | nil => simp at selected
  | cons head tail ih =>
    cases index with
    | zero => simp only [List.getElem?_cons_zero, Option.some.injEq] at selected; subst active; exact ⟨_,head⟩
    | succ index => exact ih selected

private theorem singleton_split {x part : α} {before after : List α}
    (equal : [x] = before ++ part :: after) : before = [] ∧ after = [] ∧ x = part := by
  have lengths := congrArg List.length equal
  simp only [List.length_cons, List.length_nil, List.length_append] at lengths
  have b : before = [] := List.eq_nil_of_length_eq_zero (by omega)
  have a : after = [] := List.eq_nil_of_length_eq_zero (by omega)
  subst before
  subst after
  exact ⟨rfl,rfl,List.cons.inj equal |>.1⟩

private theorem parallel_cases
    (step : LocalStep (.parallel [threads] caller) heap next final)
    (noAbort : ThreadState.abort ∉ threads) :
    (∃ i active resumed, threads[i]? = some active ∧ LocalStep active heap resumed final ∧
      next = .parallel [threads.set i resumed] caller) ∨
    (∃ label resumed, AllOffer label threads resumed ∧ resumed ≠ [] ∧
      next = .parallel [resumed] caller ∧ final = heap) ∨
    (∃ results : List Outcome, threads = results.map ThreadState.done ∧
      next = .done (.normal caller) ∧ final = heap) := by
  generalize source : ThreadState.parallel [threads] caller = state at step
  cases step <;> try contradiction
  case parallelThread before after left right inner =>
    obtain ⟨shape, sameCaller⟩ := ThreadState.parallel.inj source
    obtain ⟨rfl,rfl,same⟩ := singleton_split shape
    subst threads
    subst caller
    refine .inl ⟨left.length, _, _, ?_, inner, ?_⟩
    · simp [List.getElem?_append_right]
    · simp [List.set_append_right]
  case parallelRelease before after offered nonempty nextNonempty =>
    obtain ⟨shape, sameCaller⟩ := ThreadState.parallel.inj source
    obtain ⟨rfl,rfl,same⟩ := singleton_split shape
    subst threads
    subst caller
    exact .inr (.inl ⟨_, _, offered, nextNonempty, rfl, rfl⟩)
  case parallelAbort before after left right =>
    obtain ⟨shape, _⟩ := ThreadState.parallel.inj source
    obtain ⟨rfl,rfl,same⟩ := singleton_split shape
    simp [same] at noAbort
  case parallelDone results =>
    obtain ⟨shape, sameCaller⟩ := ThreadState.parallel.inj source
    cases results with
    | nil => simp at shape
    | cons outcomes rest =>
      cases rest with
      | cons _ _ => simp at shape
      | nil =>
        simp only [List.map_cons, List.map_nil, List.cons.injEq, and_true] at shape
        subst caller
        exact .inr (.inr ⟨outcomes, shape, rfl,rfl⟩)

/-- Local confluence of one fixed block, including external calls and collective
barrier release, directly in the authoritative interleaving semantics. -/
theorem parallel_block_confluent
    (left : LocalStep (.parallel [threads] caller) heap l hl)
    (right : LocalStep (.parallel [threads] caller) heap r hr)
    (kernel : ∀ t ∈ threads, t.Kernel) (standard : ∀ t ∈ threads, t.Standard)
    (safe : ¬ Races (.parallel [threads] caller)) (noAbort : ThreadState.abort ∉ threads) :
    ∃ joined final, LocalSteps l hl joined final ∧ LocalSteps r hr joined final := by
  rcases parallel_cases left noAbort with
    ⟨i, active, resumed, selected, step, rfl⟩ | ⟨label, resumed, offered, nonempty, rfl, rfl⟩ |
    ⟨results, shape, rfl, rfl⟩
  · rcases parallel_cases right noAbort with
      ⟨j, other, next, otherAt, otherStep, rfl⟩ | ⟨otherLabel, next, offers, nonempty, rfl, rfl⟩ |
      ⟨results, shape, rfl, rfl⟩
    · exact parallel_participant_diamond selected otherAt step otherStep kernel standard safe
    · obtain ⟨_, offer⟩ := all_offer_at offers selected
      exact False.elim (offer.no_step step)
    · rw [shape] at selected
      obtain ⟨result, _, equal⟩ := List.mem_map.mp (List.mem_of_getElem? selected)
      subst active
      cases step
  · rcases parallel_cases right noAbort with
      ⟨j, active, next, selected, step, rfl⟩ | ⟨otherLabel, next, offers, ne, rfl, rfl⟩ |
      ⟨results, shape, rfl, rfl⟩
    · obtain ⟨_, offer⟩ := all_offer_at offered selected
      exact False.elim (offer.no_step step)
    · have same := all_offers_unique offered offers
      subst next
      exact ⟨_, _, ⟨0,.refl⟩, ⟨0,.refl⟩⟩
    · cases results with
      | nil => subst threads; cases offered; contradiction
      | cons result rest =>
        subst threads
        cases offered with | cons head _ => cases head
  · rcases parallel_cases right noAbort with
      ⟨j, active, next, selected, step, rfl⟩ | ⟨otherLabel, next, offers, nonempty, rfl, rfl⟩ |
      ⟨otherResults, otherShape, rfl, rfl⟩
    · rw [shape] at selected
      obtain ⟨result, _, equal⟩ := List.mem_map.mp (List.mem_of_getElem? selected)
      subst active
      cases step
    · cases results with
      | nil => subst threads; cases offers; contradiction
      | cons result rest =>
        subst threads
        cases offers with | cons head _ => cases head
    · exact ⟨_, _, ⟨0,.refl⟩, ⟨0,.refl⟩⟩

/-- The supplementary material's fixed-block fragment, with standard-library
calls in its participants. No allocation choices occur inside the block. -/
inductive FixedBlock : ThreadState → Prop where
  | done : FixedBlock (.done result)
  | parallel : (∀ t ∈ threads, t.Kernel) → (∀ t ∈ threads, t.Standard) →
      FixedBlock (.parallel [threads] caller)

private theorem total_parallel_no_abort (total : Total post (.parallel [threads] caller) heap) :
    ThreadState.abort ∉ threads := by
  intro member
  obtain ⟨before, after, rfl⟩ := List.mem_iff_append.mp member
  have aborted := total.advance (LocalStep.parallelAbort [] [] before after)
  exact aborted.no_fault

private theorem offer_fragment (offer : Offers before label after)
    (kernel : before.Kernel) (standard : before.Standard) : after.Kernel ∧ after.Standard := by
  induction offer with
  | barrier => simp [ThreadState.Kernel, ThreadState.Standard]
  | sequence inner ih =>
    simp only [ThreadState.Kernel, ThreadState.Standard] at kernel standard ⊢
    obtain ⟨k,s⟩ := ih kernel.1 standard.1
    exact ⟨⟨k,kernel.2⟩,s,standard.2⟩
  | call inner ih =>
    simp only [ThreadState.Kernel, ThreadState.Standard] at kernel standard ⊢
    exact ih kernel standard

private theorem all_offers_fragment (offers : AllOffer label before after)
    (kernel : ∀ t ∈ before, t.Kernel) (standard : ∀ t ∈ before, t.Standard) :
    (∀ t ∈ after, t.Kernel) ∧ (∀ t ∈ after, t.Standard) := by
  induction offers with
  | nil => simp
  | cons head tail ih =>
    have first := offer_fragment head (kernel _ (by simp)) (standard _ (by simp))
    have rest := ih (fun t member => kernel t (by simp [member]))
      (fun t member => standard t (by simp [member]))
    constructor
    · intro t member; rcases List.mem_cons.mp member with rfl | member
      · exact first.1
      · exact rest.1 t member
    · intro t member; rcases List.mem_cons.mp member with rfl | member
      · exact first.2
      · exact rest.2 t member

theorem FixedBlock.advance (fragment : FixedBlock state) (total : Total post state heap)
    (step : LocalStep state heap next final) : FixedBlock next := by
  cases fragment with
  | done => cases step
  | parallel kernel standard =>
    rcases parallel_cases step (total_parallel_no_abort total) with
      ⟨i, active, resumed, selected, transition, rfl⟩ | ⟨label, resumed, offers, nonempty, rfl, rfl⟩ |
      ⟨results, shape, rfl, rfl⟩
    · have member := List.mem_of_getElem? selected
      apply FixedBlock.parallel
      · intro t inside
        rcases List.mem_or_eq_of_mem_set inside with old | rfl
        · exact kernel t old
        · exact transition.kernel (kernel active member)
      · intro t inside
        rcases List.mem_or_eq_of_mem_set inside with old | rfl
        · exact standard t old
        · exact transition.kernel_standard (kernel active member) (standard active member)
    · have preserved := all_offers_fragment offers kernel standard
      exact .parallel preserved.1 preserved.2
    · exact .done

theorem FixedBlock.confluence (fragment : FixedBlock state) (total : Total post state heap)
    (safe : ¬ Races state) (left : LocalStep state heap l hl) (right : LocalStep state heap r hr) :
    ∃ joined final, LocalSteps l hl joined final ∧ LocalSteps r hr joined final := by
  cases fragment with
  | done => cases left
  | parallel kernel standard =>
    exact parallel_block_confluent left right kernel standard safe (total_parallel_no_abort total)

private theorem total_result (total : Total post state heap) :
    ∃ result final, LocalSteps state heap (.done result) final ∧ post result final := by
  induction total with
  | done held => exact ⟨_,_,⟨0,.refl⟩,held⟩
  | step progress all ih =>
    obtain ⟨next, middle, step⟩ := progress
    obtain ⟨result, final, ⟨count, trace⟩, held⟩ := ih next middle step
    exact ⟨result,final,⟨count+1,.cons step trace⟩,held⟩

/-- Soundness plus race freedom gives the fixed block a unique successful
interleaving result. This is the supplement's terminating-confluence argument. -/
theorem Total.fixedBlock_unique (total : Total post state heap)
    (fragment : FixedBlock state) (safe : RaceFree state heap)
    (left : LocalSteps state heap (.done l) hl) (right : LocalSteps state heap (.done r) hr) :
    l = r ∧ hl = hr := by
  induction total generalizing l hl r hr with
  | done held =>
    obtain ⟨_, left⟩ := left
    obtain ⟨_, right⟩ := right
    obtain ⟨_, lEq, hEq⟩ := left.done
    obtain ⟨_, rEq, kEq⟩ := right.done
    exact ⟨ThreadState.done.inj (lEq.trans rEq.symm), hEq.trans kEq.symm⟩
  | @step state heap progress all ih =>
    obtain ⟨_, left⟩ := left
    obtain ⟨_, right⟩ := right
    cases left with
    | refl => obtain ⟨_, _, step⟩ := progress; cases step
    | @cons _ _ a ha _ _ _ ls lt =>
      cases right with
      | refl => cases ls
      | @cons _ _ b hb _ _ _ rs rt =>
        have total : Total post state heap := .step progress all
        obtain ⟨joined, hj, ⟨lc, lj⟩, ⟨rc, rj⟩⟩ := fragment.confluence total safe.current ls rs
        obtain ⟨result, final, ⟨count, tail⟩, _⟩ := total_result ((all _ _ ls).trace lj)
        have leftEq := ih _ _ ls (fragment.advance total ls) (safe.advance ls)
          ⟨_,lt⟩ ⟨_,lj.trans tail⟩
        have rightEq := ih _ _ rs (fragment.advance total rs) (safe.advance rs)
          ⟨_,rt⟩ ⟨_,rj.trans tail⟩
        exact ⟨leftEq.1.trans rightEq.1.symm, leftEq.2.trans rightEq.2.symm⟩

/-- The DSL's one-block launch enters exactly the fixed-block fragment. -/
theorem FixedBlock.grid {grid : Grid} (single : grid.blockCount = 1)
    (body : KernelFragment command Stdlib.functions) :
    FixedBlock (.parallel (grid.threads Stdlib.functions command store env) caller) := by
  have length : (grid.threads Stdlib.functions command store env).length = 1 := by
    simp [Grid.threads, single]
  obtain ⟨threads, shape⟩ := List.length_eq_one_iff.mp length
  rw [shape]
  apply FixedBlock.parallel
  · intro t member
    have outer : threads ∈ grid.threads Stdlib.functions command store env := by simp [shape]
    obtain ⟨block, _, equal⟩ := List.mem_map.mp outer
    subst threads
    obtain ⟨thread, _, rfl⟩ := List.mem_map.mp member
    exact body
  · intro t member
    have outer : threads ∈ grid.threads Stdlib.functions command store env := by simp [shape]
    obtain ⟨block, _, equal⟩ := List.mem_map.mp outer
    subst threads
    obtain ⟨thread, _, rfl⟩ := List.mem_map.mp member
    simp [ThreadState.Standard]

private theorem launch_only
    (lookup : store name = .grid grid) (bounded : grid.Bounded)
    (step : LocalStep (.run Stdlib.functions (.parallelFor name command []) store env context)
      heap next final) :
    next = .parallel (grid.threads Stdlib.functions command store env) store ∧ final = heap := by
  cases step with
  | parallelLaunch actual _ =>
    have same := Value.grid.inj (lookup.symm.trans actual)
    subst same
    exact ⟨rfl,rfl⟩
  | parallelAllocate _ _ nonempty => exact False.elim (nonempty rfl)
  | parallelFault invalid => exact False.elim (invalid ⟨grid,[],lookup,bounded,rfl⟩)

/-- Agreement also includes the DSL launch step, rather than requiring clients
to start from an already expanded list of participants. -/
theorem Total.singleBlock_unique
    (total : Total post (.run Stdlib.functions (.parallelFor name command []) store env context) heap)
    (safe : RaceFree (.run Stdlib.functions (.parallelFor name command []) store env context) heap)
    (lookup : store name = .grid grid) (bounded : grid.Bounded) (single : grid.blockCount = 1)
    (body : KernelFragment command Stdlib.functions)
    (left : LocalSteps (.run Stdlib.functions (.parallelFor name command []) store env context)
      heap (.done l) hl)
    (right : LocalSteps (.run Stdlib.functions (.parallelFor name command []) store env context)
      heap (.done r) hr) : l = r ∧ hl = hr := by
  obtain ⟨_,left⟩ := left
  obtain ⟨_,right⟩ := right
  cases left with
  | cons ls lt =>
    cases right with
    | cons rs rt =>
      obtain ⟨rfl,rfl⟩ := launch_only lookup bounded ls
      obtain ⟨rfl,rfl⟩ := launch_only lookup bounded rs
      exact (total.advance ls).fixedBlock_unique (.grid single body) (safe.advance ls) ⟨_,lt⟩ ⟨_,rt⟩

end CatenaLean
