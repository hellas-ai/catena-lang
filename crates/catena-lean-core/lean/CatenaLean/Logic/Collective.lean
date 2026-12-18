import CatenaLean.Logic.Threads

namespace CatenaLean

theorem TokenMap.mapBlock_singleton :
    mapBlock key.block f (singleton key value) = singleton key (f value) := by
  funext other
  by_cases same : other = key
  · subst other
    simp [mapBlock, singleton]
  · simp [mapBlock, singleton, same]

/-- Replace both sides' concrete memory descriptions while keeping the same ghost state. -/
theorem Resource.Join.replace_memory {memory combined : OwnedMemory}
    (joined : Resource.Join scale a b total)
    (left : memory.Valid scale) (whole : combined.Valid scale)
    (compatible : OwnedMemory.Join scale memory b.memory combined) :
    Resource.Join scale { a with memory := memory } b { total with memory := combined } :=
  ⟨Resource.valid_memory joined.leftValid left, joined.rightValid,
    Resource.valid_memory joined.combinedValid whole, compatible,
    joined.credits, joined.phases, joined.sync⟩

/-- Normalize a barrier precondition into its contribution and retained memory.
Every compatible redistribution reconstructs the exact barrier postcondition. -/
theorem BarrierAssertion.redistribution {protocol : Protocol}
    (free : TokenFree F)
    (pre : BarrierAssertion scale thread input label (label :: protocol) F s owned) :
    ∃ incoming retained, input incoming ∧
      OwnedMemory.Join scale incoming retained owned.memory ∧
      (∀ outgoing combined, outgoing.Valid scale → combined.Valid scale →
        OwnedMemory.Join scale outgoing retained combined → output outgoing →
        BarrierAssertion scale thread output nextPhase protocol F s
          { owned.release thread.block nextPhase with memory := combined }) := by
  obtain ⟨memoryPart, tail, joined, ⟨memoryOnly, input⟩,
    phasePart, rest, phaseJoin, phaseEq,
    syncPart, retained, syncJoin, syncEq, kept⟩ := pre
  have retainedFree := free s retained kept
  have tailMemory : tail.memory = retained.memory := by
    have syncMemory : rest.memory = retained.memory := by
      have join := syncJoin.memory
      rw [syncEq] at join
      exact OwnedMemory.join_unique join
        (OwnedMemory.join_comm (OwnedMemory.join_empty syncJoin.rightValid.memory))
    have join := phaseJoin.memory
    rw [phaseEq] at join
    exact (OwnedMemory.join_unique join
      (OwnedMemory.join_comm (OwnedMemory.join_empty phaseJoin.rightValid.memory))).trans syncMemory
  refine ⟨memoryPart.memory, retained.memory, input, ?_, ?_⟩
  · simpa [← tailMemory] using joined.memory
  · intro outgoing combined outgoingValid combinedValid compatible output
    have releasedJoin := Resource.release_join
      (block := thread.block) (nextPhase := nextPhase) joined
    have joined' := releasedJoin.replace_memory outgoingValid combinedValid
      (by simpa [Resource.release, tailMemory] using compatible)
    refine ⟨_, _, joined', ?_, ?_⟩
    · exact ⟨⟨by
        obtain ⟨phases, sync⟩ := memoryOnly.1
        simp [Resource.TokenFree, Resource.release, phases, sync],
        memoryOnly.2⟩, output⟩
    · refine ⟨phasePart.release thread.block nextPhase, rest.release thread.block nextPhase,
        Resource.release_join phaseJoin, ?_, ?_⟩
      · rw [phaseEq]
        change Resource.release _ _ _ = _
        simp [Resource.release, TokenMap.mapBlock_singleton]
      · refine ⟨syncPart.release thread.block nextPhase, retained.release thread.block nextPhase,
          Resource.release_join syncJoin, ?_, ?_⟩
        · rw [syncEq]
          change Resource.release _ _ _ = _
          simp [Resource.release, TokenMap.mapBlock_singleton]
        · simpa [Resource.release_tokenFree retainedFree] using kept

private theorem family_choice {α β : Type} {P : α → β → Prop}
    (h : ∀ x, ∃ y, P x y) : ∃ f : α → β, ∀ x, P x (f x) :=
  ⟨fun x => Classical.choose (h x), fun x => Classical.choose_spec (h x)⟩

/-- F.3: every collective release preserves the residual Hoare derivations.
The selected rows come from the actual offers; no continuation is assumed. -/
theorem collective_redistribution
    (valid : table.Valid scale grid)
    (block : Fin grid.blockCount)
    (states resumed : Fin grid.threadsPerBlock → ThreadState)
    (participants : Fin grid.threadsPerBlock → Resource)
    (Q : Fin grid.threadsPerBlock → Assertion)
    (R : Fin grid.threadsPerBlock → ReturnAssertion)
    (proofs : ∀ t, ThreadProof scale table ⟨block.val, t.val⟩ (states t) (participants t) (Q t) (R t))
    (offers : ∀ t, Offers (states t) label (resumed t))
    (summed : Resource.Sum scale ((List.finRange grid.threadsPerBlock).map participants) total) :
    ∃ phase outgoing,
      Resource.Sum scale ((List.finRange grid.threadsPerBlock).map outgoing) (total.release block.val phase) ∧
      (∀ t, (outgoing t).credits = (participants t).credits ∧
        (outgoing t).phases = ((participants t).release block.val phase).phases ∧
        (outgoing t).sync = ((participants t).release block.val phase).sync ∧
        ThreadProof scale table ⟨block.val, t.val⟩ (resumed t) (outgoing t) (Q t) (R t)) := by
  classical
  have views := fun t => (proofs t).barrier_view (offers t)
  obtain ⟨rows, views⟩ := family_choice views
  obtain ⟨protocols, views⟩ := family_choice views
  obtain ⟨frames, views⟩ := family_choice views
  obtain ⟨stores, views⟩ := family_choice views
  have selected := fun t => (views t).1
  have owners := fun t => (views t).2.1
  have labels := fun t => (views t).2.2.1
  have free := fun t => (views t).2.2.2.1
  have inputs := fun t => (views t).2.2.2.2.1
  have continuations := fun t => (views t).2.2.2.2.2
  have splits := fun t => BarrierAssertion.redistribution (output := (rows t).output)
    (nextPhase := (rows t).nextPhase) (free t) (inputs t)
  obtain ⟨incoming, splits⟩ := family_choice splits
  obtain ⟨retained, splits⟩ := family_choice splits
  have input := fun t => (splits t).1
  have joined := fun t => (splits t).2.1
  have rebuild := fun t => (splits t).2.2
  have memorySum : OwnedMemory.Sum scale
      ((List.finRange grid.threadsPerBlock).map fun t => (participants t).memory) total.memory := by
    simpa [List.map_map, Function.comp_def] using summed.memory
  obtain ⟨ownedTotal, _, owned, _, _⟩ :=
    memorySum.split (fun t _ => joined t)
  have framed : OwnedMemory.FramedSum scale incoming retained total.memory :=
    ⟨fun t => (participants t).memory, joined, by simpa [List.map_map, Function.comp_def] using summed.memory⟩
  obtain ⟨phase, outgoing, outputs, conserved, combined, compatible, combinedSum⟩ :=
    valid block label rows incoming retained ownedTotal total.memory
      (fun t => ⟨selected t, labels t, owners t⟩) input owned framed
  let released := fun t => { (participants t).release block.val phase with memory := combined t }
  have releasedSum : Resource.Sum scale ((List.finRange grid.threadsPerBlock).map released)
      (total.release block.val phase) := by
    have h : Resource.Sum scale
        ((List.finRange grid.threadsPerBlock).map fun t => (participants t).release block.val phase)
        (total.release block.val phase) := by
      simpa [List.map_map, Function.comp_def] using summed.release (block := block.val) (nextPhase := phase)
    have replaced := h.replace_memory combinedSum summed.valid.memory
    simpa [released, List.map_map, Function.comp_def, Resource.release] using replaced
  refine ⟨phase, released, releasedSum, ?_⟩
  intro t
  refine ⟨rfl, rfl, rfl, continuations t _ ?_⟩
  have member : released t ∈ (List.finRange grid.threadsPerBlock).map released :=
    List.mem_map.mpr ⟨t, by simp [List.finRange, List.mem_ofFn], rfl⟩
  have wholeValid := (releasedSum.valid_members _ member).memory
  have outgoingValid := OwnedMemory.valid_left (compatible t) wholeValid
  have h := rebuild t (outgoing t) (combined t) outgoingValid wholeValid (compatible t) (outputs t).2
  simpa [released, (outputs t).1] using h

theorem collective_preservation
    (valid : table.Valid scale grid)
    (block : Fin grid.blockCount)
    (states resumed : Fin grid.threadsPerBlock → ThreadState)
    (participants : Fin grid.threadsPerBlock → Resource)
    (Q : Fin grid.threadsPerBlock → Assertion)
    (R : Fin grid.threadsPerBlock → ReturnAssertion)
    (proofs : ∀ t, ThreadProof scale table ⟨block.val, t.val⟩ (states t) (participants t) (Q t) (R t))
    (offers : ∀ t, Offers (states t) label (resumed t))
    (summed : Resource.Sum scale ((List.finRange grid.threadsPerBlock).map participants) total)
    (concrete : total.memory.Realizes heap) :
    ∃ phase outgoing,
      Resource.Sum scale ((List.finRange grid.threadsPerBlock).map outgoing) (total.release block.val phase) ∧
      (total.release block.val phase).memory.Realizes heap ∧
      (∀ t, (outgoing t).credits = (participants t).credits ∧
        ThreadProof scale table ⟨block.val, t.val⟩ (resumed t) (outgoing t) (Q t) (R t)) := by
  obtain ⟨phase, outgoing, sum, proofs⟩ :=
    collective_redistribution valid block states resumed participants Q R proofs offers summed
  exact ⟨phase, outgoing, sum, concrete, fun t => ⟨(proofs t).1, (proofs t).2.2.2⟩⟩

/-- Every member of a resource sum has the other participants as a compatible frame. -/
theorem Resource.Sum.member_frame (summed : Resource.Sum scale resources total)
    (member : owned ∈ resources) : ∃ frame, Resource.Join scale owned frame total := by
  induction summed with
  | nil => cases member
  | cons joined rest ih =>
    rcases List.mem_cons.mp member with same | member
    · subst same
      exact ⟨_, joined⟩
    · obtain ⟨frame, split⟩ := ih member
      obtain ⟨wholeFrame, _, ownedJoin⟩ := Resource.join_assoc
        split (Resource.join_comm joined)
      exact ⟨wholeFrame, ownedJoin⟩

theorem ThreadProof.finished
    (proof : ThreadProof scale table thread (.done result) owned Q R) :
    match result with
    | .normal s => Q s owned
    | .returned values => R values owned := by
  cases proof with
  | normal post => exact post
  | returned post => exact post

theorem AllOffer.map {keys : List α} {states resumed : α → ThreadState} (offers : ∀ t ∈ keys, Offers (states t) label (resumed t)) :
    AllOffer label (keys.map states) (keys.map resumed) := by
  induction keys with
  | nil => exact .nil
  | cons key keys ih =>
    exact .cons (offers key (by simp)) (ih (fun t member => offers t (by simp [member])))

/-- F.5's block progress argument, for every runtime state satisfying the thread invariant.
Finished threads must own an empty protocol, including threads that returned early. -/
theorem block_progress
    (nonempty : 0 < count)
    (states : Fin count → ThreadState) (participants : Fin count → Resource)
    (Q : Fin count → Assertion) (R : Fin count → ReturnAssertion)
    (proofs : ∀ t, ThreadProof scale table ⟨block, t.val⟩ (states t) (participants t) (Q t) (R t))
    (normalExit : ∀ t s r, Q t s r → r.sync ⟨block, t.val⟩ = some [])
    (returnExit : ∀ t values r, R t values r → r.sync ⟨block, t.val⟩ = some [])
    (summed : Resource.Sum scale ((List.finRange count).map participants) blockOwned)
    (joined : Resource.Join scale blockOwned outside total)
    (concrete : total.memory.Realizes heap) :
    ∃ next, Step (.running ⟨(List.finRange count).map states, by
      intro empty
      have length := congrArg List.length empty
      simp at length
      omega, heap⟩) next := by
  classical
  have member : ∀ t : Fin count, t ∈ List.finRange count :=
    fun t => by simp [List.finRange, List.mem_ofFn]
  have resourceMember : ∀ t, participants t ∈ (List.finRange count).map participants :=
    fun t => List.mem_map.mpr ⟨t, member t, rfl⟩
  have finished : ∀ t result, states t = .done result →
      (participants t).sync ⟨block, t.val⟩ = some [] := by
    intro t result eq
    have proof := proofs t
    rw [eq] at proof
    have post := proof.finished
    cases result with
    | normal s => exact normalExit t s _ post
    | returned values => exact returnExit t values _ post
  have progress : ∀ t,
      (∃ result, states t = .done result) ∨
      (∃ next final, LocalStep (states t) heap next final) ∨
      (∃ label next, Offers (states t) label next) := by
    intro t
    obtain ⟨rest, split⟩ := summed.member_frame (resourceMember t)
    obtain ⟨frame, _, all⟩ := Resource.join_assoc split joined
    exact (proofs t).progress all concrete
  by_cases localStep : ∃ t next final, LocalStep (states t) heap next final
  · obtain ⟨t, next, final, step⟩ := localStep
    obtain ⟨before, after, eq, _⟩ := List.eq_append_cons_of_mem
      (show states t ∈ (List.finRange count).map states from List.mem_map.mpr ⟨t, member t, rfl⟩)
    refine ⟨.running ⟨before ++ next :: after, by simp, final⟩, ?_⟩
    have lifted := Step.thread before after step
    simpa only [eq] using lifted
  · have waiting : ∀ t, (∃ result, states t = .done result) ∨
        (∃ label next, Offers (states t) label next) := by
      intro t
      rcases progress t with done | step | offer
      · exact .inl done
      · exact False.elim (localStep ⟨t, step⟩)
      · exact .inr offer
    let first : Fin count := ⟨0, nonempty⟩
    rcases waiting first with ⟨result, done⟩ | ⟨label, resumed, offer⟩
    · have allDone : ∀ t, ∃ result, states t = .done result := by
        intro t
        rcases waiting t with done' | ⟨label, next, offer⟩
        · exact done'
        · obtain ⟨protocol, waiting⟩ := (proofs t).offered_protocol offer
          exact False.elim (summed.no_finished_waiter
            (resourceMember first) (resourceMember t) (finished first result done) waiting rfl)
      obtain ⟨results, done⟩ := family_choice allDone
      have eq : (List.finRange count).map states =
          ((List.finRange count).map results).map ThreadState.done := by
        simp only [List.map_map, Function.comp_def]
        apply List.map_congr_left
        intro t _
        exact done t
      refine ⟨.finished ((List.finRange count).map results) heap, ?_⟩
      have finish := Step.finish ((List.finRange count).map results) (by
        intro empty
        have length := congrArg List.length empty
        simp at length
        omega) (heap := heap)
      simpa only [eq] using finish
    · obtain ⟨protocol, firstWait⟩ := (proofs first).offered_protocol offer
      have allOffer : ∀ t, ∃ next, Offers (states t) label next := by
        intro t
        rcases waiting t with ⟨result, done⟩ | ⟨other, next, offer⟩
        · exact False.elim (summed.no_finished_waiter
            (resourceMember t) (resourceMember first) (finished t result done) firstWait rfl)
        · obtain ⟨rest, wait⟩ := (proofs t).offered_protocol offer
          have same := summed.waiters_agree (resourceMember first) (resourceMember t) firstWait wait rfl
          subst other
          exact ⟨next, offer⟩
      obtain ⟨nexts, offers⟩ := family_choice allOffer
      exact ⟨_, .release (AllOffer.map (fun t _ => offers t)) (by
        intro empty
        have length := congrArg List.length empty
        simp at length
        omega)⟩

/-- Extract one participant's frame together with a way to reassemble any valid update. -/
theorem Resource.Sum.replace_at
    (summed : Resource.Sum scale (before ++ owned :: after) total) :
    ∃ frame, Resource.Join scale owned frame total ∧
      ∀ owned' total', Resource.Join scale owned' frame total' →
        Resource.Sum scale (before ++ owned' :: after) total' := by
  induction before generalizing total with
  | nil =>
    cases summed with
    | cons joined rest =>
      exact ⟨_, joined, fun _ _ replacement => .cons replacement rest⟩
  | cons first before ih =>
    cases summed with
    | cons joined rest =>
      obtain ⟨frame, split, rebuild⟩ := ih rest
      obtain ⟨wholeFrame, frameJoin, ownedJoin⟩ :=
        Resource.join_assoc split (Resource.join_comm joined)
      refine ⟨wholeFrame, ownedJoin, ?_⟩
      intro owned' total' replacement
      obtain ⟨updatedRest, updatedJoin, outerJoin⟩ :=
        Resource.join_assoc (Resource.join_comm frameJoin) (Resource.join_comm replacement)
      exact .cons outerJoin (rebuild _ _ (Resource.join_comm updatedJoin))

/-- F.4's ordinary-step case: replace one participant in the collective sum.
Only the selected thread's byte ownership and loop credits can change. -/
theorem thread_family_preservation
    (proof : ThreadProof scale table thread state owned Q R)
    (summed : Resource.Sum scale (before ++ owned :: after) total)
    (concrete : total.memory.Realizes heap)
    (step : LocalStep state heap next final) :
    ∃ owned' total', Resource.Sum scale (before ++ owned' :: after) total' ∧
      total'.memory.Realizes final ∧
      total'.credits + state.loopCost = total.credits ∧
      total'.phases = total.phases ∧ total'.sync = total.sync ∧
      ThreadProof scale table thread next owned' Q R := by
  obtain ⟨frame, joined, rebuild⟩ := summed.replace_at
  obtain ⟨owned', total', joined', realizes, credits, phases, sync, residual⟩ :=
    proof.preservation joined concrete step
  refine ⟨owned', total', rebuild _ _ joined', realizes, ?_, ?_, ?_, residual⟩
  · have before := joined.credits
    have after := joined'.credits
    omega
  · rw [joined'.phases.2, joined.phases.2, phases]
  · rw [joined'.sync.2, joined.sync.2, sync]

theorem Resource.join_assoc_rev
    (right : Resource.Join scale b c bc) (whole : Resource.Join scale a bc total) :
    ∃ ab, Resource.Join scale a b ab ∧ Resource.Join scale ab c total := by
  obtain ⟨ab, left, whole⟩ := Resource.join_assoc
    (Resource.join_comm right) (Resource.join_comm whole)
  exact ⟨ab, Resource.join_comm left, Resource.join_comm whole⟩

theorem Resource.Sum.append (first : Resource.Sum scale xs a)
    (second : Resource.Sum scale ys b) (joined : Resource.Join scale a b total) :
    Resource.Sum scale (xs ++ ys) total := by
  induction first generalizing total with
  | nil =>
    have eq := Resource.Sum.unique (Resource.Sum.cons joined second)
      (Resource.Sum.cons (Resource.join_comm (Resource.join_empty joined.rightValid)) second)
    have totalEq : total = b := eq
    simpa [totalEq] using second
  | cons inner rest ih =>
    obtain ⟨tail, tailJoin, whole⟩ := Resource.join_assoc inner joined
    exact .cons whole (ih tailJoin)

theorem Resource.Sum.split_append (sum : Resource.Sum scale (xs ++ ys) total) :
    ∃ a b, Resource.Sum scale xs a ∧ Resource.Sum scale ys b ∧ Resource.Join scale a b total := by
  induction xs generalizing total with
  | nil => exact ⟨_, _, .nil, sum, Resource.join_comm (Resource.join_empty sum.valid)⟩
  | cons first xs ih =>
    cases sum with
    | cons joined rest =>
      obtain ⟨a, b, as, bs, split⟩ := ih rest
      obtain ⟨whole, left, right⟩ := Resource.join_assoc_rev split joined
      exact ⟨whole, b, .cons left as, bs, right⟩

theorem Resource.Sum.singleton (sum : Resource.Sum scale [r] total) : total = r := by
  cases sum with
  | cons joined rest =>
    cases rest
    exact Resource.Sum.unique (.cons joined .nil)
      (.cons (Resource.join_empty joined.leftValid) .nil)


end CatenaLean
