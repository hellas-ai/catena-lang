import CatenaLean.Logic.Rules

namespace CatenaLean


/-- F.1, read case: positive ownership supplies the concrete byte in every frame. -/
theorem local_read_progress
    (joined : Resource.Join scale owned frame total)
    (concrete : total.memory.Realizes heap)
    (cell : owned.memory address = some permission)
    (locationEq : location.eval env s ctx = some address) :
    LocalStep (.run fs (.read x location) s env ctx) heap
      (.done (.normal (s.update x (.u8 permission.value)))) heap :=
  .read locationEq (OwnedMemory.framed_read joined.memory concrete cell)

/-- F.2, read case: all possible steps preserve ownership and the frame. -/
theorem local_read_preservation
    (joined : Resource.Join scale owned frame total)
    (concrete : total.memory.Realizes heap)
    (cell : owned.memory address = some permission)
    (locationEq : location.eval env s ctx = some address)
    (step : LocalStep (.run fs (.read x location) s env ctx) heap next final) :
    next = .done (.normal (s.update x (.u8 permission.value))) ∧ final = heap := by
  have byteEq := OwnedMemory.framed_read joined.memory concrete cell
  cases step with
  | read hl hh =>
    have eq := Option.some.inj (locationEq.symm.trans hl)
    subst eq
    have eq := Option.some.inj (byteEq.symm.trans hh)
    subst eq
    exact ⟨rfl, rfl⟩
  | readFault fault =>
    rcases fault with absent | ⟨other, found, absent⟩
    · simp [locationEq] at absent
    · have eq := Option.some.inj (locationEq.symm.trans found)
      subst eq
      simp [byteEq] at absent

/-- F.1, write case: full ownership excludes a missing-cell fault. -/
theorem local_write_progress
    (joined : Resource.Join scale owned frame total)
    (concrete : total.memory.Realizes heap)
    (cell : owned.memory address = some ⟨old, scale.denominator⟩)
    (locationEq : location.eval env s ctx = some address)
    (valueEq : value.eval s ctx = some (.u8 byte)) :
    ∃ final, LocalStep (.run fs (.write location value) s env ctx) heap
      (.done (.normal s)) final ∧
      Resource.Join scale (owned.write address byte scale) frame (total.write address byte scale) ∧
      (total.write address byte scale).memory.Realizes final := by
  obtain ⟨final, write⟩ := Heap.write_exists
    (OwnedMemory.framed_read joined.memory concrete cell) byte
  exact ⟨final, .write locationEq valueEq write, Resource.framed_write joined cell,
    OwnedMemory.realizes_write concrete write⟩

/-- F.2, write case: every possible step changes only the owned byte. -/
theorem local_write_preservation
    (joined : Resource.Join scale owned frame total)
    (concrete : total.memory.Realizes heap)
    (cell : owned.memory address = some ⟨old, scale.denominator⟩)
    (locationEq : location.eval env s ctx = some address)
    (valueEq : value.eval s ctx = some (.u8 byte))
    (step : LocalStep (.run fs (.write location value) s env ctx) heap next final) :
    next = .done (.normal s) ∧
    Resource.Join scale (owned.write address byte scale) frame (total.write address byte scale) ∧
    (total.write address byte scale).memory.Realizes final := by
  cases step with
  | write hl hv hw =>
    have eq := Option.some.inj (locationEq.symm.trans hl)
    subst eq
    have eq := Value.u8.inj (Option.some.inj (valueEq.symm.trans hv))
    subst eq
    exact ⟨rfl, Resource.framed_write joined cell, OwnedMemory.realizes_write concrete hw⟩
  | writeFault fault =>
    obtain ⟨final, write⟩ := Heap.write_exists
      (OwnedMemory.framed_read joined.memory concrete cell) byte
    exact False.elim (fault ⟨address, byte, final, locationEq, valueEq, write⟩)

namespace Total

theorem advance (safe : Total post state heap) (step : LocalStep state heap next final) :
    Total post next final := by
  cases safe with
  | done => cases step
  | step _ successors => exact successors _ _ step

theorem trace (safe : Total post state heap) (steps : LocalTrace n state heap next final) :
    Total post next final := by
  induction steps with
  | refl => exact safe
  | cons step rest ih => exact ih (safe.advance step)

theorem no_fault (safe : Total post .abort heap) : False := by
  cases safe with
  | step progress _ => obtain ⟨_, _, step⟩ := progress; cases step

/-- Every stuck reachable state is a successful return satisfying the postcondition. -/
theorem terminal (safe : Total post state heap)
    (stuck : ¬ ∃ next final, LocalStep state heap next final) :
    ∃ result, state = .done result ∧ post result heap := by
  cases safe with
  | done h => exact ⟨_, rfl, h⟩
  | step progress _ => exact False.elim (stuck progress)

theorem finished (safe : Total post (.done result) heap) : post result heap := by
  cases safe with
  | done h => exact h
  | step progress _ => obtain ⟨_, _, step⟩ := progress; cases step

/-- Total correctness includes a completed execution, not just exclusion of faults. -/
theorem exists_result (safe : Total post state heap) :
    ∃ result final, LocalSteps state heap (.done result) final ∧ post result final := by
  induction safe with
  | done h => exact ⟨_, _, ⟨0, .refl⟩, h⟩
  | step progress _ ih =>
    obtain ⟨next, middle, step⟩ := progress
    obtain ⟨result, final, ⟨n, rest⟩, hp⟩ := ih next middle step
    exact ⟨result, final, ⟨n+1, .cons step rest⟩, hp⟩

/-- No infinite sequence of scheduler choices can start from a total state. -/
theorem no_infinite (safe : Total post state heap) :
    ¬ ∃ (states : Nat → ThreadState) (heaps : Nat → Heap),
      states 0 = state ∧ heaps 0 = heap ∧
      ∀ n, LocalStep (states n) (heaps n) (states (n+1)) (heaps (n+1)) := by
  induction safe with
  | done h =>
    rintro ⟨states, heaps, hs, hh, steps⟩
    have step := steps 0
    rw [hs, hh] at step
    cases step
  | step progress successors ih =>
    rintro ⟨states, heaps, hs, hh, steps⟩
    have first := steps 0
    rw [hs, hh] at first
    apply ih _ _ first
    exact ⟨fun n => states (n+1), fun n => heaps (n+1), rfl, rfl, fun n => steps (n+1)⟩

theorem mono (safe : Total post state heap)
    (implies : ∀ result final, post result final → post' result final) :
    Total post' state heap := by
  induction safe with
  | done h => exact .done (implies _ _ h)
  | step progress _ ih => exact .step progress ih

end Total

theorem valid_skip : Valid scale fs env ctx P .skip P R := by
  intro s owned frame total heap joined concrete hp
  refine .step ⟨_, _, .skip⟩ ?_
  intro next final step
  cases step
  exact .done ⟨owned, total, joined, concrete, Nat.le_refl _, hp⟩

theorem valid_assign : Valid scale fs env ctx (subst ctx Q x a) (.assign x a) Q R := by
  intro s owned frame total heap joined concrete hp
  obtain ⟨value, eval, post⟩ := hp
  refine .step ⟨_, _, .assign eval⟩ ?_
  intro next final step
  cases step with
  | assign found =>
    cases Option.some.inj (eval.symm.trans found)
    exact .done ⟨owned, total, joined, concrete, Nat.le_refl _, post⟩
  | assignFault absent => simp [eval] at absent

theorem valid_read : Valid scale fs env ctx
    (and (Assertion.owns (pointsTo address byte share)) (pure (fun s => location.eval env s ctx = some address)))
    (.read x location)
    (and (Assertion.owns (pointsTo address byte share)) (pure (fun s => s x = .u8 byte))) R := by
  intro s owned frame total heap joined concrete hp
  obtain ⟨ownedEq, loc⟩ := hp
  have cell : owned.memory address = some ⟨byte, share⟩ := by
    rw [ownedEq]; simp [OwnedMemory.singleton]
  refine .step ⟨_, _, local_read_progress joined concrete cell loc⟩ ?_
  intro next final step
  obtain ⟨rfl, rfl⟩ := local_read_preservation joined concrete cell loc step
  exact .done ⟨owned, total, joined, concrete, Nat.le_refl _, ownedEq, by simp [pure]⟩

theorem valid_write : Valid scale fs env ctx
    (and (Assertion.owns (pointsTo address old scale.denominator))
      (pure (fun s => location.eval env s ctx = some address ∧ value.eval s ctx = some (.u8 byte))))
    (.write location value) (Assertion.owns (pointsTo address byte scale.denominator)) R := by
  intro s owned frame total heap joined concrete hp
  obtain ⟨ownedEq, loc, val⟩ := hp
  have cell : owned.memory address = some ⟨old, scale.denominator⟩ := by
    rw [ownedEq]; simp [OwnedMemory.singleton]
  obtain ⟨final, step, _, _⟩ := local_write_progress joined concrete cell loc val
  refine .step ⟨_, _, step⟩ ?_
  intro next final step
  obtain ⟨rfl, joined', concrete'⟩ := local_write_preservation joined concrete cell loc val step
  refine .done ⟨owned.write address byte scale, total.write address byte scale,
    joined', concrete', Nat.le_refl _, ?_⟩
  change owned.write address byte scale = _
  rw [ownedEq]
  simp only [Resource.write]
  congr 1
  funext other
  by_cases eq : other = address <;> simp [OwnedMemory.update, OwnedMemory.singleton, eq]

theorem valid_ret : Valid scale fs env ctx
    (fun s r => ∃ values, evalArgs s args ctx = some values ∧ R values r) (.ret args) Q R := by
  intro s owned frame total heap joined concrete hp
  obtain ⟨values, eval, post⟩ := hp
  refine .step ⟨_, _, .ret eval⟩ ?_
  intro next final step
  cases step with
  | ret found =>
    cases Option.some.inj (eval.symm.trans found)
    exact .done ⟨owned, total, joined, concrete, Nat.le_refl _, post⟩
  | retFault absent => simp [eval] at absent

/-- Continuations compose total executions and propagate early returns. -/
theorem Total.sequence (safe : Total (fun result heap => match result with
    | .normal s => Total post (.run fs c s env ctx) heap
    | .returned values => post (.returned values) heap) active heap) :
    Total post (.sequence active fs c env ctx) heap := by
  induction safe with
  | @done result heap hp =>
    cases result with
    | normal s =>
      refine .step ⟨_, _, .sequenceDone⟩ ?_
      intro next final step
      cases step with
      | sequenceDone => exact hp
      | sequenceStep inner => cases inner
    | returned values =>
      refine .step ⟨_, _, .sequenceReturn⟩ ?_
      intro next final step
      cases step with
      | sequenceReturn => exact .done hp
      | sequenceStep inner => cases inner
  | @step active heap progress successors ih =>
    obtain ⟨next, final, step⟩ := progress
    refine .step ⟨_, _, .sequenceStep step⟩ ?_
    intro next' final' outer
    cases outer with
    | sequenceStep inner => exact ih _ _ inner
    | sequenceDone => cases step
    | sequenceReturn => cases step
    | sequenceAbort => cases step

theorem valid_seq (first : Valid scale fs env ctx P a Q R)
    (second : Valid scale fs env ctx Q b T R) : Valid scale fs env ctx P (.seq a b) T R := by
  intro s owned frame total heap joined concrete hp
  refine .step ⟨_, _, .seq⟩ ?_
  intro next final step
  cases step
  apply Total.sequence
  apply (first s owned frame total heap joined concrete hp).mono
  intro result middle hpost
  obtain ⟨owned', total', joined', concrete', budget, post⟩ := hpost
  cases result with
  | normal s' =>
    apply (second s' owned' frame total' middle joined' concrete' post).mono
    intro result final hpost
    obtain ⟨owned'', total'', joined'', concrete'', budget', post'⟩ := hpost
    exact ⟨owned'', total'', joined'', concrete'', Nat.le_trans budget' budget, post'⟩
  | returned values => exact ⟨owned', total', joined', concrete', budget, post⟩

/-- The ordinary conditional rule, including progress of the guard evaluation. -/
theorem Total.branch (evaluates : ∃ value, condition.eval store context = some value)
    (yes : condition.eval store context = some true →
      Total post (.run functions yesBranch store env context) heap)
    (no : condition.eval store context = some false →
      Total post (.run functions noBranch store env context) heap) :
    Total post (.run functions (.ifThenElse condition yesBranch noBranch) store env context) heap := by
  obtain ⟨value, evaluated⟩ := evaluates
  refine .step ?_ ?_
  · cases value
    · exact ⟨_, _, .ifFalse evaluated⟩
    · exact ⟨_, _, .ifTrue evaluated⟩
  · intro next final step
    cases step with
    | ifTrue h => exact yes h
    | ifFalse h => exact no h
    | ifFault h => simp [evaluated] at h

theorem valid_branch
    (evaluates : ∀ s r, P s r → ∃ value, e.eval s ctx = some value)
    (yes : Valid scale fs env ctx (and P (pure (fun s => e.eval s ctx = some true))) a Q R)
    (no : Valid scale fs env ctx (and P (pure (fun s => e.eval s ctx = some false))) b Q R) :
    Valid scale fs env ctx P (.ifThenElse e a b) Q R := by
  intro s owned frame total heap joined concrete hp
  obtain ⟨value, eval⟩ := evaluates s owned hp
  have progress : ∃ next final, LocalStep (.run fs (.ifThenElse e a b) s env ctx) heap next final := by
    cases value
    · exact ⟨_, _, .ifFalse eval⟩
    · exact ⟨_, _, .ifTrue eval⟩
  refine .step progress ?_
  intro next final step
  cases step with
  | ifTrue condition => exact yes s owned frame total heap joined concrete ⟨hp, condition⟩
  | ifFalse condition => exact no s owned frame total heap joined concrete ⟨hp, condition⟩
  | ifFault absent => simp [eval] at absent

/-- Each taken iteration strictly reduces the finite credit budget. -/
theorem valid_loop
    (evaluates : ∀ s r, J s r → ∃ value, e.eval s ctx = some value)
    (budget : Entails (and J (pure (fun s => e.eval s ctx = some true))) (star scale (Assertion.owns (credit 1)) P))
    (body : Valid scale fs env ctx P c J R) :
    Valid scale fs env ctx J (.whileDo e c) (and J (pure (fun s => e.eval s ctx = some false))) R := by
  intro s owned frame total heap joined concrete hp
  generalize hbudget : owned.credits = n
  induction n using Nat.strongRecOn generalizing s owned total heap with
  | ind n ih =>
    obtain ⟨value, eval⟩ := evaluates s owned hp
    have progress : ∃ next final, LocalStep (.run fs (.whileDo e c) s env ctx) heap next final := by
      cases value
      · exact ⟨_, _, .whileFalse eval⟩
      · exact ⟨_, _, .whileTrue eval⟩
    refine .step progress ?_
    intro next final step
    cases step with
    | whileFalse condition => exact .done ⟨owned, total, joined, concrete, by omega, hp, condition⟩
    | whileFault absent => simp [eval] at absent
    | whileTrue condition =>
      obtain ⟨rest, valid, hrest, hm, hu, hw, hk⟩ := consume_credit (budget s owned ⟨hp, condition⟩)
      have restEq : rest = { owned with credits := owned.credits - 1 } := by
        cases rest; cases owned; simp_all
      have joined' := Resource.consume_credit joined (by omega)
      rw [← restEq] at joined'
      apply Total.sequence
      apply (body s rest frame _ heap joined' concrete hrest).mono
      intro result middle post
      obtain ⟨owned', total', join', concrete', budget', hpost⟩ := post
      cases result with
      | normal s' =>
        have recur := ih owned'.credits (by omega) s' owned' total' middle join' concrete' hpost rfl
        apply recur.mono
        intro result final post
        obtain ⟨owned'', total'', join'', concrete'', budget'', hpost'⟩ := post
        exact ⟨owned'', total'', join'', concrete'', by omega, hpost'⟩
      | returned values => exact ⟨owned', total', join', concrete', by omega, hpost⟩

theorem State.bind_unchanged {s : State} {destinations : List Var} {values : List Value} (outside : x ∉ destinations) :
    (s.bind destinations values) x = s x := by
  induction destinations generalizing s values with
  | nil => rfl
  | cons name names ih =>
    cases values with
    | nil => rfl
    | cons value values =>
      simp only [List.mem_cons, not_or] at outside
      simp only [State.bind]
      cases value.localValue with
      | some v => dsimp only; rw [ih outside.2, State.update_other _ _ _ _ outside.1]
      | none => exact ih outside.2

/-- Current caller locals outside a command's write set remain unchanged. -/
private def Unchanged (x : Var) (value : Value) : ThreadState → Prop
  | .run _ c s _ _ => s x = value ∧ x ∉ modified c
  | .sequence active _ next _ _ => Unchanged x value active ∧ x ∉ modified next
  | .callFrame _ caller destinations _ => caller x = value ∧ x ∉ destinations
  | .parallel _ caller => caller x = value
  | .sharedScope _ active => Unchanged x value active
  | .done (.normal s) => s x = value
  | .done (.returned _) | .abort => True
  | .invoke .. => False

private theorem unchanged_step (step : LocalStep state heap next final)
    (h : Unchanged x value state) : Unchanged x value next := by
  induction step <;> simp only [Unchanged, modified, List.mem_append, List.mem_singleton,
    not_or] at *
  all_goals try trivial
  all_goals try simp_all [State.update, State.bind_unchanged]

private theorem unchanged_trace (trace : LocalTrace n state heap next final)
    (h : Unchanged x value state) : Unchanged x value next := by
  induction trace with
  | refl => exact h
  | cons step rest ih => exact ih (unchanged_step step h)

private theorem locals_unchanged
    (trace : LocalSteps (.run fs c s env ctx) heap (.done (.normal final)) finalHeap)
    (outside : x ∉ modified c) : final x = s x := by
  obtain ⟨n, trace⟩ := trace
  exact unchanged_trace trace ⟨rfl, outside⟩

theorem Total.record (safe : Total post state heap) :
    Total (fun result final => post result final ∧ LocalSteps state heap (.done result) final) state heap := by
  induction safe with
  | done hp => exact .done ⟨hp, 0, .refl⟩
  | step progress successors ih =>
    refine .step progress ?_
    intro next final step
    apply (ih next final step).mono
    rintro result last ⟨hp, n, trace⟩
    exact ⟨hp, n+1, .cons step trace⟩

theorem valid_consequence (pre : Entails P P') (valid : Valid scale fs env ctx P' c Q' R')
    (post : Entails Q' Q) (ret : ∀ values r, R' values r → R values r) :
    Valid scale fs env ctx P c Q R := by
  intro s owned frame total heap joined concrete hp
  apply (valid s owned frame total heap joined concrete (pre s owned hp)).mono
  rintro result final ⟨owned', total', joined', concrete', budget, hp⟩
  refine ⟨owned', total', joined', concrete', budget, ?_⟩
  cases result with
  | normal s' => exact post s' owned' hp
  | returned values => exact ret values owned' hp

theorem valid_frame (stable : Stable (modified c) F)
    (valid : Valid scale fs env ctx P c Q R) :
    Valid scale fs env ctx (star scale P F) c (star scale Q F)
      (fun values r => ∃ owned retained, Resource.Join scale owned retained r ∧
        R values owned ∧ ∃ s, F s retained) := by
  intro s owned frame total heap joined concrete hp
  obtain ⟨active, retained, split, ha, hf⟩ := hp
  obtain ⟨wholeFrame, frameJoin, activeJoin⟩ := Resource.join_assoc split joined
  apply (valid s active wholeFrame total heap activeJoin concrete ha).record.mono
  rintro result final ⟨⟨active', total', activeJoin', concrete', budget, hp⟩, trace⟩
  obtain ⟨owned', split', joined'⟩ := Resource.join_assoc
    (Resource.join_comm frameJoin) (Resource.join_comm activeJoin')
  have inner := Resource.join_comm split'
  have outer := Resource.join_comm joined'
  refine ⟨owned', total', outer, concrete', ?_, ?_⟩
  · have before := split.credits
    have after := inner.credits
    omega
  · cases result with
    | normal final =>
      refine ⟨active', retained, inner, hp, stable s final retained ?_ hf⟩
      intro x outside
      exact (locals_unchanged trace outside).symm
    | returned values => exact ⟨active', retained, inner, hp, s, hf⟩

theorem Total.callFrame (safe : Total (fun result heap => match result with
    | .normal _ => False
    | .returned values => values.map Value.type = outputs.map Parameter.type ∧
        post (.normal (caller.bind destinations values)) heap) active heap) :
    Total post (.callFrame active caller destinations outputs) heap := by
  induction safe with
  | @done result heap hp =>
    cases result with
    | normal _ => exact False.elim hp
    | returned values =>
      refine .step ⟨_, _, .callReturn hp.1⟩ ?_
      intro next final step
      cases step with
      | callReturn _ => exact .done hp.2
      | callReturnFault fault => exact False.elim (fault hp.1)
      | callStep inner => cases inner
  | @step active heap progress successors ih =>
    obtain ⟨next, final, step⟩ := progress
    refine .step ⟨_, _, .callStep step⟩ ?_
    intro next' final' outer
    cases outer with
    | callStep inner => exact ih _ _ inner
    | callReturn _ => cases step
    | callReturnFault _ => cases step
    | callFallthrough => cases step
    | callAbort => cases step

theorem valid_call (contracts : FunctionsValid scale fs)
    (lookup : Functions.resolve fs name = some (f, prior))
    (arity : destinations.length = f.signature.outputs.length)
    (distinct : destinations.Nodup) (host : f.domain = .host) :
    Valid scale fs env ctx
      (fun s r => ∃ inputs : InputValues f.signature,
        evalArgs s args ctx = some inputs.toList ∧ f.contract.pre inputs r ∧
        ∀ outputs r', f.contract.post inputs outputs r' →
          Q (s.bind destinations outputs.toList) r')
      (.call destinations name args) Q R := by
  intro s owned frame total heap joined concrete hp
  obtain ⟨inputs, eval, pre, post⟩ := hp
  refine .step ⟨_, _, .call lookup eval inputs.types arity distinct host⟩ ?_
  intro next final step
  cases step with
  | call found actual types _ _ _ =>
    obtain ⟨rfl, rfl⟩ := Prod.mk.inj (Option.some.inj (lookup.symm.trans found))
    cases Option.some.inj (eval.symm.trans actual)
    apply Total.callFrame
    apply (contracts _ _ _ lookup inputs owned frame total heap joined concrete pre).mono
    rintro result final ⟨owned', total', joined', concrete', budget, outcome⟩
    cases result with
    | normal _ => exact False.elim outcome
    | returned values =>
      obtain ⟨outputs, rfl, hp⟩ := outcome
      exact ⟨outputs.types, owned', total', joined', concrete', budget, post outputs owned' hp⟩
  | callFault fault =>
    exact False.elim (fault ⟨f, prior, inputs.toList, lookup, eval, inputs.types, arity, distinct, host⟩)

/-- Total soundness of the document's standalone sequential fragment. -/
theorem Derives.sequential_sound (proof : Derives scale table thread fs env ctx P c Q R)
    (sequential : BarrierFree c) (contracts : FunctionsValid scale fs) : Valid scale fs env ctx P c Q R := by
  induction proof with
  | skip => exact valid_skip
  | assign => exact valid_assign
  | read _ => exact valid_read
  | write => exact valid_write
  | seq _ _ ihFirst ihSecond =>
    exact valid_seq (ihFirst sequential.1) (ihSecond sequential.2)
  | branch eval _ _ ihYes ihNo =>
    exact valid_branch eval (ihYes sequential.1) (ihNo sequential.2)
  | loop eval budget _ ih => exact valid_loop eval budget (ih sequential)
  | ret => exact valid_ret
  | call lookup arity distinct host => exact valid_call contracts lookup arity distinct host
  | consequence pre _ post ret ih => exact valid_consequence pre (ih sequential) post ret
  | frame stable _ _ ih => exact valid_frame stable (ih sequential)
  | existsRule P Q R _ ih =>
    intro s owned frame total heap joined concrete hp
    obtain ⟨z, hz⟩ := hp
    apply (ih z sequential s owned frame total heap joined concrete hz).mono
    rintro result final ⟨owned', total', joined', concrete', budget, post⟩
    refine ⟨owned', total', joined', concrete', budget, ?_⟩
    cases result <;> exact ⟨z, post⟩
  | barrier => exact False.elim sequential

theorem no_functions_valid (scale : PermissionScale) : FunctionsValid scale [] := by
  intro name f prior lookup
  simp [Functions.resolve] at lookup

end CatenaLean
