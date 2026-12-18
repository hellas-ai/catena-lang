import CatenaLean.Stdlib.Proofs.Contracts

namespace CatenaLean

/-- A conflicting pair of enabled accesses in any active parallel region.
Nested regions and execution frames are included; equal runtime thread states
still count as distinct participants when they occupy distinct list positions. -/
inductive Races : ThreadState → Prop where
  | conflict (shape : blocks.flatten = before ++ writer :: (between ++ reader :: after))
      (write : EnabledAccess writer address true)
      (access : EnabledAccess reader address writing) : Races (.parallel blocks caller)
  | conflictReverse (shape : blocks.flatten = before ++ reader :: (between ++ writer :: after))
      (access : EnabledAccess reader address reading)
      (write : EnabledAccess writer address true) : Races (.parallel blocks caller)
  | nested (member : active ∈ blocks.flatten) (race : Races active) : Races (.parallel blocks caller)
  | sequence : Races active → Races (.sequence active fs c env ctx)
  | call : Races active → Races (.callFrame active caller destinations outputs)
  | shared : Races active → Races (.sharedScope cells active)

/-- No reachable configuration contains conflicting accesses. -/
def RaceFree (state : ThreadState) (heap : Heap) : Prop :=
  ∀ n next final, LocalTrace n state heap next final → ¬ Races next

namespace RaceFree

theorem current (safe : RaceFree state heap) : ¬ Races state := safe 0 state heap .refl

theorem advance (safe : RaceFree state heap) (step : LocalStep state heap next final) :
    RaceFree next final := by
  intro n last result trace
  exact safe (n+1) last result (.cons step trace)

theorem step (current : ¬ Races state)
    (successors : ∀ next final, LocalStep state heap next final → RaceFree next final) :
    RaceFree state heap := by
  intro n last final trace
  cases trace with
  | refl => exact current
  | cons first rest => exact successors _ _ first _ _ _ rest

theorem done : RaceFree (.done result) heap := by
  apply step (by intro h; cases h)
  intro _ _ h; cases h

private theorem kernel_current (kernel : state.Kernel) : ¬ Races state := by
  intro race
  induction race <;> simp_all [ThreadState.Kernel]

theorem kernel (held : state.Kernel) : RaceFree state heap := by
  intro n next final trace
  induction trace with
  | refl => exact kernel_current held
  | cons first rest ih => exact ih (first.kernel held)

theorem sequence (total : Total post active heap) (safe : RaceFree active heap)
    (next : ∀ s final, post (.normal s) final → RaceFree (.run fs c s env ctx) final) :
    RaceFree (.sequence active fs c env ctx) heap := by
  induction total with
  | done hp =>
    apply step (by intro race; cases race with | sequence inner => cases inner)
    intro _ _ transition
    cases transition with
    | sequenceStep inner => cases inner
    | sequenceDone => exact next _ _ hp
    | sequenceReturn => exact done
  | step progress successors ih =>
    apply step (by intro race; cases race with | sequence inner => exact safe.current inner)
    intro _ _ transition
    cases transition with
    | sequenceStep inner => exact ih _ _ inner (safe.advance inner)
    | sequenceDone => obtain ⟨_, _, h⟩ := progress; cases h
    | sequenceReturn => obtain ⟨_, _, h⟩ := progress; cases h
    | sequenceAbort => obtain ⟨_, _, h⟩ := progress; cases h

theorem abort : RaceFree .abort heap := by
  apply step (by intro h; cases h)
  intro _ _ h; cases h

theorem shared (safe : RaceFree active heap) : RaceFree (.sharedScope cells active) heap := by
  intro n next final trace
  induction n generalizing active heap next final with
  | zero => cases trace; intro race; cases race with | shared inner => exact safe.current inner
  | succ n ih =>
    cases trace with
    | cons first rest =>
      cases first with
      | sharedStep inner => exact ih (safe.advance inner) _ _ rest
      | sharedDone => exact done _ _ _ rest
      | sharedAbort => exact abort _ _ _ rest

private theorem singleton_current (safe : ¬ Races active) : ¬ Races (.parallel [[active]] caller) := by
  intro race
  cases race with
  | conflict shape _ _ | conflictReverse shape _ _ =>
    have len := congrArg List.length shape
    simp at len
    omega
  | nested member inner =>
    simp only [List.flatten_cons, List.flatten_nil, List.append_nil, List.mem_cons, List.not_mem_nil, or_false] at member
    exact safe (member ▸ inner)

private theorem singleton_split {a b : α} {xs ys : List α}
    (eq : [a] = xs ++ b :: ys) : xs = [] ∧ a = b ∧ ys = [] := by
  cases xs with
  | nil => simpa using eq
  | cons x xs =>
    have len := congrArg List.length eq
    simp at len

theorem singleton (total : Total post active heap) (safe : RaceFree active heap) :
    RaceFree (.parallel [[active]] caller) heap := by
  induction total with
  | @done result heap hp =>
    apply step (singleton_current safe.current)
    intro next final step
    generalize shape : [[ThreadState.done result]] = threads at step
    cases step with
    | parallelThread before after left right inner =>
      obtain ⟨rfl, eq, rfl⟩ := singleton_split shape
      obtain ⟨rfl, eq, rfl⟩ := singleton_split eq
      cases eq
      cases inner
    | parallelRelease before after offers ne ne' =>
      obtain ⟨rfl, rfl, rfl⟩ := singleton_split shape
      cases offers with
      | cons offer rest => cases offer
    | parallelAbort before after left right =>
      obtain ⟨rfl, eq, rfl⟩ := singleton_split shape
      obtain ⟨rfl, eq, rfl⟩ := singleton_split eq
      cases eq
    | parallelDone results => exact done
  | @step active heap progress successors ih =>
    obtain ⟨next, final, advance⟩ := progress
    apply step (singleton_current safe.current)
    intro next' final' step
    generalize shape : [[active]] = threads at step
    cases step with
    | parallelThread before after left right inner =>
      obtain ⟨rfl, eq, rfl⟩ := singleton_split shape
      obtain ⟨rfl, eq, rfl⟩ := singleton_split eq
      cases eq
      exact ih _ _ inner (safe.advance inner)
    | parallelRelease before after offers ne ne' =>
      obtain ⟨rfl, rfl, rfl⟩ := singleton_split shape
      cases offers with
      | cons offer rest => exact False.elim (offer.no_step advance)
    | parallelAbort before after left right =>
      obtain ⟨rfl, eq, rfl⟩ := singleton_split shape
      obtain ⟨rfl, eq, rfl⟩ := singleton_split eq
      cases eq
      cases advance
    | parallelDone results =>
      cases results with
      | nil => cases shape
      | cons block rest =>
        cases block with
        | nil => cases shape
        | cons result tail =>
          simp only [List.map_cons, List.cons.injEq] at shape
          have eq := shape.1.1
          cases eq
          cases advance

/-- Sequential execution can call only the external functions in the fixed environment. -/
private def Sequential : ThreadState → Prop
  | .run fs c _ _ _ => BarrierFree c ∧ ∀ f ∈ fs, f.implementation = .external
  | .sequence active fs c _ _ => Sequential active ∧ BarrierFree c ∧ ∀ f ∈ fs, f.implementation = .external
  | .invoke f _ _ => f.implementation = .external
  | .callFrame active _ _ _ => Sequential active
  | .done _ | .abort => True
  | _ => False

private theorem sequential_step (transition : LocalStep state heap next final)
    (held : Sequential state) : Sequential next := by
  induction transition <;> simp_all [Sequential, BarrierFree]
  case call lookup _ _ _ _ _ => exact held _ (Functions.resolve_mem lookup)

private theorem sequential_current (held : Sequential state) : ¬ Races state := by
  intro race
  induction race <;> simp_all [Sequential]

theorem sequential (fragment : BarrierFree c)
    (external : ∀ f ∈ fs, f.implementation = .external) :
    RaceFree (.run fs c s env ctx) heap := by
  have held : Sequential (.run fs c s env ctx) := ⟨fragment, external⟩
  intro n next final trace
  generalize ThreadState.run fs c s env ctx = state at trace held
  induction trace with
  | refl => exact sequential_current held
  | cons first rest ih => exact ih (sequential_step first held)

end RaceFree

private theorem GridWitness.no_races (g : GridWitness scale table grid Q R bound frame) :
    ¬ Races (.parallel g.states caller) := by
  have states : g.states.flatten = (g.blocks.flatMap BlockWitness.participants).map Participant.state := by
    simp only [GridWitness.states, List.flatMap_def, List.map_flatten, List.map_map]
    rfl
  intro race
  cases race with
  | conflict shape write access =>
    rw [states] at shape
    obtain ⟨left, writer, tail, eq, hl, hw, ht⟩ := List.map_split_at shape
    obtain ⟨middle, reader, right, eq', hm, hr, hright⟩ := List.map_split_at ht
    apply g.race_free (before := left) (writer := writer) (between := middle) (reader := reader) (after := right)
    · simpa [eq', List.append_assoc] using eq
    · simpa [hw] using write
    · simpa [hr] using access
  | conflictReverse shape access write =>
    rw [states] at shape
    obtain ⟨left, reader, tail, eq, hl, hr, ht⟩ := List.map_split_at shape
    obtain ⟨middle, writer, right, eq', hm, hw, hright⟩ := List.map_split_at ht
    apply g.race_free_reverse (before := left) (reader := reader) (between := middle) (writer := writer) (after := right)
    · simpa [eq', List.append_assoc] using eq
    · simpa [hr] using access
    · simpa [hw] using write
  | nested member inner =>
    rw [states] at member
    obtain ⟨p, _, rfl⟩ := List.mem_map.mp member
    exact (RaceFree.kernel p.proof.kernel (heap := ⟨[], fun _ => 0⟩)).current inner

/-- The paper's ownership invariant excludes races along every grid execution. -/
theorem GridWitness.execution_race_free (g : GridWitness scale table grid Q R bound frame)
    (valid : table.Valid scale grid) (nonempty : 0 < grid.threadsPerBlock)
    (free : frame.TokenFree) (concrete : g.total.memory.Realizes heap) :
    RaceFree (.parallel g.states caller) heap := by
  intro n next final trace
  induction n generalizing g heap next final with
  | zero => cases trace; exact g.no_races
  | succ n ih =>
    cases trace with
    | cons first rest =>
      rcases g.preservation valid nonempty free concrete first with ⟨rfl, rfl, _⟩ |
          ⟨g', rfl, concrete', _, _⟩
      · exact RaceFree.done _ _ _ rest
      · exact ih g' concrete' _ _ rest

/-- A launch certificate retains the ownership evidence needed for race freedom. -/
theorem KernelCertificate.race_free
    (certificate : KernelCertificate scale fs env grid body caller owned Q)
    (bounded : grid.Bounded) (joined : Resource.Join scale owned frame total)
    (concrete : total.memory.Realizes heap) :
    RaceFree (.parallel (grid.threads fs body caller env) caller) heap := by
  obtain ⟨combined, joined', memory, credits⟩ := joined.with_tokens certificate.summed.valid
    (by rw [certificate.ownership]; exact (Resource.eraseTokens_eq
      (by rw [← certificate.ownership]; exact Resource.eraseTokens_free _)).symm)
  let g : GridWitness scale certificate.table grid certificate.normal certificate.returned
      certificate.bound frame.eraseTokens :=
    ⟨certificate.initial, certificate.layout, combined,
      certificate.summed.append (.cons (Resource.join_empty joined'.rightValid) .nil) joined'⟩
  have nonempty : 0 < grid.threadsPerBlock := by
    have h := bounded
    simp [Grid.Bounded, Grid.valid] at h
    exact h.1.2
  have safe := g.execution_race_free certificate.tableValid nonempty
    (Resource.eraseTokens_free frame) (by simpa [g, memory] using concrete) (caller := caller)
  simpa only [g, GridWitness.states, certificate.states] using safe

/-- Race exclusion under the same entry-resource interpretation as `Valid`. -/
def RaceValid (scale : PermissionScale) (fs : Functions) (env : MemoryEnv)
    (ctx : Option ThreadContext) (P : Assertion) (c : Stmt) : Prop :=
  ∀ s owned frame total heap, Resource.Join scale owned frame total →
    total.memory.Realizes heap → P s owned → RaceFree (.run fs c s env ctx) heap

private theorem race_allocatedParallelFor
    (prepare : AllocatedLaunch scale fs env name body declarations P Q) :
    RaceValid scale fs env ctx P (.parallelFor name body declarations) := by
  intro s owned frame total heap joined concrete pre
  obtain ⟨nonempty, prepare⟩ := prepare
  obtain ⟨grid, sizes, lookup, bounded, sizesEq, unique, certificates⟩ := prepare s owned pre
  apply RaceFree.step (by intro h; cases h)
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
    exact (certificate.race_free bounded
      (Resource.allocate_join joined absent) (Resource.allocate_realizes concrete)).shared

/-- Whole-program race freedom follows from the rule derivation. External calls
are fixed by the consumer; producer-defined native implementations are excluded. -/
theorem CommandDerives.race_free (proof : CommandDerives scale fs env ctx P c Q R)
    (external : ∀ f ∈ fs, f.implementation = .external)
    (contracts : FunctionsValid scale fs) : RaceValid scale fs env ctx P c := by
  induction proof with
  | sequential fragment proof =>
    intro s owned frame total heap joined concrete held
    exact RaceFree.sequential fragment external
  | parallelFor prepare =>
    intro s owned frame total heap joined concrete held
    obtain ⟨grid, lookup, bounded, ⟨certificate⟩⟩ := prepare s owned held
    apply RaceFree.step (by intro h; cases h)
    intro next final step
    cases step with
    | parallelLaunch actual valid =>
      have same := Value.grid.inj (lookup.symm.trans actual)
      subst same
      exact certificate.race_free bounded joined concrete
    | parallelAllocate _ _ nonempty => exact False.elim (nonempty rfl)
    | parallelFault invalid => exact False.elim (invalid ⟨grid, [], lookup, bounded, rfl⟩)
  | singletonParallelFor prepare body ih =>
    intro s owned frame total heap joined concrete held
    have lookup := prepare s owned held
    apply RaceFree.step (by intro h; cases h)
    intro next final step
    cases step with
    | parallelLaunch actual bounded =>
      have eq := Value.grid.inj (lookup.symm.trans actual)
      cases eq
      have totalBody := (body s).sound contracts s owned frame total heap joined concrete ⟨rfl, held⟩
      have safe := ih s s owned frame total heap joined concrete ⟨rfl, held⟩
      simpa [Grid.threads, List.finRange] using safe.singleton totalBody (caller := s)
    | parallelAllocate _ _ ne => exact False.elim (ne rfl)
    | parallelFault invalid => exact False.elim (invalid ⟨⟨1, 1⟩, [], lookup, rfl, rfl⟩)
  | allocatedParallelFor prepare => exact race_allocatedParallelFor prepare
  | seq first second ihFirst ihSecond =>
    intro s owned frame total heap joined concrete held
    apply RaceFree.step (by intro h; cases h)
    intro next final step
    cases step
    apply RaceFree.sequence (first.sound contracts s owned frame total heap joined concrete held)
      (ihFirst s owned frame total heap joined concrete held)
    rintro state middle ⟨owned', total', joined', concrete', _, held'⟩
    exact ihSecond state owned' frame total' middle joined' concrete' held'
  | branch evaluates yes no ihYes ihNo =>
    intro s owned frame total heap joined concrete held
    obtain ⟨value, evaluated⟩ := evaluates s owned held
    apply RaceFree.step (by intro h; cases h)
    intro next final step
    cases step with
    | ifTrue condition => exact ihYes s owned frame total heap joined concrete ⟨held, condition⟩
    | ifFalse condition => exact ihNo s owned frame total heap joined concrete ⟨held, condition⟩
    | ifFault absent => simp [evaluated] at absent
  | @loop ctx J e P body R evaluates budget proof ihBody =>
    intro s owned frame total heap joined concrete held
    generalize hbudget : owned.credits = n
    induction n using Nat.strongRecOn generalizing s owned total heap with
    | ind n ih =>
      obtain ⟨value, evaluated⟩ := evaluates s owned held
      apply RaceFree.step (by intro h; cases h)
      intro next final step
      cases step with
      | whileFalse condition => exact RaceFree.done
      | whileFault absent => simp [evaluated] at absent
      | whileTrue condition =>
        obtain ⟨rest, valid, hrest, hm, hu, hw, hk⟩ := consume_credit (budget s owned ⟨held, condition⟩)
        have restEq : rest = { owned with credits := owned.credits - 1 } := by
          cases rest; cases owned; simp_all
        have joined' := Resource.consume_credit joined (by omega)
        rw [← restEq] at joined'
        apply RaceFree.sequence (proof.sound contracts s rest frame _ heap joined' concrete hrest)
          (ihBody s rest frame _ heap joined' concrete hrest)
        rintro state middle ⟨owned', total', joined'', concrete', budget', held'⟩
        exact ih owned'.credits (by omega) state owned' total' middle joined'' concrete' held' rfl
  | consequence pre proof post ret ih =>
    intro s owned frame total heap joined concrete held
    exact ih s owned frame total heap joined concrete (pre s owned held)
  | frame stable proof ih =>
    intro s owned frame total heap joined concrete held
    obtain ⟨active, retained, split, ha, hf⟩ := held
    obtain ⟨wholeFrame, frameJoin, activeJoin⟩ := Resource.join_assoc split joined
    exact ih s active wholeFrame total heap activeJoin concrete ha
  | existsRule P Q R proof ih =>
    intro s owned frame total heap joined concrete held
    obtain ⟨z, held⟩ := held
    exact ih z s owned frame total heap joined concrete held

end CatenaLean

