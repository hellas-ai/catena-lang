import CatenaLean.Logic.Soundness

namespace CatenaLean

/-- Local collective proof fragment. External calls carry their contract proof;
launch composition is handled by CommandDerives. -/
def KernelFragment (c : Stmt) (fs : Functions := []) : Prop :=
  match c with
  | .call _ name _ => ∃ f prior, fs.resolve name = some (f, prior) ∧
      f.implementation = .external ∧ ExternalContractValid f
  | .memAlloc .. | .memFree .. | .parallelFor .. => False
  | .seq a b | .ifThenElse _ a b => KernelFragment a fs ∧ KernelFragment b fs
  | .whileDo _ body => KernelFragment body fs
  | _ => True

/-- A derivation for a suspended thread, including its sequence continuations. -/
inductive ThreadProof (scale : PermissionScale) (table : BarrierTable) (thread : ThreadKey) :
    ThreadState → Resource → Assertion → ReturnAssertion → Prop where
  | externalCall (implementation : f.implementation = .external)
      (progress : ∃ values, f.Allows args values) (noFault : ¬ f.Fails args)
      (post : ∀ values, f.Allows args values →
        values.map Value.type = outputs.map Parameter.type ∧ Q (caller.bind destinations values) owned) :
      ThreadProof scale table thread (.callFrame (.invoke f prior args) caller destinations outputs) owned Q R
  | returnedCall (types : values.map Value.type = outputs.map Parameter.type)
      (post : Q (caller.bind destinations values) owned) :
      ThreadProof scale table thread (.callFrame (.done (.returned values)) caller destinations outputs) owned Q R
  | run (fragment : KernelFragment c fs)
      (proof : Derives scale table thread fs env ctx P c Q R) (pre : P s owned) :
      ThreadProof scale table thread (.run fs c s env ctx) owned Q R
  | normal (post : Q s owned) :
      ThreadProof scale table thread (.done (.normal s)) owned Q R
  | returned (post : R values owned) :
      ThreadProof scale table thread (.done (.returned values)) owned Q R
  | sequence (active : ThreadProof scale table thread state owned P R)
      (fragment : KernelFragment c fs)
      (next : Derives scale table thread fs env ctx P c Q R) :
      ThreadProof scale table thread (.sequence state fs c env ctx) owned Q R

theorem ThreadProof.consequence
    (proof : ThreadProof scale table thread state owned P R)
    (post : Entails P Q) (ret : ∀ values r, R values r → S values r) :
    ThreadProof scale table thread state owned Q S := by
  induction proof generalizing Q S with
  | externalCall impl progress noFault hp =>
    exact .externalCall impl progress noFault (fun vs h => ⟨(hp vs h).1, post _ _ (hp vs h).2⟩)
  | returnedCall types hp => exact .returnedCall types (post _ _ hp)
  | run fragment body pre =>
    exact .run fragment (.consequence (fun _ _ h => h) body post ret) pre
  | normal hp => exact .normal (post _ _ hp)
  | returned hp => exact .returned (ret _ _ hp)
  | sequence active fragment next ih =>
    exact .sequence (ih (fun _ _ h => h) ret) fragment
      (.consequence (fun _ _ h => h) next post ret)

/-- Variables still assignable by a thread in the kernel fragment. -/
def ThreadState.modified : ThreadState → List Var
  | .callFrame _ _ destinations _ => destinations
  | .run _ c _ _ _ => CatenaLean.modified c
  | .sequence active _ c _ _ => active.modified ++ CatenaLean.modified c
  | _ => []

/-- Facts about a thread's current locals; early returns retain a logical witness. -/
def ThreadState.Holds (P : State → Prop) : ThreadState → Prop
  | .callFrame _ s _ _ => P s
  | .run _ _ s _ _ => P s
  | .sequence active _ _ _ _ => active.Holds P
  | .done (.normal s) => P s
  | .done (.returned _) | .abort => ∃ s, P s
  | _ => False

def ThreadState.BarrierFree : ThreadState → Prop
  | .invoke .. => True
  | .callFrame active _ _ _ => active.BarrierFree
  | .run _ c _ _ _ => CatenaLean.BarrierFree c
  | .sequence active _ c _ _ => active.BarrierFree ∧ CatenaLean.BarrierFree c
  | .done _ | .abort => True
  | _ => False

theorem Stable.subset (stable : Stable variables F) (subset : smaller ⊆ variables) :
    Stable smaller F := by
  intro s s' r agree pre
  exact stable s s' r (fun x outside => agree x (fun h => outside (subset h))) pre

/-- Framing applies to residual derivations, not only to source statements. -/
theorem ThreadProof.frame
    (proof : ThreadProof scale table thread state owned Q R)
    (joined : Resource.Join scale owned retained total)
    (stable : Stable state.modified F)
    (tokens : state.BarrierFree ∨ TokenFree F)
    (held : state.Holds (fun s => F s retained)) :
    ThreadProof scale table thread state total (star scale Q F)
      (fun values r => ∃ owned retained, Resource.Join scale owned retained r ∧
        R values owned ∧ ∃ s, F s retained) := by
  induction proof with
  | externalCall impl progress noFault post =>
    apply ThreadProof.externalCall impl progress noFault
    intro vs allowed
    obtain ⟨types, hp⟩ := post vs allowed
    exact ⟨types, _, _, joined, hp,
      stable _ _ _ (fun x outside => (State.bind_unchanged outside).symm) held⟩
  | returnedCall types post =>
    exact .returnedCall types ⟨_, _, joined, post,
      stable _ _ _ (fun x outside => (State.bind_unchanged outside).symm) held⟩
  | run fragment body pre =>
    exact .run fragment (.frame stable tokens body) ⟨_, _, joined, pre, held⟩
  | normal post => exact .normal ⟨_, _, joined, post, held⟩
  | returned post => exact .returned ⟨_, _, joined, post, held⟩
  | sequence active fragment next ih =>
    have firstStable : Stable _ F := stable.subset (List.subset_append_left _ _)
    have nextStable : Stable _ F := stable.subset (List.subset_append_right _ _)
    have firstTokens : _ ∨ TokenFree F := tokens.imp And.left id
    have nextTokens : _ ∨ TokenFree F := tokens.imp And.right id
    exact .sequence (ih joined firstStable firstTokens held) fragment (.frame nextStable nextTokens next)

/-- Runtime states for the collective proof strategy, including external call frames. -/
def ThreadState.Kernel : ThreadState → Prop
  | .run fs c _ _ _ => KernelFragment c fs
  | .sequence active fs c _ _ => active.Kernel ∧ KernelFragment c fs
  | .invoke f _ _ => f.implementation = .external
  | .callFrame active _ _ _ => active.Kernel
  | .done _ | .abort => True
  | _ => False

theorem ThreadProof.kernel (proof : ThreadProof scale table thread state owned Q R) :
    state.Kernel := by
  induction proof with
  | externalCall impl _ _ _ => exact impl
  | returnedCall => trivial
  | run fragment _ _ => exact fragment
  | normal | returned => trivial
  | sequence _ fragment _ ih => exact ⟨ih, fragment⟩

theorem LocalStep.kernel (step : LocalStep state heap next final) (kernel : state.Kernel) :
    next.Kernel := by
  induction step <;> simp_all [ThreadState.Kernel, KernelFragment]

/-- Allocation occurs outside the kernel's fixed-heap execution. -/
theorem LocalStep.preservesDomain (step : LocalStep state heap next final)
    (kernel : state.Kernel) : final.domain = heap.domain := by
  induction step <;> simp_all [ThreadState.Kernel, KernelFragment]
  all_goals first | assumption | exact Heap.write_domain (by assumption)

theorem LocalStep.modified_subset (step : LocalStep state heap next final)
    (kernel : state.Kernel) : next.modified ⊆ state.modified := by
  induction step with
  | sequenceStep inner ih =>
    intro x member
    rcases List.mem_append.mp member with left | right
    · exact List.mem_append_left _ (ih kernel.1 left)
    · exact List.mem_append_right _ right
  | _ => simp_all [ThreadState.Kernel, KernelFragment, ThreadState.modified,
      modified, List.subset_def, List.mem_append]

theorem LocalStep.holds (step : LocalStep state heap next final)
    (kernel : state.Kernel) (stable : Stable state.modified F)
    (held : state.Holds (fun s => F s retained)) :
    next.Holds (fun s => F s retained) := by
  induction step with
  | assign eval =>
    apply stable _ _ retained _ held
    intro y outside
    simp only [ThreadState.modified, modified, List.mem_singleton] at outside
    exact (State.update_other _ _ _ _ outside).symm
  | read loc read =>
    apply stable _ _ retained _ held
    intro y outside
    simp only [ThreadState.modified, modified, List.mem_singleton] at outside
    exact (State.update_other _ _ _ _ outside).symm
  | callReturn _ =>
    exact stable _ _ retained (fun _ outside => (State.bind_unchanged outside).symm) held
  | sequenceStep inner ih =>
    exact ih kernel.1 (stable.subset (List.subset_append_left _ _)) held
  | _ =>
    simp_all only [ThreadState.Kernel, KernelFragment, ThreadState.Holds]
    all_goals first | assumption | exact ⟨_, held⟩


/-- One work credit is consumed precisely when the active loop takes its body. -/
def ThreadState.loopCost : ThreadState → Nat
  | .run _ (.whileDo guard _) s _ ctx => if guard.eval s ctx = some true then 1 else 0
  | .sequence active _ _ _ _ | .callFrame active _ _ _ => active.loopCost
  | _ => 0

theorem LocalStep.barrierFree (step : LocalStep state heap next final)
    (kernel : state.Kernel) (free : state.BarrierFree) : next.BarrierFree := by
  induction step <;> simp_all [ThreadState.Kernel, KernelFragment,
    ThreadState.BarrierFree, BarrierFree]

/-- F.1: every certified source command can step or offer a barrier in any frame. -/
theorem Derives.local_progress {frame : Resource}
    (proof : Derives scale table thread fs env ctx P c Q R)
    (fragment : KernelFragment c fs)
    (joined : Resource.Join scale owned frame total) (concrete : total.memory.Realizes heap)
    (pre : P s owned) :
    (∃ next final, LocalStep (.run fs c s env ctx) heap next final) ∨
    (∃ label next, Offers (.run fs c s env ctx) label next) := by
  induction proof generalizing owned frame total with
  | skip => exact .inl ⟨_, _, .skip⟩
  | assign =>
    obtain ⟨value, eval, _⟩ := pre
    exact .inl ⟨_, _, .assign eval⟩
  | @read share address byte x loc ret valid =>
    obtain ⟨cell, location⟩ := pre
    have found : owned.memory address = some ⟨byte, share⟩ := by
      rw [cell]; simp [OwnedMemory.singleton]
    exact .inl ⟨_, _, local_read_progress joined concrete found location⟩
  | @write address old loc valueExpr byte ret =>
    obtain ⟨cell, location, value⟩ := pre
    have found : owned.memory address = some ⟨old, scale.denominator⟩ := by
      rw [cell]; simp [OwnedMemory.singleton]
    obtain ⟨final, step, _⟩ := local_write_progress joined concrete found location value
    exact .inl ⟨_, final, step⟩
  | seq => exact .inl ⟨_, _, .seq⟩
  | branch evaluates =>
    obtain ⟨value, eval⟩ := evaluates _ _ pre
    cases value
    · exact .inl ⟨_, _, .ifFalse eval⟩
    · exact .inl ⟨_, _, .ifTrue eval⟩
  | loop evaluates =>
    obtain ⟨value, eval⟩ := evaluates _ _ pre
    cases value
    · exact .inl ⟨_, _, .whileFalse eval⟩
    · exact .inl ⟨_, _, .whileTrue eval⟩
  | ret =>
    obtain ⟨values, eval, _⟩ := pre
    exact .inl ⟨_, _, .ret eval⟩
  | call lookup arity distinct host =>
    obtain ⟨inputs, eval, _, _⟩ := pre
    exact .inl ⟨_, _, .call lookup eval inputs.types arity distinct host⟩
  | consequence implies _ _ _ ih => exact ih fragment joined concrete (implies _ _ pre)
  | frame stable tokens body ih =>
    obtain ⟨active, retained, split, ha, _⟩ := pre
    obtain ⟨rest, _, join⟩ := Resource.join_assoc split joined
    exact ih fragment join concrete ha
  | existsRule _ _ _ _ ih =>
    obtain ⟨witness, hp⟩ := pre
    exact ih witness fragment joined concrete hp
  | barrier => exact .inr ⟨_, _, .barrier⟩

/-- Offers do not take an ordinary step and cannot occur at a completed thread. -/
theorem Offers.no_step (offer : Offers state label resumed) :
    ¬ LocalStep state heap next final := by
  induction offer generalizing next with
  | barrier => intro step; cases step
  | sequence offer ih =>
    intro step
    cases step with
    | sequenceStep inner => exact ih inner
    | sequenceDone => cases offer
    | sequenceReturn => cases offer
    | sequenceAbort => cases offer
  | call offer ih =>
    intro step
    cases step with
    | callStep inner => exact ih inner
    | callReturn => cases offer
    | callReturnFault => cases offer
    | callFallthrough => cases offer
    | callAbort => cases offer

/-- Runtime continuations preserve the local progress alternative. -/
theorem ThreadProof.progress {frame : Resource}
    (proof : ThreadProof scale table thread state owned Q R)
    (joined : Resource.Join scale owned frame total) (concrete : total.memory.Realizes heap) :
    (∃ result, state = .done result) ∨
    (∃ next final, LocalStep state heap next final) ∨
    (∃ label next, Offers state label next) := by
  induction proof with
  | externalCall impl progress _ _ =>
    obtain ⟨vs, allowed⟩ := progress
    exact .inr (.inl ⟨_, _, .callStep (.invokeExternal impl allowed)⟩)
  | returnedCall types _ => exact .inr (.inl ⟨_, _, .callReturn types⟩)
  | run fragment body pre => exact .inr (body.local_progress fragment joined concrete pre)
  | normal => exact .inl ⟨_, rfl⟩
  | returned => exact .inl ⟨_, rfl⟩
  | sequence active fragment next ih =>
    rcases ih joined with ⟨result, eq⟩ | ⟨next, final, step⟩ | ⟨label, next, offer⟩
    · subst eq
      cases result
      · exact .inr (.inl ⟨_, _, .sequenceDone⟩)
      · exact .inr (.inl ⟨_, _, .sequenceReturn⟩)
    · exact .inr (.inl ⟨_, _, .sequenceStep step⟩)
    · exact .inr (.inr ⟨_, _, .sequence offer⟩)

/-- F.2: an ordinary step retains a derivation for the actual runtime continuation.
The caller frame and thread tokens are unchanged; only While-True spends credit. -/
theorem Derives.local_preservation {frame : Resource}
    (proof : Derives scale table thread fs env ctx P c Q R)
    (fragment : KernelFragment c fs)
    (joined : Resource.Join scale owned frame total) (concrete : total.memory.Realizes heap)
    (pre : P s owned)
    (step : LocalStep (.run fs c s env ctx) heap next final) :
    ∃ owned' total', Resource.Join scale owned' frame total' ∧ total'.memory.Realizes final ∧
      owned'.credits + (ThreadState.run fs c s env ctx).loopCost = owned.credits ∧
      owned'.phases = owned.phases ∧ owned'.sync = owned.sync ∧
      ThreadProof scale table thread next owned' Q R := by
  induction proof generalizing owned frame total next final with
  | skip =>
    cases step
    exact ⟨owned, total, joined, concrete, rfl, rfl, rfl, .normal pre⟩
  | assign =>
    obtain ⟨value, eval, hp⟩ := pre
    cases step with
    | assign actual =>
      cases Option.some.inj (eval.symm.trans actual)
      exact ⟨owned, total, joined, concrete, rfl, rfl, rfl, .normal hp⟩
    | assignFault absent => simp [eval] at absent
  | @read share address byte x loc ret valid =>
    obtain ⟨cell, location⟩ := pre
    have found : owned.memory address = some ⟨byte, share⟩ := by
      rw [cell]; simp [OwnedMemory.singleton]
    obtain ⟨rfl, rfl⟩ := local_read_preservation joined concrete found location step
    exact ⟨owned, total, joined, concrete, rfl, rfl, rfl, .normal ⟨cell, by simp [pure]⟩⟩
  | @write address old loc valueExpr byte ret =>
    obtain ⟨cell, location, value⟩ := pre
    have found : owned.memory address = some ⟨old, scale.denominator⟩ := by
      rw [cell]; simp [OwnedMemory.singleton]
    obtain ⟨rfl, join, realizes⟩ := local_write_preservation joined concrete found location value step
    refine ⟨_, _, join, realizes, rfl, rfl, rfl, .normal ?_⟩
    rw [cell]
    dsimp only [Assertion.owns, pointsTo, Resource.write]
    congr 1
    funext other
    by_cases same : other = address <;> simp [OwnedMemory.update, OwnedMemory.singleton, same]
  | seq first second ihFirst ihSecond =>
    cases step
    exact ⟨owned, total, joined, concrete, rfl, rfl, rfl,
      .sequence (.run fragment.1 first pre) fragment.2 second⟩
  | branch evaluates yes no ihYes ihNo =>
    cases step with
    | ifTrue eval =>
      exact ⟨owned, total, joined, concrete, rfl, rfl, rfl, .run fragment.1 yes ⟨pre, eval⟩⟩
    | ifFalse eval =>
      exact ⟨owned, total, joined, concrete, rfl, rfl, rfl, .run fragment.2 no ⟨pre, eval⟩⟩
    | ifFault absent =>
      obtain ⟨_, eval⟩ := evaluates _ _ pre
      simp [eval] at absent
  | loop evaluates budget body ih =>
    cases step with
    | whileFalse eval =>
      exact ⟨owned, total, joined, concrete, by simp [ThreadState.loopCost, eval],
        rfl, rfl, .normal ⟨pre, eval⟩⟩
    | whileTrue eval =>
      obtain ⟨rest, valid, hp, hm, hu, hw, hk⟩ := consume_credit (budget s owned ⟨pre, eval⟩)
      have restEq : rest = { owned with credits := owned.credits - 1 } := by
        cases rest; cases owned; simp_all
      have join := Resource.consume_credit joined (by omega)
      rw [← restEq] at join
      exact ⟨rest, _, join, concrete, by simp [ThreadState.loopCost, eval]; omega,
        hu.symm, hw.symm, .sequence (.run fragment body hp) fragment
          (.loop evaluates budget body)⟩
    | whileFault absent =>
      obtain ⟨_, eval⟩ := evaluates _ _ pre
      simp [eval] at absent
  | ret =>
    obtain ⟨values, eval, hp⟩ := pre
    cases step with
    | ret actual =>
      cases Option.some.inj (eval.symm.trans actual)
      exact ⟨owned, total, joined, concrete, rfl, rfl, rfl, .returned hp⟩
    | retFault absent => simp [eval] at absent
  | call lookup arity distinct host =>
    obtain ⟨f', prior', found, impl, contract⟩ := fragment
    obtain ⟨rfl, rfl⟩ := Prod.mk.inj (Option.some.inj (lookup.symm.trans found))
    obtain ⟨inputs, eval, hp, post⟩ := pre
    cases step with
    | call found actual _ _ _ _ =>
      obtain ⟨rfl, rfl⟩ := Prod.mk.inj (Option.some.inj (lookup.symm.trans found))
      cases Option.some.inj (eval.symm.trans actual)
      obtain ⟨noFault, ⟨outputs, enabled, allowed⟩, ensures⟩ := contract inputs owned hp
      refine ⟨owned, total, joined, concrete, rfl, rfl, rfl,
        .externalCall impl ⟨outputs.toList, inputs, outputs, rfl, rfl, enabled, allowed⟩ ?_ ?_⟩
      · rintro ⟨actual, eq, fault⟩
        cases Values.toList_injective eq
        exact noFault fault
      · rintro values ⟨actual, outputs, eq, rfl, enabled, allowed⟩
        cases Values.toList_injective eq
        exact ⟨outputs.types, post outputs owned (ensures outputs enabled allowed)⟩
    | callFault fault =>
      exact False.elim (fault ⟨_, _, _, lookup, eval, inputs.types, arity, distinct, host⟩)
  | consequence implies body post ret ih =>
    obtain ⟨owned', total', join, concrete, credits, phases, sync, residual⟩ :=
      ih fragment joined concrete (implies _ _ pre) step
    exact ⟨owned', total', join, concrete, credits, phases, sync, residual.consequence post ret⟩
  | frame stable tokens body ih =>
    obtain ⟨active, retained, split, ha, hf⟩ := pre
    obtain ⟨wholeFrame, frameJoin, activeJoin⟩ := Resource.join_assoc split joined
    obtain ⟨active', total', activeJoin', concrete', credits, phases, sync, residual⟩ :=
      ih fragment activeJoin concrete ha step
    obtain ⟨owned', split', joined'⟩ := Resource.join_assoc
      (Resource.join_comm frameJoin) (Resource.join_comm activeJoin')
    have inner := Resource.join_comm split'
    have outer := Resource.join_comm joined'
    refine ⟨owned', total', outer, concrete', ?_, ?_, ?_, ?_⟩
    · have before := split.credits
      have after := inner.credits
      omega
    · rw [inner.phases.2, split.phases.2, phases]
    · rw [inner.sync.2, split.sync.2, sync]
    · exact residual.frame inner (stable.subset (step.modified_subset fragment))
        (tokens.imp (step.barrierFree fragment) id) (step.holds fragment stable hf)
  | existsRule _ _ _ _ ih =>
    obtain ⟨witness, hp⟩ := pre
    obtain ⟨owned', total', join, concrete, credits, phases, sync, residual⟩ :=
      ih witness fragment joined concrete hp step
    exact ⟨owned', total', join, concrete, credits, phases, sync,
      residual.consequence (fun _ _ hp => ⟨witness, hp⟩) (fun _ _ hp => ⟨witness, hp⟩)⟩
  | barrier => cases step

/-- F.2 through the runtime continuation stack. -/
theorem ThreadProof.preservation {frame : Resource}
    (proof : ThreadProof scale table thread state owned Q R)
    (joined : Resource.Join scale owned frame total) (concrete : total.memory.Realizes heap)
    (step : LocalStep state heap next final) :
    ∃ owned' total', Resource.Join scale owned' frame total' ∧ total'.memory.Realizes final ∧
      owned'.credits + state.loopCost = owned.credits ∧
      owned'.phases = owned.phases ∧ owned'.sync = owned.sync ∧
      ThreadProof scale table thread next owned' Q R := by
  induction proof generalizing frame total heap next final with
  | externalCall impl progress noFault post =>
    cases step with
    | callStep inner =>
      cases inner with
      | invokeDefined defined => simp [impl] at defined
      | invokeExternal _ allowed =>
        exact ⟨_, total, joined, concrete, rfl, rfl, rfl,
          .returnedCall (post _ allowed).1 (post _ allowed).2⟩
      | invokeExternalFault _ fault => exact False.elim (noFault fault)
  | returnedCall types post =>
    cases step with
    | callStep inner => cases inner
    | callReturn _ => exact ⟨_, total, joined, concrete, rfl, rfl, rfl, .normal post⟩
    | callReturnFault fault => exact False.elim (fault types)
  | run fragment body pre => exact body.local_preservation fragment joined concrete pre step
  | normal | returned => cases step
  | sequence active fragment body ih =>
    cases step with
    | sequenceStep inner =>
      obtain ⟨owned', total', join, realizes, credits, phases, sync, residual⟩ :=
        ih joined concrete inner
      exact ⟨owned', total', join, realizes, credits, phases, sync, .sequence residual fragment body⟩
    | sequenceDone =>
      cases active with
      | normal post =>
        exact ⟨_, total, joined, concrete, rfl, rfl, rfl, .run fragment body post⟩
    | sequenceReturn =>
      cases active with
      | returned post =>
        exact ⟨_, total, joined, concrete, rfl, rfl, rfl, .returned post⟩
    | sequenceAbort => cases active

theorem ThreadProof.no_abort (proof : ThreadProof scale table thread .abort owned Q R) : False := by
  cases proof

/-- The ownership shape shared by the barrier's precondition and postcondition. -/
def BarrierAssertion (scale : PermissionScale) (thread : ThreadKey)
    (heap : OwnedMemory → Prop) (label : Nat) (protocol : Protocol) (F : Assertion) : Assertion :=
  star scale (Assertion.owns (memory heap))
    (star scale (Assertion.owns (phase thread label))
      (star scale (Assertion.owns (sync thread protocol)) F))

theorem TokenFree.star (left : TokenFree F) (right : TokenFree G) :
    TokenFree (star scale F G) := by
  rintro s r ⟨a, b, joined, ha, hb⟩
  obtain ⟨ap, as⟩ := left s a ha
  obtain ⟨bp, bs⟩ := right s b hb
  constructor
  · rw [joined.phases.2, ap, bp]; rfl
  · rw [joined.sync.2, as, bs]; rfl

theorem BarrierAssertion.frame :
    star scale (BarrierAssertion scale thread heap label protocol F) G s r ↔
      BarrierAssertion scale thread heap label protocol (star scale F G) s r := by
  constructor
  · intro h
    obtain ⟨a, b, j, ha, hb⟩ := star_assoc.mp h
    obtain ⟨u, v, k, hu, hv⟩ := star_assoc.mp hb
    exact ⟨a, b, j, ha, u, v, k, hu, star_assoc.mp hv⟩
  · rintro ⟨a, b, j, ha, u, v, k, hu, hv⟩
    exact star_assoc.mpr ⟨a, b, j, ha, star_assoc.mpr ⟨u, v, k, hu, star_assoc.mpr hv⟩⟩

/-- Expose the selected row and retain the logical continuation at a source barrier.
The retained assertion can include credits and local facts but no thread tokens. -/
theorem Derives.barrier_view
    (proof : Derives scale table thread fs env ctx P c Q R)
    (pre : P s owned) (offer : Offers (.run fs c s env ctx) label resumed) :
    ∃ row protocol F, table row ∧ row.owner = thread ∧ row.label = label ∧ TokenFree F ∧
      BarrierAssertion scale thread row.input label (label :: protocol) F s owned ∧
      (∀ r, BarrierAssertion scale thread row.output row.nextPhase protocol F s r → Q s r) ∧
      resumed = .done (.normal s) := by
  induction proof generalizing label resumed owned with
  | consequence implies body post ret ih =>
    obtain ⟨row, protocol, F, selected, owner, label, free, hp, cont, eq⟩ :=
      ih (implies _ _ pre) offer
    exact ⟨row, protocol, F, selected, owner, label, free, hp, fun r h => post s r (cont r h), eq⟩
  | @frame c outer P Q R stable tokens body ih =>
    obtain ⟨active, retained, split, ha, hf⟩ := pre
    obtain ⟨row, protocol, F, selected, owner, rowLabel, free, hp, cont, eq⟩ := ih ha offer
    have outerFree : TokenFree outer := by
      rcases tokens with absent | free
      · cases offer
        exact False.elim absent
      · exact free
    refine ⟨row, protocol, _, selected, owner, rowLabel, free.star outerFree,
      BarrierAssertion.frame.mp ⟨active, retained, split, hp, hf⟩, ?_, eq⟩
    intro r hr
    obtain ⟨active', retained', join, hp', hf'⟩ := BarrierAssertion.frame.mpr hr
    exact ⟨active', retained', join, cont active' hp', hf'⟩
  | existsRule _ _ _ _ ih =>
    obtain ⟨witness, hp⟩ := pre
    obtain ⟨row, protocol, F, selected, owner, label, free, hp, cont, eq⟩ := ih witness hp offer
    exact ⟨row, protocol, F, selected, owner, label, free, hp, fun r h => ⟨witness, cont r h⟩, eq⟩
  | barrier selected owner free =>
    cases offer
    obtain ⟨hp, pureFact⟩ := pre
    exact ⟨_, _, _, selected, owner, rfl, free, by simpa [BarrierAssertion, owner] using hp,
      fun r h => ⟨by simpa [BarrierAssertion, owner] using h, pureFact⟩, rfl⟩
  | _ => cases offer

/-- F.3's continuation obligation is derived from the Hoare tree, including all
sequence and frame rules enclosing the offered barrier. -/
theorem ThreadProof.barrier_view
    (proof : ThreadProof scale table thread state owned Q R)
    (offer : Offers state label resumed) :
    ∃ row protocol F s, table row ∧ row.owner = thread ∧ row.label = label ∧ TokenFree F ∧
      BarrierAssertion scale thread row.input label (label :: protocol) F s owned ∧
      (∀ r, BarrierAssertion scale thread row.output row.nextPhase protocol F s r →
        ThreadProof scale table thread resumed r Q R) := by
  induction proof generalizing label resumed with
  | externalCall | returnedCall => cases offer with | call inner => cases inner
  | run fragment body pre =>
    obtain ⟨row, protocol, F, selected, owner, label, free, hp, cont, rfl⟩ :=
      body.barrier_view pre offer
    exact ⟨row, protocol, F, _, selected, owner, label, free, hp, fun r h => .normal (cont r h)⟩
  | normal | returned => cases offer
  | sequence active fragment body ih =>
    cases offer with
    | sequence inner =>
      obtain ⟨row, protocol, F, s, selected, owner, label, free, hp, cont⟩ := ih inner
      exact ⟨row, protocol, F, s, selected, owner, label, free, hp,
        fun r h => .sequence (cont r h) fragment body⟩

/-- An access enabled at the active command, underneath any sequence frames. -/
inductive EnabledAccess : ThreadState → Address → Bool → Prop where
  | read : location.eval env s ctx = some address →
      EnabledAccess (.run fs (.read x location) s env ctx) address false
  | write : location.eval env s ctx = some address →
      EnabledAccess (.run fs (.write location value) s env ctx) address true
  | sequence : EnabledAccess active address write →
      EnabledAccess (.sequence active fs c env ctx) address write

  | callFrame : EnabledAccess active address write →
      EnabledAccess (.callFrame active caller destinations outputs) address write

/-- F.1's ownership obligation for every enabled read or write. -/
theorem Derives.access_owned {write : Bool}
    (proof : Derives scale table thread fs env ctx P c Q R)
    (valid : owned.Valid scale) (pre : P s owned)
    (access : EnabledAccess (.run fs c s env ctx) address write) :
    ∃ byte share, owned.memory address = some ⟨byte, share⟩ ∧
      0 < share ∧ (write = true → share = scale.denominator) := by
  induction proof generalizing owned with
  | @read share addr byte x loc ret shareValid =>
    cases access with
    | read location =>
      obtain ⟨cell, expected⟩ := pre
      have eq := Option.some.inj (expected.symm.trans location)
      subst eq
      refine ⟨byte, share, ?_, shareValid.1, by simp⟩
      rw [cell]
      simp [OwnedMemory.singleton]
  | @write addr old loc val byte ret =>
    cases access with
    | write location =>
      obtain ⟨cell, expected, _⟩ := pre
      have eq := Option.some.inj (expected.symm.trans location)
      subst eq
      refine ⟨old, scale.denominator, ?_, scale.positive, fun _ => rfl⟩
      rw [cell]
      simp [OwnedMemory.singleton]
  | consequence implies _ _ _ ih => exact ih valid (implies _ _ pre) access
  | frame stable tokens body ih =>
    obtain ⟨active, retained, joined, hp, _⟩ := pre
    obtain ⟨byte, share, found, positive, full⟩ := ih joined.leftValid hp access
    have cell := joined.memory address
    rw [found] at cell
    obtain ⟨combined, foundCombined, valueEq⟩ := cell.left_value
    refine ⟨combined.value, combined.share, foundCombined, (valid.memory.2 _ _ foundCombined).1, ?_⟩
    intro writing
    have fullShare := full writing
    subst share
    have result := cell.full_left
    rw [foundCombined] at result
    exact congrArg OwnedCell.share (Option.some.inj result.2)
  | existsRule _ _ _ _ ih =>
    obtain ⟨witness, hp⟩ := pre
    exact ih witness valid hp access
  | _ => cases access

theorem ThreadProof.access_owned {write : Bool}
    (proof : ThreadProof scale table thread state owned Q R)
    (valid : owned.Valid scale) (access : EnabledAccess state address write) :
    ∃ byte share, owned.memory address = some ⟨byte, share⟩ ∧
      0 < share ∧ (write = true → share = scale.denominator) := by
  induction proof with
  | externalCall | returnedCall => cases access with | callFrame inner => cases inner
  | run _ body pre => exact body.access_owned valid pre access
  | normal | returned => cases access
  | sequence active _ _ ih =>
    cases access with
    | sequence inner => exact ih valid inner

theorem ThreadProof.no_fault {frame : Resource}
    (proof : ThreadProof scale table thread state owned Q R)
    (joined : Resource.Join scale owned frame total) (concrete : total.memory.Realizes heap) :
    ¬ LocalStep state heap .abort final := by
  intro step
  obtain ⟨_, _, _, _, _, _, _, impossible⟩ := proof.preservation joined concrete step
  exact impossible.no_abort

/-- Race exclusion for two distinct compatible participants, including write/write. -/
theorem ThreadProof.no_race
    (first : ThreadProof scale table a firstState firstOwned P R)
    (second : ThreadProof scale table b secondState secondOwned Q S)
    (joined : Resource.Join scale firstOwned secondOwned total)
    (write : EnabledAccess firstState address true)
    (access : EnabledAccess secondState address writing) : False := by
  obtain ⟨v, share, hv, _, full⟩ := first.access_owned joined.leftValid write
  obtain ⟨w, other, hw, _, _⟩ := second.access_owned joined.rightValid access
  rw [full rfl] at hv
  exact Resource.no_write_read joined hv hw

/-- An offered barrier owns the thread's current protocol head. -/
theorem BarrierAssertion.protocol {protocol : Protocol}
    (pre : BarrierAssertion scale thread input label protocol F s owned) :
    owned.sync thread = some protocol := by
  obtain ⟨a, b, whole, _, p, rest, phaseJoin, _, token, retained, syncJoin, tokenEq, _⟩ := pre
  apply whole.sync.right_lookup
  apply phaseJoin.sync.right_lookup
  apply syncJoin.sync.left_lookup
  rw [tokenEq]
  simp [TokenMap.singleton]

theorem ThreadProof.offered_protocol
    (proof : ThreadProof scale table thread state owned Q R)
    (offer : Offers state label resumed) :
    ∃ protocol, owned.sync thread = some (label :: protocol) := by
  obtain ⟨row, protocol, F, s, _, _, _, _, pre, _⟩ := proof.barrier_view offer
  exact ⟨protocol, pre.protocol⟩

end CatenaLean
