import CatenaLean.Logic.Grid

namespace CatenaLean

/-- Phase and protocol tokens are internal to one launch. Memory and credits cross its ABI. -/
def Resource.eraseTokens (r : Resource) : Resource :=
  { r with phases := TokenMap.empty, sync := TokenMap.empty }

theorem Resource.eraseTokens_valid {r : Resource} (valid : r.Valid scale) :
    r.eraseTokens.Valid scale :=
  ⟨valid.memory, TokenMap.empty_finite, TokenMap.empty_finite,
    TokenMap.empty_uniform, TokenMap.empty_uniform⟩

theorem Resource.eraseTokens_free (r : Resource) : r.eraseTokens.TokenFree := ⟨rfl, rfl⟩

theorem Resource.eraseTokens_eq {r : Resource} (free : r.TokenFree) : r.eraseTokens = r := by
  cases r
  simp_all [Resource.TokenFree, Resource.eraseTokens]

theorem Resource.Join.eraseTokens (joined : Resource.Join scale a b total) :
    Resource.Join scale a.eraseTokens b.eraseTokens total.eraseTokens :=
  ⟨eraseTokens_valid joined.leftValid, eraseTokens_valid joined.rightValid,
    eraseTokens_valid joined.combinedValid, joined.memory, joined.credits,
    TokenMap.join_empty _, TokenMap.join_empty _⟩

/-- Restore a launch's private tokens without changing concrete memory or credits. -/
theorem Resource.Join.with_tokens {privateOwned : Resource}
    (joined : Resource.Join scale owned frame total)
    (valid : privateOwned.Valid scale) (erased : privateOwned.eraseTokens = owned.eraseTokens) :
    ∃ combined, Resource.Join scale privateOwned frame.eraseTokens combined ∧
      combined.memory = total.memory ∧ combined.credits = total.credits := by
  let combined : Resource := { total with phases := privateOwned.phases, sync := privateOwned.sync }
  have memory := congrArg Resource.memory erased
  have credits := congrArg Resource.credits erased
  change privateOwned.memory = owned.memory at memory
  change privateOwned.credits = owned.credits at credits
  exact ⟨combined, ⟨valid, eraseTokens_valid joined.rightValid,
    ⟨joined.combinedValid.memory, valid.phasesFinite, valid.syncFinite,
      valid.phasesUniform, valid.syncUniform⟩,
    by simpa [combined, Resource.eraseTokens, memory] using joined.memory,
    by simpa [combined, Resource.eraseTokens, credits] using joined.credits,
    TokenMap.join_empty _, TokenMap.join_empty _⟩, rfl, rfl⟩

/-- Restore the caller's tokens after the launch has discharged its private protocol. -/
theorem Resource.Join.restore_frame (joined : Resource.Join scale owned frame.eraseTokens total)
    (valid : frame.Valid scale) :
    ∃ combined, Resource.Join scale owned.eraseTokens frame combined ∧
      combined.memory = total.memory ∧ combined.credits = total.credits := by
  obtain ⟨combined, join, memory, credits⟩ :=
    (Resource.join_comm joined).with_tokens valid (by rfl)
  exact ⟨combined, Resource.join_comm join, memory, credits⟩

/-- A kernel certificate supplies local derivations, ownership, a valid table,
and an entailment from completed participants to the host postcondition. -/
structure KernelCertificate (scale : PermissionScale) (fs : Functions) (env : MemoryEnv)
    (grid : Grid) (body : Stmt) (caller : State) (owned : Resource) (post : Assertion) where
  table : BarrierTable
  tableValid : table.Valid scale grid
  normal : ThreadKey → Assertion
  returned : ThreadKey → ReturnAssertion
  bound : Nat
  initial : List (BlockWitness scale table grid normal returned bound)
  layout : initial.map BlockWitness.index = List.finRange grid.blockCount
  states : initial.map BlockWitness.states = grid.threads fs body caller env
  privateOwned : Resource
  summed : Resource.Sum scale (initial.map BlockWitness.owned) privateOwned
  ownership : privateOwned.eraseTokens = owned
  normalExit : ∀ key s r, normal key s r → r.sync key = some []
  returnExit : ∀ key values r, returned key values r → r.sync key = some []
  collect : ∀ (blocks : List (BlockWitness scale table grid normal returned bound)) resource,
    blocks.map BlockWitness.index = List.finRange grid.blockCount →
    Resource.Sum scale (blocks.map BlockWitness.owned) resource →
    (∃ results : List (List Outcome), blocks.map BlockWitness.states =
      results.map (List.map ThreadState.done)) → post caller resource.eraseTokens

/-- The launch proof uses the actual interleaving semantics and preserves any caller frame. -/
theorem KernelCertificate.sound
    (certificate : KernelCertificate scale fs env grid body caller owned Q)
    (bounded : grid.Bounded)
    (joined : Resource.Join scale owned frame total)
    (concrete : total.memory.Realizes heap) :
    Total (Post scale frame owned.credits Q R)
      (.parallel (grid.threads fs body caller env) caller) heap := by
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
  have safe := g.sound certificate.tableValid nonempty (Resource.eraseTokens_free frame)
    certificate.normalExit certificate.returnExit (by simpa [g, memory] using concrete)
    caller (show g.total.credits ≤ total.credits from by change combined.credits ≤ total.credits; omega)
  have mapped : Total (Post scale frame owned.credits Q R) (.parallel g.states caller) heap := by
    apply safe.mono
    rintro result final ⟨rfl, g', concrete', budget, results, finished⟩
    obtain ⟨returned, outside, sum, frameSum, joined''⟩ := g'.summed.split_append
    have same := frameSum.singleton
    subst outside
    obtain ⟨finalTotal, restored, memory', credits'⟩ := joined''.restore_frame joined.rightValid
    refine ⟨returned.eraseTokens, finalTotal, restored, ?_, ?_, ?_⟩
    · simpa [memory'] using concrete'
    · have before := joined.credits
      have after := joined''.credits
      change returned.credits ≤ owned.credits
      change g'.total.credits ≤ total.credits at budget
      change g'.total.credits = returned.credits + frame.credits at after
      omega
    · exact certificate.collect g'.blocks returned g'.layout sum ⟨results, finished⟩
  simpa only [g, GridWitness.states, certificate.states] using mapped

/-- A launch rule in any context; invalid grid values cannot satisfy its precondition. -/
theorem valid_parallelFor
    (prepare : ∀ s owned, P s owned → ∃ grid, s name = .grid grid ∧ grid.Bounded ∧
      Nonempty (KernelCertificate scale fs env
        grid body s owned Q)) :
    Valid scale fs env ctx P (.parallelFor name body) Q R := by
  intro s owned frame total heap joined concrete pre
  obtain ⟨grid, lookup, bounded, ⟨certificate⟩⟩ := prepare s owned pre
  refine .step ⟨_, _, .parallelLaunch lookup bounded⟩ ?_
  intro next final step
  cases step with
  | parallelLaunch actual valid =>
    have same := Value.grid.inj (lookup.symm.trans actual)
    subst same
    exact certificate.sound bounded joined concrete
  | parallelAllocate _ _ nonempty => exact False.elim (nonempty rfl)
  | parallelFault invalid => exact False.elim (invalid ⟨grid, [], lookup, bounded, rfl⟩)

end CatenaLean
