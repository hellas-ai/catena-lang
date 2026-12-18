import CatenaLean.Logic.Launch

namespace CatenaLean

private theorem singleton_split {a b : α} {xs ys : List α}
    (eq : [a] = xs ++ b :: ys) : xs = [] ∧ a = b ∧ ys = [] := by
  cases xs with
  | nil => simpa using eq
  | cons x xs =>
    have len := congrArg List.length eq
    simp at len

/-- A one-participant launch preserves every small step of its body. In particular,
calls and nested launches are not executed atomically. -/
theorem Total.singletonParallel (safe : Total post active heap)
    (collect : ∀ result final, post result final → outer (.normal caller) final) :
    Total outer (.parallel [[active]] caller) heap := by
  induction safe with
  | @done result heap hp =>
    refine .step ⟨_, _, .parallelDone [[result]]⟩ ?_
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
    | parallelDone results => exact .done (collect _ _ hp)
  | @step active heap progress successors ih =>
    obtain ⟨next, final, advance⟩ := progress
    refine .step ⟨_, _, .parallelThread [] [] [] [] advance⟩ ?_
    intro next' final' step
    generalize shape : [[active]] = threads at step
    cases step with
    | parallelThread before after left right inner =>
      obtain ⟨rfl, eq, rfl⟩ := singleton_split shape
      obtain ⟨rfl, eq, rfl⟩ := singleton_split eq
      cases eq
      exact ih _ _ inner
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

/-- General command proof for a singleton grid. The child gets its own coordinates;
the caller's store is restored on completion, including for nested launches. -/
theorem valid_singletonParallelFor
    (prepare : ∀ s r, P s r → s name = .grid ⟨1, 1⟩)
    (body : ∀ caller, Valid scale fs env (some ⟨⟨1, 1⟩, ⟨⟨0, by decide⟩, ⟨0, by decide⟩⟩⟩)
      (fun s r => s = caller ∧ P s r) code
      (fun _ r => Q caller r) (fun _ r => Q caller r)) :
    Valid scale fs env ctx P (.parallelFor name code) Q R := by
  intro s owned frame total heap joined concrete pre
  have lookup := prepare s owned pre
  refine .step ⟨_, _, .parallelLaunch lookup rfl⟩ ?_
  intro next final step
  cases step with
  | parallelLaunch actual bounded =>
    have eq := Value.grid.inj (lookup.symm.trans actual)
    cases eq
    have safe := body s s owned frame total heap joined concrete ⟨rfl, pre⟩
    have lifted := safe.singletonParallel (caller := s) (outer := Post scale frame owned.credits Q R) (by
      rintro result final ⟨owned', total', join, realizes, credits, post⟩
      refine ⟨owned', total', join, realizes, credits, ?_⟩
      cases result <;> exact post)
    simpa [Grid.threads, List.finRange] using lifted
  | parallelAllocate _ _ ne => exact False.elim (ne rfl)
  | parallelFault invalid => exact False.elim (invalid ⟨⟨1, 1⟩, [], lookup, rfl, rfl⟩)

end CatenaLean
