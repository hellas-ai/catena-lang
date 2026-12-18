import CatenaLean.Logic.Allocation
import CatenaLean.Logic.Singleton

namespace CatenaLean

/-- Commands compose local operations, ABI calls, and certified launches in any
execution context. A context supplies coordinates; it does not restrict calls or nesting. -/
inductive CommandDerives (scale : PermissionScale) (fs : Functions) (env : MemoryEnv) :
    Option ThreadContext → Assertion → Stmt → Assertion → ReturnAssertion → Prop where
  | sequential (fragment : BarrierFree c) :
      Derives scale (fun _ => False) ⟨0, 0⟩ fs env ctx P c Q R →
      CommandDerives scale fs env ctx P c Q R
  | parallelFor
      (prepare : ∀ s owned, P s owned → ∃ grid, s name = .grid grid ∧ grid.Bounded ∧
        Nonempty (KernelCertificate scale fs env
          grid body s owned Q)) :
      CommandDerives scale fs env ctx P (.parallelFor name body) Q R
  | singletonParallelFor
      (prepare : ∀ s r, P s r → s name = .grid ⟨1, 1⟩)
      (body : ∀ caller, CommandDerives scale fs env
        (some ⟨⟨1, 1⟩, ⟨⟨0, by decide⟩, ⟨0, by decide⟩⟩⟩)
        (fun s r => s = caller ∧ P s r) code
        (fun _ r => Q caller r) (fun _ r => Q caller r)) :
      CommandDerives scale fs env ctx P (.parallelFor name code) Q R
  | allocatedParallelFor : AllocatedLaunch scale fs env name body declarations P Q →
      CommandDerives scale fs env ctx P (.parallelFor name body declarations) Q R
  | seq : CommandDerives scale fs env ctx P a Q R → CommandDerives scale fs env ctx Q b T R →
      CommandDerives scale fs env ctx P (.seq a b) T R
  | branch (evaluates : ∀ s r, P s r → ∃ result, e.eval s ctx = some result) :
      CommandDerives scale fs env ctx (and P (pure (fun s => e.eval s ctx = some true))) yes Q R →
      CommandDerives scale fs env ctx (and P (pure (fun s => e.eval s ctx = some false))) no Q R →
      CommandDerives scale fs env ctx P (.ifThenElse e yes no) Q R
  | loop (evaluates : ∀ s r, J s r → ∃ result, e.eval s ctx = some result)
      (budget : Entails (and J (pure (fun s => e.eval s ctx = some true)))
        (star scale (Assertion.owns (credit 1)) P)) :
      CommandDerives scale fs env ctx P body J R →
      CommandDerives scale fs env ctx J (.whileDo e body)
        (and J (pure (fun s => e.eval s ctx = some false))) R
  | consequence : Entails P P' → CommandDerives scale fs env ctx P' c Q' R' →
      Entails Q' Q → (∀ values r, R' values r → R values r) →
      CommandDerives scale fs env ctx P c Q R
  | frame (stable : Stable (modified c) F) :
      CommandDerives scale fs env ctx P c Q R →
      CommandDerives scale fs env ctx (star scale P F) c (star scale Q F)
        (fun values r => ∃ owned retained, Resource.Join scale owned retained r ∧
          R values owned ∧ ∃ s, F s retained)
  | existsRule {α : Type} (P Q : α → Assertion) (R : α → ReturnAssertion) :
      (∀ z, CommandDerives scale fs env ctx (P z) c (Q z) (R z)) →
      CommandDerives scale fs env ctx (existsQ P) c (existsQ Q)
        (fun values r => ∃ z, R z values r)

/-- Unreachable commands are justified by the ordinary existential and consequence rules. -/
theorem CommandDerives.false_pre :
    CommandDerives scale fs env ctx (fun _ _ => False) c Q R := by
  apply CommandDerives.consequence
    (P' := existsQ (fun (_ : Empty) _ _ => False))
    (Q' := existsQ (fun (_ : Empty) => Q))
    (R' := fun vs r => ∃ _ : Empty, R vs r)
  · intro _ _ h; exact h.elim
  · exact .existsRule _ _ _ (fun e => e.elim)
  · rintro _ _ ⟨e, _⟩; exact e.elim
  · rintro _ _ ⟨e, _⟩; exact e.elim

/-- Lift a derivation for each entry state and resource to an arbitrary precondition. -/
theorem CommandDerives.pointwise
    (proof : ∀ s r, P s r → CommandDerives scale fs env ctx
      (fun s' r' => s' = s ∧ r' = r) c Q R) :
    CommandDerives scale fs env ctx P c Q R := by
  let Entry := {entry : State × Resource // P entry.1 entry.2}
  apply CommandDerives.consequence (P' := existsQ (fun (e : Entry) s r => s = e.val.1 ∧ r = e.val.2))
    (Q' := existsQ (fun _ : Entry => Q)) (R' := fun vs r => ∃ _ : Entry, R vs r)
  · intro s r pre
    exact ⟨⟨(s, r), pre⟩, rfl, rfl⟩
  · exact .existsRule _ _ _ (fun e => proof e.val.1 e.val.2 e.property)
  · rintro s r ⟨_, post⟩; exact post
  · rintro vs r ⟨_, post⟩; exact post


theorem CommandDerives.sound (proof : CommandDerives scale fs env ctx P c Q R)
    (contracts : FunctionsValid scale fs) : Valid scale fs env ctx P c Q R := by
  induction proof with
  | sequential fragment proof => exact proof.sequential_sound fragment contracts
  | parallelFor prepare => exact valid_parallelFor prepare
  | allocatedParallelFor prepare => exact valid_allocatedParallelFor prepare
  | singletonParallelFor prepare body ih => exact valid_singletonParallelFor prepare ih
  | seq _ _ first second => exact valid_seq first second
  | branch evaluates _ _ yes no => exact valid_branch evaluates yes no
  | loop evaluates budget _ body => exact valid_loop evaluates budget body
  | consequence pre _ post ret ih => exact valid_consequence pre ih post ret
  | frame stable _ ih => exact valid_frame stable ih
  | existsRule P Q R _ ih =>
    intro s owned frame total heap joined concrete pre
    obtain ⟨z, pre⟩ := pre
    apply (ih z s owned frame total heap joined concrete pre).mono
    rintro result final ⟨owned', total', joined', concrete', credits, post⟩
    refine ⟨owned', total', joined', concrete', credits, ?_⟩
    cases result with
    | normal s => exact ⟨z, post⟩
    | returned values => exact ⟨z, post⟩

/-- A command entered without thread coordinates. The same
judgment and rules apply inside a parallel body with a thread context. -/
abbrev HostDerives (scale : PermissionScale) (fs : Functions) (env : MemoryEnv) :=
  CommandDerives scale fs env none

namespace HostDerives
export CommandDerives (sequential parallelFor allocatedParallelFor singletonParallelFor seq branch loop consequence frame existsRule)
end HostDerives

theorem HostDerives.pointwise
    (proof : ∀ s r, P s r → HostDerives scale fs env
      (fun s' r' => s' = s ∧ r' = r) c Q R) : HostDerives scale fs env P c Q R :=
  CommandDerives.pointwise proof

theorem HostDerives.sound (proof : HostDerives scale fs env P c Q R)
    (contracts : FunctionsValid scale fs) : Valid scale fs env none P c Q R :=
  CommandDerives.sound proof contracts

end CatenaLean
