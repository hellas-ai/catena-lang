import CatenaLean.Logic.Assertions

namespace CatenaLean


/-- Variables that a command may update in its current local store. -/
def modified : Stmt → List Var
  | .memAlloc name _ next => name :: modified next
  | .memFree _ next => modified next
  | .skip | .write .. | .barrier .. | .ret .. | .parallelFor .. => []
  | .assign x _ | .read x _ => [x]
  | .seq a b | .ifThenElse _ a b => modified a ++ modified b
  | .whileDo _ body => modified body
  | .call destinations _ _ => destinations

def BarrierFree : Stmt → Prop
  | .memAlloc .. | .memFree .. => False
  | .barrier _ => False
  | .seq a b | .ifThenElse _ a b => BarrierFree a ∧ BarrierFree b
  | .whileDo _ body => BarrierFree body
  | .parallelFor .. => False
  | _ => True

/-- The document's local rules, extended with ABI calls and early returns. -/
inductive Derives (scale : PermissionScale) (table : BarrierTable)
    (thread : ThreadKey) (fs : Functions) (env : MemoryEnv) (ctx : Option ThreadContext) :
    Assertion → Stmt → Assertion → ReturnAssertion → Prop where
  | skip : Derives scale table thread fs env ctx P .skip P R
  | assign : Derives scale table thread fs env ctx (subst ctx Q x a) (.assign x a) Q R
  | read (shareValid : 0 < share ∧ share ≤ scale.denominator) :
      Derives scale table thread fs env ctx
        (and (Assertion.owns (pointsTo address byte share)) (pure (fun s => location.eval env s ctx = some address)))
        (.read x location)
        (and (Assertion.owns (pointsTo address byte share)) (pure (fun s => s x = .u8 byte))) R
  | write : Derives scale table thread fs env ctx
      (and (Assertion.owns (pointsTo address old scale.denominator))
        (pure (fun s => location.eval env s ctx = some address ∧ value.eval s ctx = some (.u8 byte))))
      (.write location value) (Assertion.owns (pointsTo address byte scale.denominator)) R
  | seq : Derives scale table thread fs env ctx P a Q R →
      Derives scale table thread fs env ctx Q b T R →
      Derives scale table thread fs env ctx P (.seq a b) T R
  | branch (evaluates : ∀ s r, P s r → ∃ result, e.eval s ctx = some result) :
      Derives scale table thread fs env ctx (and P (pure (fun s => e.eval s ctx = some true))) yes Q R →
      Derives scale table thread fs env ctx (and P (pure (fun s => e.eval s ctx = some false))) no Q R →
      Derives scale table thread fs env ctx P (.ifThenElse e yes no) Q R
  | loop (evaluates : ∀ s r, J s r → ∃ result, e.eval s ctx = some result)
      (budget : Entails (and J (pure (fun s => e.eval s ctx = some true)))
        (star scale (Assertion.owns (credit 1)) P)) :
      Derives scale table thread fs env ctx P body J R →
      Derives scale table thread fs env ctx J (.whileDo e body)
        (and J (pure (fun s => e.eval s ctx = some false))) R
  | ret : Derives scale table thread fs env ctx
      (fun s r => ∃ values, evalArgs s args ctx = some values ∧ R values r) (.ret args) Q R
  | call (lookup : Functions.resolve fs name = some (f, prior))
      (arity : destinations.length = f.signature.outputs.length := by decide)
      (distinct : destinations.Nodup := by decide) (host : f.domain = .host := by rfl) :
      Derives scale table thread fs env ctx
        (fun s r => ∃ inputs : InputValues f.signature,
          evalArgs s args ctx = some inputs.toList ∧ f.contract.pre inputs r ∧
          ∀ outputs r', f.contract.post inputs outputs r' →
            Q (s.bind destinations outputs.toList) r')
        (.call destinations name args) Q R
  | consequence : Entails P P' → Derives scale table thread fs env ctx P' c Q' R' →
      Entails Q' Q → (∀ values r, R' values r → R values r) →
      Derives scale table thread fs env ctx P c Q R
  | frame (stable : Stable (modified c) F) (tokens : BarrierFree c ∨ TokenFree F) :
      Derives scale table thread fs env ctx P c Q R →
      Derives scale table thread fs env ctx (star scale P F) c (star scale Q F)
        (fun values r => ∃ owned retained, Resource.Join scale owned retained r ∧
          R values owned ∧ ∃ s, F s retained)
  | existsRule {α : Type} (P Q : α → Assertion) (R : α → ReturnAssertion) :
      (∀ z, Derives scale table thread fs env ctx (P z) c (Q z) (R z)) →
      Derives scale table thread fs env ctx (existsQ P) c (existsQ Q)
        (fun values r => ∃ z, R z values r)
  | barrier (selected : table row) (owner : row.owner = thread)
      (tokens : TokenFree F) :
      Derives scale table thread fs env ctx
        (and (star scale (Assertion.owns (memory row.input))
          (star scale (Assertion.owns (phase thread row.label))
            (star scale (Assertion.owns (sync thread (row.label :: rest))) F))) (pure B))
        (.barrier row.label)
        (and (star scale (Assertion.owns (memory row.output))
          (star scale (Assertion.owns (phase thread row.nextPhase))
            (star scale (Assertion.owns (sync thread rest)) F))) (pure B)) R

theorem Derives.pre (proof : Derives scale table thread fs env ctx P' c Q R)
    (h : Entails P P') : Derives scale table thread fs env ctx P c Q R :=
  .consequence h proof (fun _ _ h => h) (fun _ _ h => h)

/-- A call whose contract requires and returns empty resources preserves the
caller's resources while binding its outputs to the destination variables. -/
theorem Derives.call_preserving_resources (lookup : Functions.resolve fs name = some (f, prior))
    (inputs : InputValues f.signature) (evaluates : evalArgs state args ctx = some inputs.toList)
    (pre : f.contract.pre inputs Resource.empty)
    (post : ∀ outputs r, f.contract.post inputs outputs r → r = Resource.empty)
    (arity : destinations.length = f.signature.outputs.length)
    (distinct : destinations.Nodup) (host : f.domain = .host)
    (valid : owned.Valid scale) :
    Derives scale table thread fs env ctx
      (fun s r => s = state ∧ r = owned) (.call destinations name args)
      (fun s r => (∃ outputs : OutputValues f.signature, s = state.bind destinations outputs.toList) ∧ r = owned) R := by
  let Q : Assertion := fun s r =>
    (∃ outputs : OutputValues f.signature, s = state.bind destinations outputs.toList) ∧ r = Resource.empty
  have call : Derives scale table thread fs env ctx
      (fun s r => s = state ∧ r = Resource.empty) (.call destinations name args) Q
      (fun _ _ => False) := by
    apply Derives.pre (Derives.call lookup arity distinct host)
    rintro s r ⟨rfl, rfl⟩
    exact ⟨inputs, evaluates, pre, fun outputs r hp => ⟨⟨outputs, rfl⟩, post outputs r hp⟩⟩
  have framed := Derives.frame (c := .call destinations name args) (F := fun _ r => r = owned)
    (fun _ _ _ _ h => h) (Or.inl trivial) call
  refine Derives.consequence ?_ framed ?_ ?_
  · intro s r h
    rw [h.2]
    exact ⟨Resource.empty, owned, Resource.join_comm (Resource.join_empty valid), ⟨h.1,rfl⟩, rfl⟩
  · rintro s r ⟨a,b,join,⟨outputs,rfl⟩,rfl⟩
    exact ⟨outputs, Resource.join_unique join (Resource.join_comm (Resource.join_empty valid))⟩
  · rintro _ _ ⟨_,_,_,impossible,_⟩; exact False.elim impossible


/-- Return typed ABI outputs: prove their evaluation and the function postcondition. -/
theorem Derives.returnValues {f : Function} {inputs : InputValues f.signature}
    (outputs : OutputValues f.signature)
    (evaluates : ∀ s r, P s r → evalArgs s args ctx = some outputs.toList)
    (post : ∀ s r, P s r → f.contract.post inputs outputs r) :
    Derives scale table thread fs env ctx P (.ret args) Q (f.returnAssertion inputs) := by
  apply Derives.pre Derives.ret
  intro s r pre
  exact ⟨outputs.toList, evaluates s r pre, outputs, rfl, post s r pre⟩

end CatenaLean
