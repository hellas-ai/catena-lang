import CatenaLean.Logic.Host

namespace CatenaLean

/-- A body certificate uses the declaration's own ABI and resource contract. -/
def BodyCertified (prior : Functions) (f : Function) (scale : PermissionScale := .unit) : Prop :=
  if f.domain = .kernel then False else
  match f.implementation with
  | .defined body => ∀ inputs : InputValues f.signature,
        HostDerives scale prior (f.memoryEnv inputs.toList)
          (f.entryAssertion inputs)
          body (fun _ _ => False) (f.returnAssertion inputs)
  | .external => False

/-- Certify a host body by deriving its contract from the ABI entry assertion. -/
theorem BodyCertified.intro {f : Function} (host : f.domain = .host)
    (implementation : f.implementation = .defined body)
    (sequential : BarrierFree body)
    (proof : ∀ inputs : InputValues f.signature,
      Derives scale (fun _ => False) ⟨0, 0⟩ prior (f.memoryEnv inputs.toList) none
        (f.entryAssertion inputs) body (fun _ _ => False) (f.returnAssertion inputs)) :
    BodyCertified prior f scale := by
  simp only [BodyCertified, host, implementation]
  exact fun inputs => .sequential sequential (proof inputs)

/-- Certify a host function whose derivation may contain launches. -/
theorem BodyCertified.host {f : Function} (host : f.domain = .host)
    (implementation : f.implementation = .defined body)
    (proof : ∀ inputs : InputValues f.signature,
      HostDerives scale prior (f.memoryEnv inputs.toList) (f.entryAssertion inputs)
        body (fun _ _ => False) (f.returnAssertion inputs)) :
    BodyCertified prior f scale := by
  simp only [BodyCertified, host, implementation]
  exact proof

/-- Abstract runtime returns are total only under the external contract obligations.
Native implementations remain part of the consumer's trusted runtime. -/
theorem Function.external_valid (external : f.isExternal = true)
    (contract : ExternalContractValid f) : FunctionValid scale f prior := by
  intro inputs owned frame total heap joined concrete pre
  have impl : f.implementation = .external := by
    cases h : f.implementation <;> simp_all [Function.isExternal]
  obtain ⟨noFault, outputs, post⟩ := contract inputs owned pre
  obtain ⟨outputs, enabled, allowed⟩ := outputs
  refine .step ⟨_, _, .invokeExternal impl ⟨inputs, outputs, rfl, rfl, enabled, allowed⟩⟩ ?_
  intro next final step
  cases step with
  | invokeDefined defined => simp [impl] at defined
  | invokeExternal _ allows =>
    obtain ⟨actual, outputs, eq, rfl, hpPre, hp⟩ := allows
    have same := Values.toList_injective eq
    subst actual
    exact .done ⟨owned, total, joined, concrete, Nat.le_refl _, outputs, rfl, post outputs hpPre hp⟩
  | invokeExternalFault _ fails =>
    obtain ⟨actual, eq, fault⟩ := fails
    have same := Values.toList_injective eq
    subst actual
    exact False.elim (noFault fault)

theorem BodyCertified.sound (proof : BodyCertified prior f scale)
    (contracts : FunctionsValid scale prior) : FunctionValid scale f prior := by
  unfold BodyCertified at proof
  split at proof
  · exact False.elim proof
  · cases impl : f.implementation with
    | external => simp [impl] at proof
    | defined body =>
      simp only [impl] at proof
      intro inputs owned frame total heap joined concrete pre
      refine .step ⟨_, _, .invokeDefined impl⟩ ?_
      intro next final step
      cases step with
      | invokeDefined found =>
        cases Implementation.defined.inj (impl.symm.trans found)
        exact (proof inputs).sound contracts
          _ owned frame total heap joined concrete ⟨rfl, pre⟩
      | invokeExternal ext _ => simp [impl] at ext
      | invokeExternalFault ext _ => simp [impl] at ext

/-- Dependencies are certified before callers; trusted functions must be external. -/
inductive FunctionsCertified (trusted : Functions) (scale : PermissionScale := .unit) : Functions → Prop where
  | nil (external : trusted.all Function.isExternal = true := by decide)
      (contracts : ∀ f ∈ trusted, ExternalContractValid f := by simp_all) :
      FunctionsCertified trusted scale []
  | cons : FunctionsCertified trusted scale prior → BodyCertified (prior ++ trusted) f scale →
      FunctionsCertified trusted scale (f :: prior)

theorem FunctionsCertified.sound (proof : FunctionsCertified trusted scale fs) :
    FunctionsValid scale (fs ++ trusted) := by
  induction proof with
  | nil external contracts =>
    intro name f prior lookup
    have member := Functions.resolve_mem lookup
    exact Function.external_valid (List.all_eq_true.mp external f member) (contracts f member)
  | @cons prior f _ body ih =>
    intro name found earlier lookup
    simp only [List.cons_append, Functions.resolve] at lookup
    split at lookup
    · cases lookup
      exact body.sound ih
    · exact ih _ _ _ lookup

theorem Post.returns {f : Function} {inputs : InputValues f.signature}
    (post : Post scale frame budget (fun _ _ => False) (f.returnAssertion inputs) result heap) :
    ∃ (outputs : OutputValues f.signature) (owned : Resource),
      result = .returned outputs.toList ∧ f.contract.post inputs outputs owned := by
  obtain ⟨owned, _, _, _, _, outcome⟩ := post
  cases result with
  | normal _ => exact False.elim outcome
  | returned values =>
    obtain ⟨outputs, eq, hp⟩ := outcome
    exact ⟨outputs, owned, congrArg Outcome.returned eq.symm, hp⟩


end CatenaLean
