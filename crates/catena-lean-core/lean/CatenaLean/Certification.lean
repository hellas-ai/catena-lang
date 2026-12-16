import CatenaLean.Logic.RaceFreedom

/-! Certificates contain Hoare derivations, never semantic execution proofs.
Admissible inputs establish all initial resource and assertion obligations. -/
namespace CatenaLean.Certification

/-- Program validity at an initial state: a Hoare derivation whose assumptions
are satisfied by valid initial resources, with its postconditions implying the
advertised result condition. Ghost resources are supplied by the proof, not the caller. -/
def ProgramValidity (fs : Functions) (env : MemoryEnv) (ctx : Option ThreadContext)
    (body : Stmt) (initial : InitialState) (post : Outcome → Heap → Prop) : Prop :=
  ∃ (scale : PermissionScale) (owned : Resource) (P Q : Assertion) (R : ReturnAssertion),
    owned.Valid scale ∧ owned.TokenFree ∧ owned.memory.Realizes initial.heap ∧ P initial.store owned ∧
    CommandDerives scale fs env ctx P body Q R ∧
    (∀ result resource heap, resource.Valid scale → resource.memory.Realizes heap →
      (match result with | .normal s => Q s resource | .returned vs => R vs resource) →
      post result heap)

namespace ProgramValidity

/-- Package a logical derivation and the input-to-precondition implication. -/
theorem of_command (proof : CommandDerives scale fs env ctx P body Q R)
    (valid : owned.Valid scale) (tokens : owned.TokenFree) (realizes : owned.memory.Realizes initial.heap)
    (held : P initial.store owned)
    (finish : ∀ result resource heap, resource.Valid scale → resource.memory.Realizes heap →
      (match result with | .normal s => Q s resource | .returned vs => R vs resource) →
      post result heap) : ProgramValidity fs env ctx body initial post :=
  ⟨scale, owned, P, Q, R, valid, tokens, realizes, held, proof, finish⟩

/-- Case analysis chooses ghost witnesses; the resulting program proof still uses
only the conditional and consequence rules. No execution proof is accepted. -/
theorem branch (evaluates : ∃ value, condition.eval initial.store ctx = some value)
    (yes : condition.eval initial.store ctx = some true → ProgramValidity fs env ctx a initial post)
    (no : condition.eval initial.store ctx = some false → ProgramValidity fs env ctx b initial post) :
    ProgramValidity fs env ctx (.ifThenElse condition a b) initial post := by
  obtain ⟨value, evaluated⟩ := evaluates
  cases value with
  | true =>
    obtain ⟨scale, owned, P, Q, R, valid, tokens, realizes, held, proof, finish⟩ := yes evaluated
    refine ⟨scale, owned, (fun s r => s = initial.store ∧ P s r), Q, R,
      valid, tokens, realizes, ⟨rfl, held⟩, ?_, finish⟩
    apply CommandDerives.branch
    · rintro s r ⟨rfl, _⟩; exact ⟨true, evaluated⟩
    · exact .consequence (fun _ _ h => h.1.2) proof (fun _ _ h => h) (fun _ _ h => h)
    · apply CommandDerives.consequence (P' := fun _ _ => False) (Q' := Q) (R' := R)
      · rintro s r ⟨⟨rfl, _⟩, opposite⟩; simp [pure, evaluated] at opposite
      · exact CommandDerives.false_pre
      · intro _ _ h; exact h
      · intro _ _ h; exact h
  | false =>
    obtain ⟨scale, owned, P, Q, R, valid, tokens, realizes, held, proof, finish⟩ := no evaluated
    refine ⟨scale, owned, (fun s r => s = initial.store ∧ P s r), Q, R,
      valid, tokens, realizes, ⟨rfl, held⟩, ?_, finish⟩
    apply CommandDerives.branch
    · rintro s r ⟨rfl, _⟩; exact ⟨false, evaluated⟩
    · apply CommandDerives.consequence (P' := fun _ _ => False) (Q' := Q) (R' := R)
      · rintro s r ⟨⟨rfl, _⟩, opposite⟩; simp [pure, evaluated] at opposite
      · exact CommandDerives.false_pre
      · intro _ _ h; exact h
      · intro _ _ h; exact h
    · exact .consequence (fun _ _ h => h.1.2) proof (fun _ _ h => h) (fun _ _ h => h)

/-- The return rule preserves all ABI buffer ownership, including on rejected configurations. -/
theorem abi_return (args : ABIArguments parameters) (bytes : Address → BitVec 8)
    (evaluated : evalArgs args.store expressions ctx = some values)
    (finish : ∀ heap, ABI.postcondition args (.returned values) heap → post (.returned values) heap) :
    ProgramValidity fs (MemoryEnv.bindArgs parameters args.values.toList) ctx
      (.ret expressions) (args.initialState bytes) post := by
  let owned := args.ownedResource .unit bytes 0
  have proof : CommandDerives .unit fs (MemoryEnv.bindArgs parameters args.values.toList) ctx
      (fun s r => s = args.store ∧ r = owned) (.ret expressions) (fun _ _ => False)
      (fun vs r => vs = values ∧ r = owned) := by
    apply CommandDerives.sequential (c := .ret expressions) trivial
    apply Derives.pre Derives.ret
    rintro s r ⟨rfl, rfl⟩
    exact ⟨values, evaluated, rfl, rfl⟩
  apply of_command proof args.ownedResource_valid args.ownedResource_tokenFree args.ownedResource_realizes ⟨rfl, rfl⟩
  intro result resource heap valid realizes outcome
  cases result with
  | normal _ => exact outcome.elim
  | returned vs =>
    obtain ⟨rfl, rfl⟩ := outcome
    apply finish
    refine ⟨vs, rfl, .unit, owned, valid, realizes, args.ownedResource_tokenFree, ?_⟩
    intro address member
    exact ⟨bytes address, by simp only [owned, ABIArguments.ownedResource, Resource.allocate, ite_eq_left member]⟩

/-- Soundness is a consumer theorem, not a certificate field. -/
theorem total (entry : ProgramValidity fs env ctx body initial post)
    (contracts : ∀ scale, FunctionsValid scale fs) :
    Total post (.run fs body initial.store env ctx) initial.heap := by
  obtain ⟨scale, owned, P, Q, R, valid, tokens, realizes, held, proof, finish⟩ := entry
  apply (proof.sound (contracts scale) initial.store owned Resource.empty owned initial.heap
    (Resource.join_empty valid) realizes held).mono
  rintro result heap ⟨resource, total, joined, concrete, _, outcome⟩
  have equal := Resource.join_unique joined (Resource.join_empty joined.leftValid)
  subst total
  cases result <;> exact finish _ resource heap joined.leftValid concrete outcome

/-- The full semantic consequence of a checked derivation, including every
reachable parallel region, is established only on the trusted consumer side. -/
theorem sound (entry : ProgramValidity fs env ctx body initial post)
    (external : ∀ f ∈ fs, f.implementation = .external)
    (contracts : ∀ scale, FunctionsValid scale fs) :
    Total post (.run fs body initial.store env ctx) initial.heap ∧
      RaceFree (.run fs body initial.store env ctx) initial.heap := by
  refine ⟨entry.total contracts, ?_⟩
  obtain ⟨scale, owned, P, Q, R, valid, tokens, realizes, held, proof, finish⟩ := entry
  exact proof.race_free external (contracts scale) initial.store owned Resource.empty owned initial.heap
    (Resource.join_empty valid) realizes held

end ProgramValidity

/-- A universal Hoare certificate. Its only program evidence is a derivation in
`CommandDerives`; every external precondition must establish its entry witnesses. -/
structure ProgramCertificate (program : Program)
    (pre : ABIArguments program.parameters → InitialState → Prop)
    (post : ABIArguments program.parameters → Outcome → Heap → Prop) : Type where
  derivation : ∀ args initial, pre args initial →
    ProgramValidity program.functions (MemoryEnv.bindArgs program.parameters args.values.toList)
      program.context program.body initial (post args)

theorem ProgramCertificate.sound (certificate : ProgramCertificate program pre post)
    (external : ∀ f ∈ program.functions, f.implementation = .external)
    (contracts : ∀ scale, FunctionsValid scale program.functions)
    (args : ABIArguments program.parameters) (initial : InitialState) (held : pre args initial) :
    Total (post args) (program.run args initial) initial.heap ∧
      RaceFree (program.run args initial) initial.heap :=
  (certificate.derivation args initial held).sound external contracts

/-- One checked certificate applies to every admissible input and arbitrary contents.
Neither callers nor the verifier provide ghost resources or per-input proofs. -/
theorem ProgramCertificate.call {program : Stdlib.Program}
    {post : ABIArguments program.parameters → Outcome → Heap → Prop}
    (certificate : ProgramCertificate program.toProgram (ABI.precondition program.parameters) post)
    (args : ABIArguments program.parameters) (valid : args.WellFormed)
    (bytes : Address → BitVec 8) :
    Total (post args) (program.toProgram.run args (args.initialState bytes)) (args.initialState bytes).heap ∧
      RaceFree (program.toProgram.run args (args.initialState bytes)) (args.initialState bytes).heap :=
  certificate.sound Stdlib.functions_external (fun _ => Stdlib.environment_valid) args (args.initialState bytes) ⟨valid, bytes, rfl⟩

end CatenaLean.Certification
