import Qwen3.Proofs.ForwardABI

namespace CatenaLean.Models.Qwen3
open Certification Proofs
set_option maxRecDepth 65536
set_option maxHeartbeats 3000000

/-- The result returns all four input allocations and a checked status code. -/
def postcondition (args : ABIArguments program.parameters) (result : Outcome) (heap : Heap) : Prop :=
  ABI.postcondition args result heap ∧ ∃ status : Nat, status ≤ 2 ∧
    result = .returned (.u64 (BitVec.ofNat 64 status) :: args.values.toList.take 4)

private theorem initial_amount (permission : PermissionScale) (args : ABIArguments ps)
    (member : a ∈ args.memories.flatMap Mem.cells) :
    OwnedCell.amount ((args.ownedResource permission bytes credits).memory a) = permission.denominator := by
  simp only [ABIArguments.ownedResource, Resource.allocate, member, ↓reduceIte]
  rfl

private theorem accepted_forward (weights tokens workspace logits : Mem) (n : BitVec 64)
    (bytes : Address → BitVec 8)
    (wellFormed : (arguments weights tokens workspace logits n).WellFormed)
    (accepted : dimensionsOK.eval (arguments weights tokens workspace logits n).store none = some true) :
    ProgramValidity Stdlib.functions
      (MemoryEnv.bindArgs program.parameters (arguments weights tokens workspace logits n).values.toList)
      none (sequence [validateTokens, forwardCode, returnBuffers 0])
      ((arguments weights tokens workspace logits n).initialState bytes)
      (postcondition (arguments weights tokens workspace logits n)) := by
  let args := arguments weights tokens workspace logits n
  let scale := Stdlib.TiledMatmul.scale
  let owned := args.ownedResource scale bytes (n.toNat+Forward.forwardBudget)
  let env := MemoryEnv.bindArgs program.parameters args.values.toList
  have dimensions := dimensions_checked wellFormed accepted
  let buffers := Forward.buffers weights tokens workspace logits n bytes (n.toNat+Forward.forwardBudget) wellFormed dimensions
  let ret : ReturnAssertion := fun values r =>
    (values = [.u64 0, .mem weights, .mem tokens, .mem workspace, .mem logits] ∨
      values = [.u64 2, .mem weights, .mem tokens, .mem workspace, .mem logits]) ∧
    Forward.Own owned.memory r
  let validated : Assertion := fun s r => ValidationKeep args.store s ∧ r.memory = owned.memory ∧
    r.TokenFree ∧ r.Valid scale ∧ TokensValid (tokenContents tokens bytes) n.toNat ∧ Forward.forwardBudget ≤ r.credits
  have validation := validate_tokens Forward.forwardBudget (scale := scale) (table := fun _ => False)
    (thread := ⟨0, 0⟩) (ctx := none) (entry := args.store) (memory := owned.memory)
    (bytes := tokenContents tokens bytes) n.isLt
    (by simp [args, arguments, ABIArguments.store, program, parameters, Values.toList, Value.ofTyped, State.bind, State.update])
    ⟨_, validation_return_eval (fun _ _ => rfl)⟩ (env := env) (by rfl)
    (fun i hi j hj => token_cells dimensions hi hj)
  have validationProof : CommandDerives scale Stdlib.functions env none
      (fun s r => s = args.store ∧ r = owned) validateTokens validated ret := by
    apply CommandDerives.sequential (by simp [validateTokens, forLoop, sequence, loadWord, BarrierFree, returnBuffers])
    refine Derives.consequence ?_ validation (fun _ _ h => h) ?_
    · rintro s r ⟨rfl, rfl⟩
      exact ⟨rfl, rfl, args.ownedResource_tokenFree, args.ownedResource_valid, Nat.le_refl _⟩
    · rintro values r ⟨⟨s, keep, evaluated⟩, memoryEq, free, valid⟩
      have eq := validation_return_eval (status := 2) (ctx := none) keep
      rw [eq] at evaluated
      exact ⟨Or.inr (Option.some.inj evaluated).symm, valid, free, fun a => by rw [memoryEq]⟩
  have proof : CommandDerives scale Stdlib.functions env none
      (fun s r => s = args.store ∧ r = owned)
      (sequence [validateTokens, forwardCode, returnBuffers 0]) (fun _ _ => False) ret := by
    apply CommandDerives.seq validationProof
    apply CommandDerives.pointwise
    rintro s r ⟨keep, memoryEq, free, valid, tokensValid, enough⟩
    have nEq : s "n" = .u64 (BitVec.ofNat 64 n.toNat) := by
      rw [keep "n" (by decide)]
      simp [args, arguments, ABIArguments.store, program, parameters, Values.toList, Value.ofTyped, State.bind, State.update]
    have own : Forward.Own owned.memory r := ⟨valid, free, fun a => by rw [memoryEq]⟩
    apply CommandDerives.seq (Forward.derives (R := ret) buffers nEq r own memoryEq enough
      (tokenContents tokens bytes) tokensValid (fun i hi j hj => token_cells dimensions hi hj))
    apply CommandDerives.seq (Q := fun _ _ => False)
    · apply CommandDerives.sequential (c := returnBuffers 0) trivial
      apply Derives.pre Derives.ret
      rintro s' r' ⟨kept, own', _⟩
      refine ⟨[.u64 0, .mem weights, .mem tokens, .mem workspace, .mem logits], ?_, Or.inl rfl, own'⟩
      have evaluated := validation_return_eval (status := 0) (ctx := none) keep
      simpa only [show BitVec.ofNat 64 0 = (0 : BitVec 64) from rfl, evalArgs, lit, v, AExpr.eval, kept "weights" (by decide), kept "tokens" (by decide),
        kept "workspace" (by decide), kept "logits" (by decide)] using evaluated
    · exact CommandDerives.sequential trivial Derives.skip
  apply ProgramValidity.of_command proof args.ownedResource_valid args.ownedResource_tokenFree
    args.ownedResource_realizes ⟨rfl, rfl⟩
  intro result resource heap valid realizes outcome
  cases result with
  | normal s => exact outcome.elim
  | returned values =>
    obtain ⟨status, own⟩ := outcome
    refine ⟨⟨values, rfl, scale, resource, valid, realizes, own.2.1, ?_⟩, ?_⟩
    · intro a member
      change a ∈ args.memories.flatMap Mem.cells at member
      have amount : OwnedCell.amount (resource.memory a) = scale.denominator := by
        rw [own.2.2 a]
        exact initial_amount scale args member
      exact OwnedMemory.HasShares.writable (fun _ => rfl) amount
    · rcases status with rfl | rfl
      · exact ⟨0, by decide, rfl⟩
      · exact ⟨2, by decide, rfl⟩

/-- Total correctness and race freedom for the exact imperative Qwen3 program,
including validation, every launch, shared-memory lifetimes, and buffer return. -/
def certificate : ProgramCertificate program.toProgram (ABI.precondition program.parameters) postcondition where
  derivation := by
    rintro ⟨values⟩ initial ⟨wellFormed, bytes, rfl⟩
    cases values with | cons weights rest =>
      cases rest with | cons tokens rest =>
        cases rest with | cons workspace rest =>
          cases rest with | cons logits rest =>
            cases rest with | cons n rest =>
              cases rest
              let args := arguments weights tokens workspace logits n
              change ProgramValidity Stdlib.functions
                (MemoryEnv.bindArgs program.parameters args.values.toList) none
                (.ifThenElse dimensionsOK (sequence [validateTokens, forwardCode, returnBuffers 0]) (returnBuffers 1))
                (args.initialState bytes) (postcondition args)
              apply ProgramValidity.branch
              · exact ⟨_, dimensions_eval weights tokens workspace logits n⟩
              · intro accepted
                exact accepted_forward weights tokens workspace logits n bytes wellFormed accepted
              · intro _
                apply ProgramValidity.abi_return args bytes rfl
                intro heap returned
                exact ⟨returned, 1, by decide, rfl⟩

end CatenaLean.Models.Qwen3
