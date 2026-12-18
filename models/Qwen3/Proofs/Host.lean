import Qwen3.Proofs.Tokens
import Qwen3.Proofs.Reduction
import Qwen3.Proofs.Ownership
import CatenaLean.Certification

namespace CatenaLean.Models.Qwen3.Proofs
open Certification

/-- The public result always returns the original descriptors. This is needed
for native ownership transfer, independently of logical permission recovery. -/
def returnedBuffers (weights tokens workspace logits : Mem) (status : Nat) : Outcome :=
  .returned [.u64 (BitVec.ofNat 64 status), .mem weights, .mem tokens, .mem workspace, .mem logits]

/-- Token decoding in the initial immutable input allocation. -/
def tokenContents (tokens : Mem) (bytes : Address → BitVec 8) (i b : Nat) : BitVec 8 :=
  bytes ⟨.global, tokens.memory, BitVec.ofNat 64 (i*4+b), 0⟩

theorem validation_return_eval
    (keep : ValidationKeep (arguments weights tokens workspace logits n).store s) :
    evalArgs s [lit status, v "weights", v "tokens", v "workspace", v "logits"] ctx =
      some [.u64 (BitVec.ofNat 64 status), .mem weights, .mem tokens, .mem workspace, .mem logits] := by
  simp only [evalArgs, lit, v, AExpr.eval, keep "weights" (by decide),
    keep "tokens" (by decide), keep "workspace" (by decide), keep "logits" (by decide)]
  rfl

theorem token_cells
    (dimensions : Dimensions weights tokens workspace logits n.toNat) (iBound : i < n.toNat)
    (bBound : b < 4) :
    ∃ share, ((arguments weights tokens workspace logits n).ownedResource scale bytes credits).memory
      ⟨.global, tokens.memory, BitVec.ofNat 64 (i*4+b), 0⟩ =
        some ⟨tokenContents tokens bytes i b, share⟩ := by
  have member : (⟨.global, tokens.memory, BitVec.ofNat 64 (i*4+b), 0⟩ : Address) ∈
      (arguments weights tokens workspace logits n).memories.flatMap Mem.cells := by
    apply List.mem_flatMap.mpr
    refine ⟨tokens, by simp [arguments, ABIArguments.memories, Values.toList, Value.ofTyped], ?_⟩
    apply List.mem_map.mpr
    refine ⟨i*4+b, List.mem_range.mpr ?_, rfl⟩
    rw [dimensions.tokensSize]
    unfold tokenBytes
    omega
  exact ⟨scale.denominator, by
    simp only [ABIArguments.ownedResource, Resource.allocate, member, ↓reduceIte, tokenContents]⟩

/-- Full-body proof for a rejected token input: validation establishes the
contradiction that makes every forward launch unreachable on this path. -/
theorem rejected_tokens (weights tokens workspace logits : Mem) (n : BitVec 64)
    (bytes : Address → BitVec 8)
    (wellFormed : (arguments weights tokens workspace logits n).WellFormed)
    (accepted : dimensionsOK.eval (arguments weights tokens workspace logits n).store none = some true)
    (invalid : ¬ TokensValid (tokenContents tokens bytes) n.toNat) :
    ProgramValidity Stdlib.functions
      (MemoryEnv.bindArgs program.parameters (arguments weights tokens workspace logits n).values.toList)
      none program.body ((arguments weights tokens workspace logits n).initialState bytes)
      (fun result heap => ABI.postcondition (arguments weights tokens workspace logits n) result heap ∧
        result = returnedBuffers weights tokens workspace logits 2) := by
  let args := arguments weights tokens workspace logits n
  let owned := args.ownedResource .unit bytes n.toNat
  have dimensions := dimensions_checked wellFormed accepted
  have validation := validate_tokens 0 (scale := .unit) (table := fun _ => False) (thread := ⟨0, 0⟩)
    (ctx := none) (entry := args.store) (memory := owned.memory)
    (bytes := tokenContents tokens bytes) n.isLt (by simp [args, arguments, ABIArguments.store,
      program, parameters, Values.toList, Value.ofTyped, State.bind, State.update])
    ⟨_, validation_return_eval (fun _ _ => rfl)⟩
    (env := MemoryEnv.bindArgs program.parameters args.values.toList)
    (by rfl) (fun i hi b hb => token_cells dimensions hi hb)
  apply ProgramValidity.branch ⟨true, accepted⟩
  · intro _
    let R : ReturnAssertion := fun values r =>
      values = [.u64 2, .mem weights, .mem tokens, .mem workspace, .mem logits] ∧
        r.memory = owned.memory ∧ r.TokenFree ∧ r.Valid .unit
    have validation' : CommandDerives .unit Stdlib.functions
        (MemoryEnv.bindArgs program.parameters args.values.toList) none
        (fun s r => s = args.store ∧ r = owned) validateTokens (fun _ _ => False) R := by
      apply CommandDerives.sequential (by simp [validateTokens, forLoop, sequence, loadWord, BarrierFree, returnBuffers])
      refine Derives.consequence ?_ validation ?_ ?_
      · rintro s r ⟨rfl, rfl⟩
        exact ⟨rfl, rfl, args.ownedResource_tokenFree, args.ownedResource_valid, by exact Nat.le_refl _⟩
      · rintro _ _ ⟨_, _, _, _, valid, _⟩
        exact invalid valid
      · rintro values r ⟨⟨s, keep, evaluated⟩, mem, free, valid⟩
        have eq := validation_return_eval (status := 2) (ctx := none) keep
        rw [eq] at evaluated
        exact ⟨(Option.some.inj evaluated).symm, mem, free, valid⟩
    apply ProgramValidity.of_command
      (CommandDerives.seq validation' (CommandDerives.false_pre (Q := fun _ _ => False) (R := R)))
      args.ownedResource_valid args.ownedResource_tokenFree args.ownedResource_realizes ⟨rfl, rfl⟩
    intro result resource heap valid realizes outcome
    cases result with
    | normal _ => exact outcome.elim
    | returned values =>
      obtain ⟨rfl, mem, free, _⟩ := outcome
      refine ⟨⟨_, rfl, .unit, resource, valid, realizes, free, ?_⟩, rfl⟩
      intro a member
      rw [mem]
      exact ⟨bytes a, by simp only [owned, args, ABIArguments.ownedResource, Resource.allocate,
        member, ↓reduceIte]⟩
  · intro rejected
    change dimensionsOK.eval (arguments weights tokens workspace logits n).store none = some false at rejected
    rw [accepted] at rejected
    contradiction

theorem rejected_dimensions (weights tokens workspace logits : Mem) (n : BitVec 64)
    (bytes : Address → BitVec 8)
    (rejected : dimensionsOK.eval (arguments weights tokens workspace logits n).store none = some false) :
    ProgramValidity Stdlib.functions
      (MemoryEnv.bindArgs program.parameters (arguments weights tokens workspace logits n).values.toList)
      none program.body ((arguments weights tokens workspace logits n).initialState bytes)
      (fun result heap => ABI.postcondition (arguments weights tokens workspace logits n) result heap ∧
        result = returnedBuffers weights tokens workspace logits 1) := by
  apply ProgramValidity.branch
  · exact ⟨false, rejected⟩
  · intro accepted
    change dimensionsOK.eval (arguments weights tokens workspace logits n).store none = some true at accepted
    rw [rejected] at accepted
    contradiction
  · intro _
    apply ProgramValidity.abi_return (arguments weights tokens workspace logits n) bytes rfl
    intro heap post
    exact ⟨post, rfl⟩

/-- Direct write destinations, including writes nested in launches and loops.
Runtime calls in this program are the standard scalar/grid primitives. -/
def writes : Stmt → List MemRef
  | .write location _ => [location.memory]
  | .seq a b | .ifThenElse _ a b => writes a ++ writes b
  | .whileDo _ body | .parallelFor _ body _ => writes body
  | .memAlloc _ _ next | .memFree _ next => writes next
  | _ => []

set_option maxRecDepth 8192 in
set_option maxHeartbeats 2000000 in
theorem write_destinations :
    ∀ memory ∈ writes program.body, memory = ("workspace" : MemRef) ∨
      memory = ("logits" : MemRef) ∨ memory = ("shared" : MemRef) := by
  decide

end CatenaLean.Models.Qwen3.Proofs
