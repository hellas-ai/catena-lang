import CatenaLean.Stdlib.Runtime
import CatenaLean.Stdlib.Proofs.Contracts
namespace CatenaLean


namespace Stdlib.Runtime
open Stdlib

set_option maxRecDepth 4096 in
set_option maxHeartbeats 1000000 in
/-- A successful abstract stdlib call has exactly the result computed by the
executor. In particular, logical external-call witnesses are executable. -/
theorem invoke_of_allows (lookup : Functions.resolve Stdlib.functions name = some (f, prior))
    (allowed : f.Allows args results) : invoke name args = .ok (some results) := by
  have named := Functions.resolve_name lookup
  have member := Functions.resolve_mem lookup
  subst name
  obtain ⟨inputs, outputs, rfl, rfl, pre, post⟩ := allowed
  clear pre lookup
  simp only [functions, List.mem_cons, List.not_mem_nil, or_false] at member
  rcases member with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl
  all_goals
    repeat (cases ‹Values _›)
    simp only [makeGrid, u8ToU64, u64ToU8, f32ToBF16, bf16ToF32, u64ToF32,
      u64BitsToF32, f32BitsToU64, f32Neg, f32Sqrt, f32Exp, f32Sin, f32Cos, f32Pow,
      f32Max, Values.get, parameterType] at post
    try dsimp at post
    simp [invoke, operation, Functions.resolve, functions, makeGrid, u8ToU64,
      u64ToU8, f32ToBF16, bf16ToF32, u64ToF32, u64BitsToF32, f32BitsToU64,
      f32Neg, f32Sqrt, f32Exp, f32Sin, f32Cos, f32Pow, f32Max,
      Values.toList, Value.ofTyped, bind, Except.bind, Pure.pure, Except.pure, Value.type]
  all_goals
    try simp at post
    first
    | exact post.symm
    | exact congrArg F32.mk post.symm
    | apply BitVec.eq_of_toNat_eq; simpa using post.symm
    | apply BitVec.eq_of_toNat_eq
      rw [BitVec.toNat_setWidth, Nat.mod_eq_of_lt (BitVec.toNat_lt_twoPow_of_le (by decide))]
      exact post.symm
    | obtain ⟨hb, ht, hv⟩ := post
      rw [← hb, ← ht]
      exact ⟨hv, rfl⟩

/-- The modeled grid fault is computed by the same native operation. -/
theorem invoke_of_fails (lookup : Functions.resolve Stdlib.functions name = some (f, prior))
    (failed : f.Fails args) : invoke name args = .ok none := by
  have named := Functions.resolve_name lookup
  have member := Functions.resolve_mem lookup
  subst name
  clear lookup
  obtain ⟨inputs, rfl, fault⟩ := failed
  simp only [functions, List.mem_cons, List.not_mem_nil, or_false] at member
  rcases member with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl
  all_goals try exact False.elim fault
  repeat (cases ‹Values _›)
  simp [makeGrid, Values.get, parameterType, Grid.Bounded] at fault
  simp [invoke, operation, Functions.resolve, functions, makeGrid, Values.toList,
    Value.ofTyped, bind, Except.bind, Pure.pure, Except.pure, Value.type, fault]

private theorem contract_or_fault (member : f ∈ Stdlib.functions) (inputs : InputValues f.signature) :
    f.contract.pre inputs Resource.empty ∨ f.behavior.fault inputs := by
  simp only [functions, List.mem_cons, List.not_mem_nil, or_false] at member
  rcases member with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl
  all_goals try exact .inl rfl
  by_cases bounded : (Grid.mk (inputs.get "blockCount").toNat (inputs.get "threadsPerBlock").toNat).Bounded
  · exact .inl ⟨bounded, rfl⟩
  · exact .inr bounded

/-- Every well-typed standard-library invocation has an executable result or a
modeled fault; it cannot report an unsupported implementation. -/
theorem invoke_supported (lookup : Functions.resolve Stdlib.functions name = some (f, prior))
    (typed : args.map Value.type = f.signature.inputs.map Parameter.type) :
    ∃ result, invoke name args = .ok result := by
  obtain ⟨inputs, inputEq⟩ := Values.exists_of_types typed
  have member := Functions.resolve_mem lookup
  rcases contract_or_fault member inputs with pre | fault
  · obtain ⟨_, ⟨outputs, admits, post⟩, _⟩ := Stdlib.functions_valid f member inputs Resource.empty pre
    exact ⟨some outputs.toList, invoke_of_allows lookup ⟨inputs, outputs, inputEq, rfl, admits, post⟩⟩
  · exact ⟨none, invoke_of_fails lookup ⟨inputs, inputEq, fault⟩⟩

/-- Successful concrete invocations refine the external-call rule used by
certificates. No producer-supplied runtime contract or implementation is assumed. -/
theorem invoke_allowed (lookup : Functions.resolve Stdlib.functions name = some (f, prior))
    (computed : invoke name args = .ok (some results)) : f.Allows args results := by
  have typed : args.map Value.type = f.signature.inputs.map Parameter.type := by
    by_cases typed : args.map Value.type = f.signature.inputs.map Parameter.type
    · exact typed
    · simp [invoke, operation, lookup, typed, bind, Except.bind] at computed
  obtain ⟨inputs, inputEq⟩ := Values.exists_of_types typed
  have member := Functions.resolve_mem lookup
  rcases contract_or_fault member inputs with pre | fault
  · obtain ⟨_, ⟨outputs, admits, post⟩, _⟩ := Stdlib.functions_valid f member inputs Resource.empty pre
    have allowed : f.Allows args outputs.toList := ⟨inputs, outputs, inputEq, rfl, admits, post⟩
    have same := (invoke_of_allows lookup allowed).symm.trans computed
    cases same
    exact allowed
  · have failed : f.Fails args := ⟨inputs, inputEq, fault⟩
    rw [invoke_of_fails lookup failed] at computed
    cases computed

/-- A concrete modeled fault is exactly an allowed external fault. -/
theorem invoke_failed (lookup : Functions.resolve Stdlib.functions name = some (f, prior))
    (computed : invoke name args = .ok none) : f.Fails args := by
  have typed : args.map Value.type = f.signature.inputs.map Parameter.type := by
    by_cases typed : args.map Value.type = f.signature.inputs.map Parameter.type
    · exact typed
    · simp [invoke, operation, lookup, typed, bind, Except.bind] at computed
  obtain ⟨inputs, inputEq⟩ := Values.exists_of_types typed
  have member := Functions.resolve_mem lookup
  rcases contract_or_fault member inputs with pre | fault
  · obtain ⟨_, ⟨outputs, admits, post⟩, _⟩ := Stdlib.functions_valid f member inputs Resource.empty pre
    have allowed : f.Allows args outputs.toList := ⟨inputs, outputs, inputEq, rfl, admits, post⟩
    rw [invoke_of_allows lookup allowed] at computed
    cases computed
  · exact ⟨inputs, inputEq, fault⟩

/-- The executable native operation and the certificate's external relation
specify the same successful results. -/
theorem invoke_success_iff (lookup : Functions.resolve Stdlib.functions name = some (f, prior)) :
    invoke name args = .ok (some results) ↔ f.Allows args results :=
  ⟨invoke_allowed lookup, invoke_of_allows lookup⟩

theorem invoke_fault_iff (lookup : Functions.resolve Stdlib.functions name = some (f, prior)) :
    invoke name args = .ok none ↔ f.Fails args :=
  ⟨invoke_failed lookup, invoke_of_fails lookup⟩

end Stdlib.Runtime
end CatenaLean
