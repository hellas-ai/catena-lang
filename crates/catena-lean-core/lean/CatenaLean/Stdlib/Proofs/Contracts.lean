import CatenaLean.Stdlib.Program
import CatenaLean.Logic.Functions
import CatenaLean.Stdlib.Proofs.Grid
import CatenaLean.Stdlib.Proofs.Conversions
import CatenaLean.Stdlib.Proofs.Float32

namespace CatenaLean.Stdlib

/-- Every submitted program has a satisfiable ABI precondition, for arbitrary contents.
This witness establishes usability of the signature, not acceptance by body guards. -/
theorem Program.precondition_satisfiable (program : Program) :
    ∃ args, ∀ bytes, ABI.precondition program.parameters args (args.initialState bytes) := by
  obtain ⟨args, valid⟩ := program.validABI
  exact ⟨args, fun bytes => ⟨valid, bytes, rfl⟩⟩

/-- The consumer environment contains no producer-defined executable bodies. -/
theorem functions_external : ∀ f ∈ functions, f.implementation = .external := by
  intro f member
  have external := List.all_eq_true.mp
    (show functions.all Function.isExternal = true from by decide) f member
  cases impl : f.implementation <;> simp_all [Function.isExternal]

/-- Every standard-library external function has a valid contract. -/
theorem functions_valid : ∀ f ∈ functions, ExternalContractValid f := by
  intro f member
  simp only [functions, List.mem_cons, List.not_mem_nil, or_false] at member
  rcases member with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl
  · exact makeGrid_contract
  · exact u8ToU64_contract
  · exact u64ToU8_contract
  · exact f32ToBF16_contract
  · exact bf16ToF32_contract
  · exact u64ToF32_contract
  · exact u64BitsToF32_contract
  · exact f32BitsToU64_contract
  · exact f32Neg_contract
  · exact f32Sqrt_contract
  · exact f32Exp_contract
  · exact f32Sin_contract
  · exact f32Cos_contract
  · exact f32Pow_contract
  · exact f32Max_contract

/-- The complete standard-library environment satisfies the call rule. -/
theorem environment_valid : FunctionsValid scale functions :=
  (FunctionsCertified.nil (trusted := functions) (scale := scale)
    (by decide) functions_valid).sound

/-- Every resolved standard-library call is admissible in collective kernel proofs. -/
theorem kernel_call : KernelFragment (.call destinations name args) functions ↔
    (functions.resolve name).isSome = true := by
  constructor
  · rintro ⟨f, prior, lookup, _, _⟩
    simp [lookup]
  · intro found
    cases lookup : functions.resolve name with
    | none => simp [lookup] at found
    | some pair =>
      obtain ⟨f, prior⟩ := pair
      have member := Functions.resolve_mem lookup
      have external : f.isExternal = true :=
        List.all_eq_true.mp (show functions.all Function.isExternal = true from by decide) f member
      have impl : f.implementation = .external := by
        cases h : f.implementation <;> simp_all [Function.isExternal]
      exact ⟨f, prior, lookup, impl, functions_valid f member⟩

end CatenaLean.Stdlib
