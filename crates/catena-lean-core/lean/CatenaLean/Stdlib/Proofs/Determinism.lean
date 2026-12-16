import CatenaLean.Stdlib.Definitions

namespace CatenaLean.Stdlib

private theorem allows_unique (f : Function)
    (unique : ∀ (inputs : InputValues f.signature) (l r : OutputValues f.signature),
      f.behavior.post inputs l → f.behavior.post inputs r → l = r)
    (hl : f.Allows args left) (hr : f.Allows args right) : left = right := by
  obtain ⟨il, ol, hil, hol, _, hl⟩ := hl
  obtain ⟨ir, or, hir, hor, _, hr⟩ := hr
  have hi : il = ir := Values.toList_injective (hil.trans hir.symm)
  subst ir
  have ho := unique il ol or hl hr
  subst or
  exact hol.symm.trans hor

/-- Standard-library behavior fixes the result, independently of the weaker
logical contracts. This excludes external-call nondeterminism from scheduling
arguments; it does not assert confluence of concurrent memory accesses. -/
theorem functions_deterministic (member : f ∈ functions)
    (hl : f.Allows args left) (hr : f.Allows args right) : left = right := by
  apply allows_unique f ?_ hl hr
  simp only [functions, List.mem_cons, List.not_mem_nil, or_false] at member
  rcases member with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl
  all_goals
    intro inputs l r hl hr
    cases l
    rename_i lv ls
    cases ls
    cases r
    rename_i rv rs
    cases rs
    apply congrArg (fun x => Values.cons x .nil)
    first
    | exact hl.trans hr.symm
    | exact BitVec.eq_of_toNat_eq (hl.trans hr.symm)
    | exact congrArg F32.mk (hl.trans hr.symm)
    | change lv.blockCount = _ ∧ lv.threadsPerBlock = _ ∧ _ at hl
      change rv.blockCount = _ ∧ rv.threadsPerBlock = _ ∧ _ at hr
      cases lv
      cases rv
      congr 1
      · exact hl.1.trans hr.1.symm
      · exact hl.2.1.trans hr.2.1.symm

end CatenaLean.Stdlib
