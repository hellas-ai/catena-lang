import SmolLM2.Proofs.Scalars

namespace CatenaLean.Models.SmolLM2.Internal
open Stdlib

/-- Initialize the declared byte and F32 locals before establishing their types. -/
theorem initialize_derives (outside : ∀ x, names x → x ∉ modified initLocals) :
    Derives scale table thread Stdlib.functions env ctx
      (fun s r => (∀ x, x ∈ scalarNames → ∃ value, s x = .u64 value) ∧
        (∃ b, s "arena" = .buffer b ∧ b.byteLength = span) ∧ Own scale arena span r ∧ budget ≤ r.credits ∧ Keep names entry s)
      initLocals (Ready scale arena span budget names entry) R := by
  apply Derives.pre
  · simp only [initLocals, floatLocals, List.map_cons, List.map_nil, sequence]
    repeat' apply Derives.seq Derives.assign
    exact Derives.skip
  · rintro s r ⟨initial, buffer, own, credit, keep⟩
    simp only [subst, AExpr.eval, fbits, Option.some.injEq]
    repeat' refine ⟨_, rfl, ?_⟩
    refine ⟨⟨?_, by simpa [State.update] using buffer⟩, own, credit, ?_⟩
    · intro x member
      by_cases h0 : x = "byte"
      · subst x; exact ⟨(0 : BitVec 8), rfl⟩
      by_cases h1 : x = "acc"
      · subst x; exact ⟨(⟨0⟩ : F32), rfl⟩
      by_cases h2 : x = "a"
      · subst x; exact ⟨(⟨0⟩ : F32), rfl⟩
      by_cases h3 : x = "b"
      · subst x; exact ⟨(⟨0⟩ : F32), rfl⟩
      by_cases h4 : x = "factor"
      · subst x; exact ⟨(⟨0⟩ : F32), rfl⟩
      by_cases h5 : x = "angle"
      · subst x; exact ⟨(⟨0⟩ : F32), rfl⟩
      by_cases h6 : x = "cosine"
      · subst x; exact ⟨(⟨0⟩ : F32), rfl⟩
      by_cases h7 : x = "sine"
      · subst x; exact ⟨(⟨0⟩ : F32), rfl⟩
      by_cases h8 : x = "maximum"
      · subst x; exact ⟨(⟨0⟩ : F32), rfl⟩
      by_cases h9 : x = "denominator"
      · subst x; exact ⟨(⟨0⟩ : F32), rfl⟩
      by_cases h10 : x = "position"
      · subst x; exact ⟨(⟨0⟩ : F32), rfl⟩
      by_cases h11 : x = "frequency"
      · subst x; exact ⟨(⟨0⟩ : F32), rfl⟩
      have type : localType x = .u64 := by
        simp [localType, floatLocals, h0, h1, h2, h3, h4, h5, h6, h7, h8, h9, h10, h11]
      change ∃ value : (localType x).Denote, _
      rw [type]
      obtain ⟨value, found⟩ := initial x member
      exact ⟨value, by simp [State.update, Value.ofTyped, found, h0, h1, h2, h3, h4, h5, h6, h7, h8, h9, h10, h11]⟩
    · intro x hx
      have absent := outside x hx
      simp [modified, initLocals, floatLocals, sequence] at absent
      simpa [State.update, absent] using keep x hx

end CatenaLean.Models.SmolLM2.Internal
