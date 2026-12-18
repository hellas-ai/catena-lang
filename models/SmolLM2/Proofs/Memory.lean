import SmolLM2.Proofs.Scalars

namespace CatenaLean.Models.SmolLM2.Internal
open Stdlib

theorem location_total (positive : 0 < span) (bounded : span < 2^64)
    (binding : env "arena" = some (.global, arena)) (evaluates : Evaluates index .u64)
    (typed : Typed span s) :
    ∃ i : BitVec 64, i.toNat < span ∧
      (location index).eval env s ctx = some ⟨.global, arena, i, 0⟩ := by
  obtain ⟨value, hv⟩ := evaluates span s typed
  obtain ⟨mem, hb, size⟩ := typed.mem
  have nonzero : BitVec.ofNat 64 span ≠ 0#64 := by
    intro zero
    have := congrArg BitVec.toNat zero
    simp [Nat.mod_eq_of_lt bounded] at this
    omega
  refine ⟨value % BitVec.ofNat 64 span, ?_, ?_⟩
  · simpa [BitVec.toNat_umod, Nat.mod_eq_of_lt bounded] using Nat.mod_lt value.toNat positive
  · simp [location, binding, Location.eval, AExpr.eval, hb, size, hv, Value.ofTyped,
      Value.localValue, Value.arithmetic, ArithmeticOp.evalUInt, nonzero]

theorem read_rule (safe : x ≠ "arena") (positive : 0 < span) (bounded : span < 2^64)
    (binding : env "arena" = some (.global, arena)) (evaluates : Evaluates index .u64)
    (type : localType x = .u8)
    (outside : ∀ y, names y → y ∉ modified (.read x (location index))) :
    Derives scale table thread Stdlib.functions env ctx
      (Ready scale arena span (budget + credits (.read x (location index))) names entry)
      (.read x (location index)) (Ready scale arena span budget names entry) R := by
  apply Derives.read_preserving
  rintro s r ⟨typed, own, credit, keep⟩
  obtain ⟨i, hi, he⟩ := location_total positive bounded binding evaluates typed
  obtain ⟨byte, found⟩ := own.cells i hi
  exact ⟨own.valid, _, ⟨byte, scale.denominator⟩, he, found,
    typed.update_as safe type byte, own, credit,
    keep.update (by intro h; exact outside x h (by simp [modified]))⟩

theorem write_rule (positive : 0 < span) (bounded : span < 2^64)
    (binding : env "arena" = some (.global, arena)) (indexEval : Evaluates index .u64)
    (valueEval : Evaluates value .u8) :
    Derives scale table thread Stdlib.functions env ctx
      (Ready scale arena span (budget + credits (.write (location index) value)) names entry)
      (.write (location index) value) (Ready scale arena span budget names entry) R := by
  apply Derives.write_preserving
  rintro s r ⟨typed, own, credit, keep⟩
  obtain ⟨i, hi, he⟩ := location_total positive bounded binding indexEval typed
  obtain ⟨old, found⟩ := own.cells i hi
  obtain ⟨byte, hv⟩ := valueEval span s typed
  exact ⟨own.valid, _, old, byte, he, hv ctx, found, typed, own.write, credit, keep⟩

/-- A unary runtime call, using its existing signature and empty-resource contract. -/
theorem call_rule (f : Function) (ip op : Parameter)
    (signature : f.signature = ⟨[ip], [op]⟩)
    (lookup : Stdlib.functions.resolve name = some (f, prior))
    (pre : ∀ inputs, f.contract.pre inputs Resource.empty)
    (post : ∀ inputs outputs r, f.contract.post inputs outputs r → r = Resource.empty)
    (host : f.domain = .host) (safe : dst ≠ "arena") (evaluates : Evaluates arg ip.type)
    (type : localType dst = op.type)
    (scalar : ∀ value : op.type.Denote, (Value.ofTyped op.type value).localValue = some (Value.ofTyped op.type value))
    (outside : ∀ y, names y → y ∉ modified (.call [dst] name [arg])) :
    Derives scale table thread Stdlib.functions env ctx
      (Ready scale arena span (budget + credits (.call [dst] name [arg])) names entry)
      (.call [dst] name [arg]) (Ready scale arena span budget names entry) R := by
  cases f with | mk fname sig contract behavior locals impl domain =>
    cases signature
    apply Derives.pointwise
    rintro s r ⟨typed, own, credit, keep⟩
    obtain ⟨value, hv⟩ := evaluates span s typed
    have call := Derives.call_preserving_resources (table := table) (thread := thread) (env := env) (R := R)
      (state := s) (args := [arg]) (ctx := ctx) lookup (.cons value .nil)
      (by simp only [evalArgs, hv, bind, Option.bind_some, Values.toList]; rfl)
      (pre _) (post _) (destinations := [dst]) rfl (by simp) host own.valid
    refine Derives.consequence (fun _ _ h => h) call ?_ (fun _ _ h => h)
    rintro s' r' ⟨⟨outputs, hs⟩, hr⟩
    cases outputs with | cons out rest =>
      cases rest
      subst s'; subst r'
      simp only [Values.toList, State.bind, scalar]
      exact ⟨typed.update_as safe type out, own, credit,
        keep.update (by intro h; exact outside dst h (by simp [modified]))⟩

/-- A binary runtime call, using its existing signature and empty-resource contract. -/
theorem binary_call_rule (f : Function) (ip jp op : Parameter)
    (signature : f.signature = ⟨[ip, jp], [op]⟩)
    (lookup : Stdlib.functions.resolve name = some (f, prior))
    (pre : ∀ inputs, f.contract.pre inputs Resource.empty)
    (post : ∀ inputs outputs r, f.contract.post inputs outputs r → r = Resource.empty)
    (host : f.domain = .host) (safe : dst ≠ "arena") (evaluates : Evaluates arg ip.type)
    (evaluates₂ : Evaluates arg₂ jp.type)
    (type : localType dst = op.type)
    (scalar : ∀ value : op.type.Denote, (Value.ofTyped op.type value).localValue = some (Value.ofTyped op.type value))
    (outside : ∀ y, names y → y ∉ modified (.call [dst] name [arg, arg₂])) :
    Derives scale table thread Stdlib.functions env ctx
      (Ready scale arena span (budget + credits (.call [dst] name [arg, arg₂])) names entry)
      (.call [dst] name [arg, arg₂]) (Ready scale arena span budget names entry) R := by
  cases f with | mk fname sig contract behavior locals impl domain =>
    cases signature
    apply Derives.pointwise
    rintro s r ⟨typed, own, credit, keep⟩
    obtain ⟨value, hv⟩ := evaluates span s typed
    obtain ⟨value₂, hv₂⟩ := evaluates₂ span s typed
    have call := Derives.call_preserving_resources (table := table) (thread := thread) (env := env) (R := R)
      (state := s) (args := [arg, arg₂]) (ctx := ctx) lookup (.cons value (.cons value₂ .nil))
      (by simp only [evalArgs, hv, hv₂, bind, Option.bind_some, Values.toList]; rfl)
      (pre _) (post _) (destinations := [dst]) rfl (by simp) host own.valid
    refine Derives.consequence (fun _ _ h => h) call ?_ (fun _ _ h => h)
    rintro s' r' ⟨⟨outputs, hs⟩, hr⟩
    cases outputs with | cons out rest =>
      cases rest
      subst s'; subst r'
      simp only [Values.toList, State.bind, scalar]
      exact ⟨typed.update_as safe type out, own, credit,
        keep.update (by intro h; exact outside dst h (by simp [modified]))⟩

end CatenaLean.Models.SmolLM2.Internal
