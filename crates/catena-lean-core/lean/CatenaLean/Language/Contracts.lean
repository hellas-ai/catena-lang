import CatenaLean.Logic.Resources

namespace CatenaLean

abbrev Var := String

structure Parameter where
  name : Var
  type : ValueType
  deriving Repr, DecidableEq

structure Signature where
  inputs : List Parameter
  outputs : List Parameter
  deriving Repr, DecidableEq

/-- Heterogeneous value bundles: both arity and field types hold by construction. -/
inductive Values : List Parameter → Type where
  | nil : Values []
  | cons {p : Parameter} : p.type.Denote → Values ps → Values (p :: ps)

def Values.toList : Values params → List Value
  | .nil => []
  | .cons (p := p) value rest => Value.ofTyped p.type value :: rest.toList

@[simp] theorem Values.types (values : Values params) :
    values.toList.map Value.type = params.map Parameter.type := by
  induction values with
  | nil => rfl
  | cons value rest ih => simp [Values.toList, ih]

@[simp] theorem Values.arity (values : Values params) :
    values.toList.length = params.length := by
  induction values with
  | nil => rfl
  | cons value rest ih => simp [Values.toList, ih]

@[simp, reducible] def parameterType (params : List Parameter) (name : Var)
    (h : name ∈ params.map Parameter.name) : ValueType :=
  match params with
  | [] => False.elim (by simp at h)
  | p :: ps =>
      if heq : name = p.name then p.type
      else parameterType ps name (by simpa [heq] using h)

/-- Named access returns the field's declared machine type, never a default. -/
def Values.get (values : Values params) (name : Var)
    (h : name ∈ params.map Parameter.name := by decide) :
    (parameterType params name h).Denote :=
  match params, values, h with
  | [], .nil, h => False.elim (by simp at h)
  | p :: ps, .cons value rest, h =>
      if heq : name = p.name then by
        simpa [parameterType, heq] using value
      else by
        simpa [parameterType, heq] using
          (rest.get name (by simpa [heq] using h))

abbrev InputValues (sig : Signature) := Values sig.inputs
abbrev OutputValues (sig : Signature) := Values sig.outputs

/-- Preconditions and postconditions include the ownership transferred by a call. -/
structure Contract (sig : Signature) where
  pre : InputValues sig → Resource → Prop := fun _ r => r = Resource.empty
  post : InputValues sig → OutputValues sig → Resource → Prop :=
    fun _ _ r => r = Resource.empty

/-- Abstract runtime behavior, independent of proof resources. No Lean implementation is run. -/
structure ExternalBehavior (sig : Signature) where
  pre : InputValues sig → Prop := fun _ => True
  post : InputValues sig → OutputValues sig → Prop := fun _ _ => True
  fault : InputValues sig → Prop := fun _ => False

/-- Decode a raw value without changing its machine type. -/
def Value.asTyped : (type : ValueType) → Value → Option type.Denote
  | .bool, .bool x => some x
  | .u16, .u16 x => some x
  | .u32, .u32 x => some x
  | .u8, .u8 x => some x
  | .u64, .u64 x => some x
  | .mem, .mem x => some x
  | .f32, .f32 x => some x
  | .bf16, .bf16 x => some x
  | .grid, .grid x => some x
  | .shared, .shared x => some x
  | _, _ => none

@[simp] theorem Value.asTyped_ofTyped (type : ValueType) (x : type.Denote) :
    Value.asTyped type (Value.ofTyped type x) = some x := by cases type <;> rfl

def Values.ofList : (params : List Parameter) → List Value → Option (Values params)
  | [], [] => some .nil
  | p :: ps, v :: vs => do pure (.cons (← v.asTyped p.type) (← Values.ofList ps vs))
  | _, _ => none

@[simp] theorem Values.ofList_toList (values : Values params) :
    Values.ofList params values.toList = some values := by
  induction values with
  | nil => rfl
  | cons x rest ih => simp [Values.ofList, Values.toList, ih]

theorem Values.toList_injective {left right : Values params}
    (h : left.toList = right.toList) : left = right := by
  have := congrArg (Values.ofList params) h
  simpa using this

theorem Values.exists_of_types (typed : values.map Value.type = parameters.map Parameter.type) :
    ∃ bundle : Values parameters, bundle.toList = values := by
  induction parameters generalizing values with
  | nil =>
    cases values with
    | nil => exact ⟨.nil, rfl⟩
    | cons _ _ => simp at typed
  | cons p ps ih =>
    cases values with
    | nil => simp at typed
    | cons value rest =>
      simp only [List.map_cons, List.cons.injEq] at typed
      obtain ⟨tail, tailEq⟩ := ih typed.2
      obtain ⟨name, type⟩ := p
      have typeEq : value.type = type := typed.1
      cases typeEq
      cases value <;> rename_i payload <;>
        exact ⟨.cons payload tail, by simp [Values.toList, Value.ofTyped, Value.type, tailEq]⟩

end CatenaLean
