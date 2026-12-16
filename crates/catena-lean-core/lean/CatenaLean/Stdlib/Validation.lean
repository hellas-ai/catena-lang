import CatenaLean.Stdlib.Runtime

namespace CatenaLean.Stdlib.Validation
open CatenaLean.Stdlib.Runtime

/-! Checks for supported standard-library calls in typed DSL programs.
Used by loading, extraction and code generation, independently of certificates. -/

def knownType : AExpr → Option ValueType
  | .lit v => some v.type
  | .var _ => none
  | .thread _ | .toU64 _ => some .u64
  | .toNat _ | .bufferSize _ => some .nat
  | .bufferRef _ => some .mem
  | .add a _ | .sub a _ | .mul a _ | .div a _ | .mod a _ => knownType a

def validateCalls (s : Stmt) : Except String Unit := do
  match s with
  | .seq a b => validateCalls a; validateCalls b
  | .ifThenElse _ a b => validateCalls a; validateCalls b
  | .whileDo _ b | .parallelFor _ b _ => validateCalls b
  | .call dst name xs =>
    let f ← operation name
    unless dst.length == f.signature.outputs.length && xs.length == f.signature.inputs.length do
      throw s!"wrong arity for {name}"
    for (a, p) in xs.zip f.signature.inputs do
      if let some t := knownType a then
        unless t == p.type do throw s!"expected {p.type}, got {t} in {name}"
  | _ => return ()


end CatenaLean.Stdlib.Validation
