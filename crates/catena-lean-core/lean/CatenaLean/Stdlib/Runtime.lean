import CatenaLean.Stdlib.Definitions

namespace CatenaLean.Stdlib.Runtime

/-- Signatures come from the same functions used by certificates. -/
def operation (name : String) : Except String Function :=
  match Functions.resolve Stdlib.functions name with
  | some (f, _) => .ok f
  | none => .error s!"unknown standard-library call {name}"

/-- None is a modeled fault; Error is an unsupported runtime implementation.
BF16 conversions share their exact bit operations with the standard-library declarations. -/
def invoke (name : String) (values : List Value) : Except String (Option (List Value)) := do
  let f ← operation name
  if values.map Value.type != f.signature.inputs.map Parameter.type then
    throw "invalid native invocation frame: input signature mismatch"
  match name, values with
  | "grid.make", [.u64 b, .u64 t] =>
    let g : Grid := ⟨b.toNat, t.toNat⟩
    return if g.valid then some [.grid g] else none
  | "u8.to-u64", [.u8 x] => return some [.u64 (x.setWidth 64)]
  | "u64.to-u8", [.u64 x] => return some [.u8 (x.setWidth 8)]
  | "u64.to-f32", [.u64 x] => return some [.f32 ⟨BitVec.ofNat 32 (UInt64.ofNat x.toNat).toFloat32.toBits.toNat⟩]
  | "u64.bits-to-f32", [.u64 x] => return some [.f32 ⟨x.setWidth 32⟩]
  | "f32.bits-to-u64", [.f32 x] => return some [.u64 (x.bits.setWidth 64)]
  | "bf16.to-f32", [.bf16 x] => return some [.f32 (Stdlib.widenBF16 x)]
  | "f32.to-bf16", [.f32 x] => return some [.bf16 (Stdlib.roundBF16 x)]
  | "f32.neg", [.f32 x] => return some [.f32 (x.map (- ·))]
  | "f32.sqrt", [.f32 x] => return some [.f32 (x.map Float32.sqrt)]
  | "f32.exp", [.f32 x] => return some [.f32 (x.map Float32.exp)]
  | "f32.sin", [.f32 x] => return some [.f32 (x.map Float32.sin)]
  | "f32.cos", [.f32 x] => return some [.f32 (x.map Float32.cos)]
  | "f32.pow", [.f32 x, .f32 y] => return some [.f32 (x.map₂ Float32.pow y)]
  | "f32.max", [.f32 x, .f32 y] => return some [.f32 (x.map₂ (fun a b => if a < b then b else a) y)]
  | _, _ => throw s!"unsupported external behavior {name}"

end CatenaLean.Stdlib.Runtime
