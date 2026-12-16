import CatenaLean.Language.Types

namespace CatenaLean

/-- Apply binary32 operations while preserving the explicit bit encoding. -/
def F32.map (f : Float32 → Float32) (x : F32) : F32 :=
  ⟨BitVec.ofNat 32 (f (Float32.ofBits (UInt32.ofNat x.bits.toNat))).toBits.toNat⟩

def F32.map₂ (f : Float32 → Float32 → Float32) (x y : F32) : F32 :=
  ⟨BitVec.ofNat 32 (f (Float32.ofBits (UInt32.ofNat x.bits.toNat))
    (Float32.ofBits (UInt32.ofNat y.bits.toNat))).toBits.toNat⟩

/-- Operation names carry no algebraic laws. Laws depend on the operand type. -/
inductive ArithmeticOp where
  | add | sub | mul | div | mod
  deriving Repr, DecidableEq

/-- Unsigned arithmetic wraps at the operand width. Division and remainder
reject zero divisors. -/
def ArithmeticOp.evalUInt : ArithmeticOp → BitVec w → BitVec w → Option (BitVec w)
  | .add, a, b => some (a + b)
  | .sub, a, b => some (a - b)
  | .mul, a, b => some (a * b)
  | .div, a, b => if b = 0 then none else some (a / b)
  | .mod, a, b => if b = 0 then none else some (a % b)

/-- Binary32 arithmetic rounds at each operation. Division uses floating-point
zero/NaN/infinity semantics; remainder is unsupported. No reassociation is implied. -/
def ArithmeticOp.evalF32 : ArithmeticOp → F32 → F32 → Option F32
  | .add, a, b => some (a.map₂ (· + ·) b)
  | .sub, a, b => some (a.map₂ (· - ·) b)
  | .mul, a, b => some (a.map₂ (· * ·) b)
  | .div, a, b => some (a.map₂ (· / ·) b)
  | .mod, _, _ => none

/-- Unbounded host arithmetic for checking sizes before machine conversion.
As in Lean's naturals, subtraction saturates and division by zero returns zero. -/
def ArithmeticOp.evalNat : ArithmeticOp → Nat → Nat → Nat
  | .add, a, b => a + b
  | .sub, a, b => a - b
  | .mul, a, b => a * b
  | .div, a, b => a / b
  | .mod, a, b => a % b

/-- Dispatch on equal operand types; no implicit conversions. -/
def Value.arithmetic (op : ArithmeticOp) : Value → Value → Option Value
  | .nat a, .nat b => some (.nat (op.evalNat a b))
  | .u8 a, .u8 b => (op.evalUInt a b).map .u8
  | .u64 a, .u64 b => (op.evalUInt a b).map .u64
  | .f32 a, .f32 b => (op.evalF32 a b).map .f32
  | _, _ => none

end CatenaLean
