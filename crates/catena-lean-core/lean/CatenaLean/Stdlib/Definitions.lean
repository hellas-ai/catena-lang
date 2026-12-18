import CatenaLean.Language.Syntax

namespace CatenaLean.Stdlib

/-! Standard-library declarations shared by execution and certification.
This module does not import the proof system or its operational semantics. -/

/-- The runtime constructs a bounded grid or faults on invalid dimensions. -/
def makeGrid : Function := {
  name := "grid.make"
  signature := {
    inputs := [⟨"blockCount", .u64⟩, ⟨"threadsPerBlock", .u64⟩]
    outputs := [⟨"grid", .grid⟩]
  }
  implementation := .external
  behavior := {
    post := fun inputs outputs =>
      let grid := outputs.get "grid"
      grid.blockCount = (inputs.get "blockCount").toNat ∧
      grid.threadsPerBlock = (inputs.get "threadsPerBlock").toNat ∧ grid.Bounded
    fault := fun inputs =>
      ¬ (Grid.mk (inputs.get "blockCount").toNat (inputs.get "threadsPerBlock").toNat).Bounded
  }
  contract := {
    pre := fun inputs r =>
      (Grid.mk (inputs.get "blockCount").toNat (inputs.get "threadsPerBlock").toNat).Bounded ∧
      r = Resource.empty
    post := fun inputs outputs r =>
      let grid := outputs.get "grid"
      (grid.blockCount = (inputs.get "blockCount").toNat ∧
      grid.threadsPerBlock = (inputs.get "threadsPerBlock").toNat ∧ grid.Bounded) ∧
      r = Resource.empty
  }
}

/-- Unsigned widening preserves the mathematical value. The runtime supplies the implementation. -/
def u8ToU64 : Function := {
  name := "u8.to-u64"
  implementation := .external
  signature := ⟨[⟨"x", .u8⟩], [⟨"result", .u64⟩]⟩
  behavior := {
    post := fun inputs outputs =>
      (outputs.get "result").toNat = (inputs.get "x").toNat
  }
  contract := {
    post := fun inputs outputs r =>
      ((outputs.get "result").toNat = (inputs.get "x").toNat) ∧ r = Resource.empty
  }
}

/-- Unsigned narrowing preserves the value modulo 256. -/
def u64ToU8 : Function := {
  name := "u64.to-u8"
  implementation := .external
  signature := ⟨[⟨"x", .u64⟩], [⟨"result", .u8⟩]⟩
  behavior := {
    post := fun inputs outputs =>
      (outputs.get "result").toNat = (inputs.get "x").toNat % 256
  }
  contract := {
    post := fun inputs outputs r =>
      ((outputs.get "result").toNat = (inputs.get "x").toNat % 256) ∧ r = Resource.empty
  }
}

/-- The machine's round-to-nearest-even BF16 profile, preserving and quieting NaNs. -/
def roundBF16 (x : F32) : BF16 :=
  let bits := x.bits.toNat
  let rounded := if bits / 8388608 % 256 == 255 && bits % 8388608 != 0 then
    (bits / 65536) ||| 64 else (bits + 32767 + (bits / 65536 % 2)) / 65536
  ⟨BitVec.ofNat 16 rounded⟩

/-- Widen BF16 by preserving its sign, exponent, and significand bits. -/
def widenBF16 (x : BF16) : F32 := ⟨BitVec.ofNat 32 (x.bits.toNat * 65536)⟩

/-- Exact operational behavior; the logical contract still promises only the type. -/
def f32ToBF16 : Function := {
  name := "f32.to-bf16"
  implementation := .external
  signature := ⟨[⟨"x", .f32⟩], [⟨"result", .bf16⟩]⟩
  behavior := { post := fun inputs outputs => outputs.get "result" = roundBF16 (inputs.get "x") }
}

/-- Exact operational behavior; the logical contract still promises only the type. -/
def bf16ToF32 : Function := {
  name := "bf16.to-f32"
  implementation := .external
  signature := ⟨[⟨"x", .bf16⟩], [⟨"result", .f32⟩]⟩
  behavior := { post := fun inputs outputs => outputs.get "result" = widenBF16 (inputs.get "x") }
}


/-- Numeric unsigned-to-binary32 conversion, rounded by Lean Float32 semantics. -/
def u64ToF32 : Function := {
  name := "u64.to-f32"
  implementation := .external
  signature := ⟨[⟨"x", .u64⟩], [⟨"result", .f32⟩]⟩
  behavior := { post := fun inputs outputs => (outputs.get "result").bits =
    BitVec.ofNat 32 (UInt64.ofNat (inputs.get "x").toNat).toFloat32.toBits.toNat }
  contract := { post := fun inputs outputs r => (outputs.get "result").bits =
    BitVec.ofNat 32 (UInt64.ofNat (inputs.get "x").toNat).toFloat32.toBits.toNat ∧ r = Resource.empty }
}

/-- Bit reinterpretation of the low 32 bits; this is not a numeric conversion. -/
def u64BitsToF32 : Function := {
  name := "u64.bits-to-f32"
  implementation := .external
  signature := ⟨[⟨"x", .u64⟩], [⟨"result", .f32⟩]⟩
  behavior := { post := fun inputs outputs => (outputs.get "result").bits = (inputs.get "x").setWidth 32 }
  contract := { post := fun inputs outputs r => (outputs.get "result").bits = (inputs.get "x").setWidth 32 ∧ r = Resource.empty }
}

/-- Expose the exact binary32 encoding, zero-extended to u64. -/
def f32BitsToU64 : Function := {
  name := "f32.bits-to-u64"
  implementation := .external
  signature := ⟨[⟨"x", .f32⟩], [⟨"result", .u64⟩]⟩
  behavior := { post := fun inputs outputs => outputs.get "result" = (inputs.get "x").bits.setWidth 64 }
  contract := { post := fun inputs outputs r => outputs.get "result" = (inputs.get "x").bits.setWidth 64 ∧ r = Resource.empty }
}

/-! External binary32 functions. Contracts specify result bits using Lean Float32's
math-library semantics; they do not assert transcendental error bounds.
The runtime supplies the implementations. -/

def f32Neg : Function := {
  name := "f32.neg"
  implementation := .external
  signature := ⟨[⟨"x", .f32⟩], [⟨"result", .f32⟩]⟩
  behavior := {
    post := fun inputs outputs => outputs.get "result" = (inputs.get "x").map (- ·)
  }
  contract := {
    post := fun inputs outputs r =>
      outputs.get "result" = (inputs.get "x").map (- ·) ∧ r = Resource.empty
  }
}

def f32Sqrt : Function := {
  name := "f32.sqrt"
  implementation := .external
  signature := ⟨[⟨"x", .f32⟩], [⟨"result", .f32⟩]⟩
  behavior := {
    post := fun inputs outputs => outputs.get "result" = (inputs.get "x").map Float32.sqrt
  }
  contract := {
    post := fun inputs outputs r =>
      outputs.get "result" = (inputs.get "x").map Float32.sqrt ∧ r = Resource.empty
  }
}

def f32Exp : Function := {
  name := "f32.exp"
  implementation := .external
  signature := ⟨[⟨"x", .f32⟩], [⟨"result", .f32⟩]⟩
  behavior := {
    post := fun inputs outputs => outputs.get "result" = (inputs.get "x").map Float32.exp
  }
  contract := {
    post := fun inputs outputs r =>
      outputs.get "result" = (inputs.get "x").map Float32.exp ∧ r = Resource.empty
  }
}

def f32Sin : Function := {
  name := "f32.sin"
  implementation := .external
  signature := ⟨[⟨"x", .f32⟩], [⟨"result", .f32⟩]⟩
  behavior := {
    post := fun inputs outputs => outputs.get "result" = (inputs.get "x").map Float32.sin
  }
  contract := {
    post := fun inputs outputs r =>
      outputs.get "result" = (inputs.get "x").map Float32.sin ∧ r = Resource.empty
  }
}

def f32Cos : Function := {
  name := "f32.cos"
  implementation := .external
  signature := ⟨[⟨"x", .f32⟩], [⟨"result", .f32⟩]⟩
  behavior := {
    post := fun inputs outputs => outputs.get "result" = (inputs.get "x").map Float32.cos
  }
  contract := {
    post := fun inputs outputs r =>
      outputs.get "result" = (inputs.get "x").map Float32.cos ∧ r = Resource.empty
  }
}

def f32Pow : Function := {
  name := "f32.pow"
  implementation := .external
  signature := ⟨[⟨"x", .f32⟩, ⟨"y", .f32⟩], [⟨"result", .f32⟩]⟩
  behavior := {
    post := fun inputs outputs => outputs.get "result" = (inputs.get "x").map₂ Float32.pow (inputs.get "y")
  }
  contract := {
    post := fun inputs outputs r =>
      outputs.get "result" = (inputs.get "x").map₂ Float32.pow (inputs.get "y") ∧ r = Resource.empty
  }
}

/-- Preserve the left operand unless it is less than the right operand,
including the corresponding signed-zero and NaN behavior. -/
def f32Max : Function := {
  name := "f32.max"
  implementation := .external
  signature := ⟨[⟨"x", .f32⟩, ⟨"y", .f32⟩], [⟨"result", .f32⟩]⟩
  behavior := {
    post := fun inputs outputs => outputs.get "result" = (inputs.get "x").map₂ (fun x y => if x < y then y else x) (inputs.get "y")
  }
  contract := {
    post := fun inputs outputs r =>
      outputs.get "result" = (inputs.get "x").map₂ (fun x y => if x < y then y else x) (inputs.get "y") ∧ r = Resource.empty
  }
}

/-- All standard-library external functions, shared by programs and policies. -/
def functions : Functions := [
  makeGrid,
  u8ToU64, u64ToU8, f32ToBF16, bf16ToF32, u64ToF32, u64BitsToF32, f32BitsToU64,
  f32Neg, f32Sqrt, f32Exp, f32Sin, f32Cos, f32Pow, f32Max]

end CatenaLean.Stdlib
