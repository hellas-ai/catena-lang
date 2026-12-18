namespace CatenaLean

/-- One-dimensional launch geometry. Launches reject empty or overflowing grids. -/
structure Grid where
  blockCount : Nat
  threadsPerBlock : Nat
  deriving Repr, DecidableEq

def Grid.valid (g : Grid) : Bool :=
  0 < g.blockCount && 0 < g.threadsPerBlock && g.blockCount * g.threadsPerBlock < 2^64

/-- Arithmetic bounds promised by grid construction. -/
def Grid.Bounded (g : Grid) : Prop := g.valid = true

/-- Valid coordinates in a particular grid. The global ID is derived, never
supplied independently, so the three indices cannot disagree. -/
structure Thread (grid : Grid) where
  blockId : Fin grid.blockCount
  inBlockThreadId : Fin grid.threadsPerBlock
  deriving Repr, DecidableEq

def Thread.threadId (t : Thread g) : Nat :=
  t.blockId.val * g.threadsPerBlock + t.inBlockThreadId.val

/-- A thread and its grid, used as read-only execution context. -/
abbrev ThreadContext := (g : Grid) × Thread g

inductive ThreadField where
  | threadId | blockId | inBlockThreadId | blockCount | threadsPerBlock
  deriving Repr, DecidableEq

def ThreadContext.get (ctx : ThreadContext) (field : ThreadField) : BitVec 64 :=
  BitVec.ofNat 64 (match field with
    | .threadId => ctx.2.threadId
    | .blockId => ctx.2.blockId.val
    | .inBlockThreadId => ctx.2.inBlockThreadId.val
    | .blockCount => ctx.1.blockCount
    | .threadsPerBlock => ctx.1.threadsPerBlock)

inductive ValueType where
  | bool | u16 | u32 | u8 | u64 | f32 | bf16 | grid | shared | mem
  deriving Repr, DecidableEq

instance : ToString ValueType where
  toString
    | .bool => "bool" | .u16 => "u16" | .u32 => "u32"
    | .u8 => "u8" | .u64 => "u64" | .f32 => "f32"
    | .grid => "grid" | .mem => "mem"
    | .bf16 => "bf16" | .shared => "shared"

/-- All binary32 encodings are preserved, including signed zeros and NaN payloads.
Arithmetic semantics are defined separately in Arithmetic. -/
structure F32 where
  bits : BitVec 32
  deriving Repr, DecidableEq

/-- BF16 storage. As in catena2, arithmetic needs an explicit widening operation. -/
structure BF16 where
  bits : BitVec 16
  deriving Repr, DecidableEq

/-- Memory names are distinct from local variable names. -/
structure MemRef where
  name : String
  deriving Repr, DecidableEq

instance : Coe String MemRef := ⟨MemRef.mk⟩
instance : ToString MemRef := ⟨MemRef.name⟩

/-- Global and block-shared cells inhabit disjoint address spaces. -/
inductive MemorySpace where
  | global | shared
  deriving Repr, DecidableEq

/-- A runtime-owned memory descriptor: allocation identity and byte extent travel together. -/
structure Mem where
  memory : MemRef
  byteLength : Nat
  deriving Repr, DecidableEq

abbrev ValueType.Denote : ValueType → Type
  | .bool => Bool
  | .u16 => BitVec 16
  | .u32 => BitVec 32
  | .u8 => BitVec 8
  | .u64 => BitVec 64
  | .mem => Mem
  | .f32 => F32
  | .bf16 => BF16
  | .grid => Grid
  | .shared => MemRef

inductive Value where
  | bool : Bool → Value
  | u16 : BitVec 16 → Value
  | u32 : BitVec 32 → Value
  | u8 : BitVec 8 → Value
  | u64 : BitVec 64 → Value
  | mem : Mem → Value
  | f32 : F32 → Value
  | bf16 : BF16 → Value
  | shared : MemRef → Value
  | grid : Grid → Value
  deriving Repr, DecidableEq

@[simp] def Value.localValue : Value → Option Value
  | .shared _ => none
  | value => some value

/-- ABI arguments bind names to a memory space and identity, not a native pointer. -/
def Value.memoryBinding : Value → Option (MemorySpace × MemRef)
  | .mem b => some (.global, b.memory)
  | .shared ref => some (.shared, ref)
  | _ => none

def ValueType.isHandle : ValueType → Bool
  | .shared => true
  | _ => false

def Value.type : Value → ValueType
  | .bool _ => .bool | .u16 _ => .u16 | .u32 _ => .u32
  | .u8 _ => .u8 | .u64 _ => .u64 | .f32 _ => .f32
  | .grid _ => .grid | .mem _ => .mem
  | .bf16 _ => .bf16 | .shared _ => .shared

def Value.ofTyped : (t : ValueType) → t.Denote → Value
  | .bool, v => .bool v | .u16, v => .u16 v | .u32, v => .u32 v
  | .u8, v => .u8 v | .u64, v => .u64 v | .f32, v => .f32 v
  | .grid, v => .grid v | .mem, v => .mem v
  | .bf16, v => .bf16 v | .shared, v => .shared v

@[simp] theorem Value.type_ofTyped (t : ValueType) (v : t.Denote) :
    (Value.ofTyped t v).type = t := by cases t <;> rfl

/-- Bare machine-value numerals are u64; u8 literals must be explicit. -/
instance (n : Nat) : OfNat Value n := ⟨.u64 (BitVec.ofNat 64 n)⟩

@[simp] theorem Value.numeral (n : Nat) :
    (OfNat.ofNat n : Value) = .u64 (BitVec.ofNat 64 n) := rfl

/-- Unsigned comparison; no implicit conversions between widths. -/
def Value.le : Value → Value → Option Bool
  | .u16 a, .u16 b => some (decide (a.toNat ≤ b.toNat))
  | .u32 a, .u32 b => some (decide (a.toNat ≤ b.toNat))
  | .u8 a, .u8 b => some (decide (a.toNat ≤ b.toNat))
  | .u64 a, .u64 b => some (decide (a.toNat ≤ b.toNat))
  | _, _ => none

/-- Encoding equality, including allocation identities and launch grids. -/
def Value.eqBits : Value → Value → Option Bool
  | .bool a, .bool b => some (decide (a = b))
  | .u16 a, .u16 b => some (decide (a = b))
  | .u32 a, .u32 b => some (decide (a = b))
  | .grid a, .grid b => some (decide (a = b))
  | .u8 a, .u8 b => some (decide (a = b))
  | .u64 a, .u64 b => some (decide (a = b))
  | .f32 a, .f32 b => some (decide (a = b))
  | .bf16 a, .bf16 b => some (decide (a = b))
  | _, _ => none

/-- Public host ABI kinds. Other value types remain available inside programs. -/
def ValueType.isABI : ValueType → Bool
  | .bool | .u8 | .u16 | .u32 | .u64 | .f32 | .bf16 | .mem => true
  | _ => false

end CatenaLean
