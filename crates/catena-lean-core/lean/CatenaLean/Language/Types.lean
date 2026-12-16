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
  | u8 | u64 | nat | f32 | bf16 | grid | mem | shared | buffer
  deriving Repr, DecidableEq

instance : ToString ValueType where
  toString
    | .u8 => "u8" | .u64 => "u64" | .f32 => "f32"
    | .grid => "grid" | .nat => "nat" | .buffer => "buffer"
    | .bf16 => "bf16" | .mem => "mem" | .shared => "shared"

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

/-- An owned host buffer: allocation identity and byte extent travel together. -/
structure Buffer where
  memory : MemRef
  byteLength : Nat
  deriving Repr, DecidableEq

abbrev ValueType.Denote : ValueType → Type
  | .u8 => BitVec 8
  | .u64 => BitVec 64
  | .nat => Nat
  | .buffer => Buffer
  | .f32 => F32
  | .bf16 => BF16
  | .grid => Grid
  | .mem => MemRef
  | .shared => MemRef

inductive Value where
  | u8 : BitVec 8 → Value
  | u64 : BitVec 64 → Value
  | nat : Nat → Value
  | buffer : Buffer → Value
  | f32 : F32 → Value
  | bf16 : BF16 → Value
  | mem : MemRef → Value
  | shared : MemRef → Value
  | grid : Grid → Value
  deriving Repr, DecidableEq

@[simp] def Value.localValue : Value → Option Value
  | .mem _ | .shared _ => none
  | value => some value

/-- ABI arguments bind names to a memory space and identity, not a native pointer. -/
def Value.memoryBinding : Value → Option (MemorySpace × MemRef)
  | .mem ref => some (.global, ref)
  | .buffer b => some (.global, b.memory)
  | .shared ref => some (.shared, ref)
  | _ => none

def ValueType.isMemory : ValueType → Bool
  | .mem | .shared => true
  | _ => false

def Value.type : Value → ValueType
  | .u8 _ => .u8 | .u64 _ => .u64 | .f32 _ => .f32
  | .grid _ => .grid | .nat _ => .nat | .buffer _ => .buffer
  | .bf16 _ => .bf16 | .mem _ => .mem | .shared _ => .shared

def Value.ofTyped : (t : ValueType) → t.Denote → Value
  | .u8, v => .u8 v | .u64, v => .u64 v | .f32, v => .f32 v
  | .grid, v => .grid v | .nat, v => .nat v | .buffer, v => .buffer v
  | .bf16, v => .bf16 v | .mem, v => .mem v | .shared, v => .shared v

@[simp] theorem Value.type_ofTyped (t : ValueType) (v : t.Denote) :
    (Value.ofTyped t v).type = t := by cases t <;> rfl

/-- Bare machine-value numerals are u64; u8 literals must be explicit. -/
instance (n : Nat) : OfNat Value n := ⟨.u64 (BitVec.ofNat 64 n)⟩

@[simp] theorem Value.numeral (n : Nat) :
    (OfNat.ofNat n : Value) = .u64 (BitVec.ofNat 64 n) := rfl

/-- Unsigned comparison; no implicit conversions between widths. -/
def Value.le : Value → Value → Option Bool
  | .nat a, .nat b => some (decide (a ≤ b))
  | .u8 a, .u8 b => some (decide (a.toNat ≤ b.toNat))
  | .u64 a, .u64 b => some (decide (a.toNat ≤ b.toNat))
  | _, _ => none

/-- Encoding equality, including allocation identities and launch grids. -/
def Value.eqBits : Value → Value → Option Bool
  | .nat a, .nat b => some (decide (a = b))
  | .mem a, .mem b => some (decide (a = b))
  | .grid a, .grid b => some (decide (a = b))
  | .u8 a, .u8 b => some (decide (a = b))
  | .u64 a, .u64 b => some (decide (a = b))
  | .f32 a, .f32 b => some (decide (a = b))
  | .bf16 a, .bf16 b => some (decide (a = b))
  | _, _ => none

end CatenaLean
