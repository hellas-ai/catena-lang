import CatenaLean.Logic.Lifetime
import Lean
import CatenaLean.Semantics.Execution.State
import CatenaLean.Stdlib.Validation
import CatenaLean.Stdlib.Program

namespace CatenaLean.Decode
open Lean

abbrev D := ReaderT Lean.Environment (StateT Nat (Except String))
def reduced (e : Expr) : D Expr := do
  let fuel ← get
  if fuel == 0 then throw "DSL decoding node limit (100000) exceeded"
  set (fuel - 1)
  match Kernel.whnf (← read) {} e with
  | .ok e => return e
  | .error _ => throw "export expression reduction failed"
def constructor (e : Expr) : D (Name × Array Expr) := do
  let e ← reduced e
  let .const n _ := e.getAppFn | throw "expected constructor application"
  return (n, e.getAppArgs)
def expect (e : Expr) (n : Name) (arity : Nat) : D (Array Expr) := do
  let (actual, xs) ← constructor e
  unless actual == n && xs.size == arity do throw s!"expected {n}/{arity}, got {actual}/{xs.size}"
  return xs
partial def nat (e : Expr) : D Nat := do
  match ← reduced e with
  | .lit (.natVal n) => return n
  | .const ``Nat.zero _ => return 0
  | e => let a ← expect e ``Nat.succ 1; return (← nat a[0]!) + 1
partial def list (e : Expr) (f : Expr → D α) : D (List α) := do
  let (n, a) ← constructor e
  if n == ``List.nil && a.size == 1 then return []
  unless n == ``List.cons && a.size == 3 do throw "expected List constructor"
  return (← f a[1]!) :: (← list a[2]! f)
def bitNat (e : Expr) : D Nat := do
  let a ← expect e ``BitVec.ofFin 2
  let a ← expect a[1]! ``Fin.mk 3
  nat a[1]!
def string (e : Expr) : D String := do
  let e ← reduced e
  if let .lit (.strVal s) := e then return s
  let a ← expect e ``String.ofByteArray 2
  let a ← expect a[0]! ``ByteArray.mk 1
  let a ← expect a[0]! ``Array.mk 2
  let bytes ← list a[1]! fun e => do
    let a ← expect e ``UInt8.ofBitVec 1
    let n ← bitNat a[0]!
    unless n < 256 do throw "invalid UTF-8 byte"
    return UInt8.ofNat n
  match String.fromUTF8? (ByteArray.mk bytes.toArray) with
  | some s => return s | none => throw "invalid UTF-8"

private def boundedBits (width : Nat) (e : Expr) : D (BitVec width) := do
  let n ← bitNat e
  unless n < 2^width do throw s!"value exceeds {width} bits"
  return BitVec.ofNat width n

private def boolean (e : Expr) : D Bool := do
  let (n, a) ← constructor e
  unless a.isEmpty && (n == ``Bool.true || n == ``Bool.false) do throw "expected Bool"
  return n == ``Bool.true

private def inspect (e : Expr) (depth : Nat) : D (Name × Array Expr) := do
  if depth == 0 then throw "DSL nesting limit (256) exceeded"
  constructor e
private def arity (n : Name) (a : Array Expr) (count : Nat) : D Unit := do
  unless a.size == count do throw s!"wrong arity for {n}"

def valueType (e : Expr) (depth : Nat := 256) : D ValueType := do
  let (n, a) ← inspect e depth
  match n with
  | ``ValueType.bool => arity n a 0; return .bool
  | ``ValueType.u16 => arity n a 0; return .u16
  | ``ValueType.u32 => arity n a 0; return .u32
  | ``ValueType.u8 => arity n a 0; return .u8
  | ``ValueType.u64 => arity n a 0; return .u64
  | ``ValueType.f32 => arity n a 0; return .f32
  | ``ValueType.bf16 => arity n a 0; return .bf16
  | ``ValueType.grid => arity n a 0; return .grid
  | ``ValueType.shared => arity n a 0; return .shared
  | ``ValueType.mem => arity n a 0; return .mem
  | _ => throw s!"expected ValueType constructor, got {n}"

def threadField (e : Expr) (depth : Nat := 256) : D ThreadField := do
  let (n, a) ← inspect e depth
  match n with
  | ``ThreadField.threadId => arity n a 0; return .threadId
  | ``ThreadField.blockId => arity n a 0; return .blockId
  | ``ThreadField.inBlockThreadId => arity n a 0; return .inBlockThreadId
  | ``ThreadField.blockCount => arity n a 0; return .blockCount
  | ``ThreadField.threadsPerBlock => arity n a 0; return .threadsPerBlock
  | _ => throw s!"expected ThreadField constructor, got {n}"

def memory (e : Expr) (depth : Nat := 256) : D MemRef := do
  let (n, a) ← inspect e depth
  match n with
  | ``MemRef.mk => arity n a 1; return ⟨← string a[0]!⟩
  | _ => throw s!"expected MemRef constructor, got {n}"

def grid (e : Expr) (depth : Nat := 256) : D Grid := do
  let (n, a) ← inspect e depth
  match n with
  | ``Grid.mk => arity n a 2; return ⟨← nat a[0]!, ← nat a[1]!⟩
  | _ => throw s!"expected Grid constructor, got {n}"

def mem (e : Expr) (depth : Nat := 256) : D Mem := do
  let (n, a) ← inspect e depth
  match n with
  | ``Mem.mk => arity n a 2; return ⟨(← memory a[0]! (depth-1)), ← nat a[1]!⟩
  | _ => throw s!"expected Mem constructor, got {n}"

def float32 (e : Expr) (depth : Nat := 256) : D F32 := do
  let (n, a) ← inspect e depth
  match n with
  | ``F32.mk => arity n a 1; return ⟨← boundedBits 32 a[0]!⟩
  | _ => throw s!"expected F32 constructor, got {n}"

def bfloat16 (e : Expr) (depth : Nat := 256) : D BF16 := do
  let (n, a) ← inspect e depth
  match n with
  | ``BF16.mk => arity n a 1; return ⟨← boundedBits 16 a[0]!⟩
  | _ => throw s!"expected BF16 constructor, got {n}"

def value (e : Expr) (depth : Nat := 256) : D Value := do
  let (n, a) ← inspect e depth
  match n with
  | ``Value.bool => arity n a 1; return .bool (← boolean a[0]!)
  | ``Value.u16 => arity n a 1; return .u16 (← boundedBits 16 a[0]!)
  | ``Value.u32 => arity n a 1; return .u32 (← boundedBits 32 a[0]!)
  | ``Value.u8 => arity n a 1; return .u8 (← boundedBits 8 a[0]!)
  | ``Value.u64 => arity n a 1; return .u64 (← boundedBits 64 a[0]!)
  | ``Value.f32 => arity n a 1; return .f32 (← float32 a[0]! (depth-1))
  | ``Value.bf16 => arity n a 1; return .bf16 (← bfloat16 a[0]! (depth-1))
  | ``Value.shared => arity n a 1; return .shared (← memory a[0]! (depth-1))
  | ``Value.grid => arity n a 1; return .grid (← grid a[0]! (depth-1))
  | ``Value.mem => arity n a 1; return .mem (← mem a[0]! (depth-1))
  | _ => throw s!"expected Value constructor, got {n}"

partial def aexpr (e : Expr) (depth : Nat := 256) : D AExpr := do
  let (n, a) ← inspect e depth
  match n with
  | ``AExpr.lit => arity n a 1; return .lit (← value a[0]! (depth-1))
  | ``AExpr.var => arity n a 1; return .var (← string a[0]!)
  | ``AExpr.thread => arity n a 1; return .thread (← threadField a[0]! (depth-1))
  | ``AExpr.toU64 => arity n a 1; return .toU64 (← aexpr a[0]! (depth-1))
  | ``AExpr.memSize => arity n a 1; return .memSize (← aexpr a[0]! (depth-1))
  | ``AExpr.add => arity n a 2; return .add (← aexpr a[0]! (depth-1)) (← aexpr a[1]! (depth-1))
  | ``AExpr.sub => arity n a 2; return .sub (← aexpr a[0]! (depth-1)) (← aexpr a[1]! (depth-1))
  | ``AExpr.mul => arity n a 2; return .mul (← aexpr a[0]! (depth-1)) (← aexpr a[1]! (depth-1))
  | ``AExpr.div => arity n a 2; return .div (← aexpr a[0]! (depth-1)) (← aexpr a[1]! (depth-1))
  | ``AExpr.mod => arity n a 2; return .mod (← aexpr a[0]! (depth-1)) (← aexpr a[1]! (depth-1))
  | _ => throw s!"expected AExpr constructor, got {n}"

partial def bexpr (e : Expr) (depth : Nat := 256) : D BExpr := do
  let (n, a) ← inspect e depth
  match n with
  | ``BExpr.lit => arity n a 1; return .lit (← boolean a[0]!)
  | ``BExpr.not => arity n a 1; return .not (← bexpr a[0]! (depth-1))
  | ``BExpr.and => arity n a 2; return .and (← bexpr a[0]! (depth-1)) (← bexpr a[1]! (depth-1))
  | ``BExpr.sameMemory => arity n a 2; return .sameMemory (← aexpr a[0]! (depth-1)) (← aexpr a[1]! (depth-1))
  | ``BExpr.eq => arity n a 2; return .eq (← aexpr a[0]! (depth-1)) (← aexpr a[1]! (depth-1))
  | ``BExpr.le => arity n a 2; return .le (← aexpr a[0]! (depth-1)) (← aexpr a[1]! (depth-1))
  | _ => throw s!"expected BExpr constructor, got {n}"

def location (e : Expr) (depth : Nat := 256) : D Location := do
  let (n, a) ← inspect e depth
  match n with
  | ``Location.mk => arity n a 2; return ⟨(← memory a[0]! (depth-1)), (← aexpr a[1]! (depth-1))⟩
  | _ => throw s!"expected Location constructor, got {n}"

def sharedDecl (e : Expr) (depth : Nat := 256) : D SharedDecl := do
  let (n, a) ← inspect e depth
  match n with
  | ``SharedDecl.mk => arity n a 2; return ⟨(← memory a[0]! (depth-1)), (← aexpr a[1]! (depth-1))⟩
  | _ => throw s!"expected SharedDecl constructor, got {n}"

partial def statement (e : Expr) (depth : Nat := 256) : D Stmt := do
  let (n, a) ← inspect e depth
  match n with
  | ``Stmt.memAlloc => arity n a 3; return .memAlloc (← string a[0]!) (← aexpr a[1]! (depth-1)) (← statement a[2]! (depth-1))
  | ``Stmt.memFree => arity n a 2; return .memFree (← string a[0]!) (← statement a[1]! (depth-1))
  | ``Stmt.skip => arity n a 0; return .skip
  | ``Stmt.assign => arity n a 2; return .assign (← string a[0]!) (← aexpr a[1]! (depth-1))
  | ``Stmt.read => arity n a 2; return .read (← string a[0]!) (← location a[1]! (depth-1))
  | ``Stmt.write => arity n a 2; return .write (← location a[0]! (depth-1)) (← aexpr a[1]! (depth-1))
  | ``Stmt.seq => arity n a 2; return .seq (← statement a[0]! (depth-1)) (← statement a[1]! (depth-1))
  | ``Stmt.ifThenElse => arity n a 3; return .ifThenElse (← bexpr a[0]! (depth-1)) (← statement a[1]! (depth-1)) (← statement a[2]! (depth-1))
  | ``Stmt.whileDo => arity n a 2; return .whileDo (← bexpr a[0]! (depth-1)) (← statement a[1]! (depth-1))
  | ``Stmt.call => arity n a 3; return .call (← list a[0]! string) (← string a[1]!) (← list a[2]! (fun e => aexpr e (depth-1)))
  | ``Stmt.ret => arity n a 1; return .ret (← list a[0]! (fun e => aexpr e (depth-1)))
  | ``Stmt.barrier => arity n a 1; return .barrier (← nat a[0]!)
  | ``Stmt.parallelFor => arity n a 3; return .parallelFor (← string a[0]!) (← statement a[1]! (depth-1)) (← list a[2]! (fun e => sharedDecl e (depth-1)))
  | _ => throw s!"expected Stmt constructor, got {n}"

def parameter (e : Expr) (depth : Nat := 256) : D Parameter := do
  let (n, a) ← inspect e depth
  match n with
  | ``Parameter.mk => arity n a 2; return ⟨← string a[0]!, (← valueType a[1]! (depth-1))⟩
  | _ => throw s!"expected Parameter constructor, got {n}"

/-- Extract data through kernel reduction, without executing producer native code
or passing through the external JSON program format. The verifier supplies a
kernel-checked environment after proof and trusted-environment checks. -/
def program (env : Lean.Environment) (name : Name) : Except String Execution.Program := do
  let some ci := env.find? name | throw "program declaration not found"
  unless ci.levelParams.isEmpty do throw "program must be a closed declaration"
  let action : D Execution.Program := do
    let (n, a) ← inspect (.const name []) 256
    arity n a 4
    let parameters ← list a[0]! (fun e => parameter e)
    let outputs ← list a[3]! (fun e => valueType e)
    unless n == ``Stdlib.Program.mk do throw "expected Stdlib.Program"
    return { parameters, body := ← statement a[1]!, outputs := some outputs }
  let (p, _) ← (action env).run 100000
  Stdlib.Validation.validateCalls p.body
  return p
end CatenaLean.Decode
