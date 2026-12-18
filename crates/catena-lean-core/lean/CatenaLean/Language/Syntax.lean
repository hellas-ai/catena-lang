import CatenaLean.Language.Contracts
import CatenaLean.Language.Arithmetic

namespace CatenaLean

abbrev State := Var → Value

def State.update (s : State) (x : Var) (value : Value) : State :=
  fun y => if y = x then value else s y

@[simp] theorem State.update_same (s : State) (x : Var) (value : Value) :
    s.update x value x = value := by simp [State.update]

@[simp] theorem State.update_other (s : State) (x y : Var) (value : Value)
    (h : y ≠ x) : s.update x value y = s y := by simp [State.update, h]

/-- Local values and arithmetic. Memory references have separate bindings. -/
inductive AExpr where
  | lit : Value → AExpr
  /-- Widen an unsigned integer to u64 without changing its value. -/
  | toU64 : AExpr → AExpr
  | memSize : AExpr → AExpr
  | var : Var → AExpr
  | thread : ThreadField → AExpr
  | add : AExpr → AExpr → AExpr
  | sub : AExpr → AExpr → AExpr
  | mul : AExpr → AExpr → AExpr
  | div : AExpr → AExpr → AExpr
  | mod : AExpr → AExpr → AExpr
  deriving Repr, DecidableEq

def AExpr.eval (s : State) (a : AExpr) (ctx : Option ThreadContext := none) : Option Value :=
  match a with
  | .lit v => some v
  | .toU64 a => do
      match ← a.eval s ctx with
      | .u8 n => some (.u64 (n.setWidth 64))
      | .u16 n => some (.u64 (n.setWidth 64))
      | .u32 n => some (.u64 (n.setWidth 64))
      | .u64 n => some (.u64 n)
      | _ => none
  | .memSize a => do
      let .mem b ← a.eval s ctx | none
      pure (.u64 (BitVec.ofNat 64 b.byteLength))
  | .var x => (s x).localValue
  | .thread field => do pure (.u64 ((← ctx).get field))
  | .add a b => do Value.arithmetic .add (← a.eval s ctx) (← b.eval s ctx)
  | .sub a b => do Value.arithmetic .sub (← a.eval s ctx) (← b.eval s ctx)
  | .mul a b => do Value.arithmetic .mul (← a.eval s ctx) (← b.eval s ctx)
  | .div a b => do Value.arithmetic .div (← a.eval s ctx) (← b.eval s ctx)
  | .mod a b => do Value.arithmetic .mod (← a.eval s ctx) (← b.eval s ctx)

def evalArgs (s : State) (args : List AExpr) (ctx : Option ThreadContext := none) : Option (List Value) :=
  match args with
  | [] => some []
  | a :: args => do pure ((← a.eval s ctx) :: (← evalArgs s args ctx))

inductive BExpr where
  | lit : Bool → BExpr
  /-- Scalar encoding equality, including the distinction between signed zeros. -/
  | eq : AExpr → AExpr → BExpr
  /-- Compare allocation identities without exposing identity-only values. -/
  | sameMemory : AExpr → AExpr → BExpr
  | le : AExpr → AExpr → BExpr
  | not : BExpr → BExpr
  | and : BExpr → BExpr → BExpr
  deriving Repr, DecidableEq

def BExpr.eval (s : State) (b : BExpr) (ctx : Option ThreadContext := none) : Option Bool :=
  match b with
  | .lit b => some b
  | .eq a b => do Value.eqBits (← a.eval s ctx) (← b.eval s ctx)
  | .sameMemory a b => do
      let .mem x ← a.eval s ctx | none
      let .mem y ← b.eval s ctx | none
      pure (decide (x.memory = y.memory))
  | .le a b => do Value.le (← a.eval s ctx) (← b.eval s ctx)
  | .not b => do pure (!(← b.eval s ctx))
  | .and a b => do pure ((← a.eval s ctx) && (← b.eval s ctx))

/-- Program memory reference: a fixed memory identifier and an evaluated byte index. -/
structure Location where
  memory : MemRef
  index : AExpr
  deriving Repr, DecidableEq

/-- ABI parameter names resolve to actual memory identities. This preserves aliasing:
passing the same memory to two parameters does not make two heaps. -/
abbrev MemoryEnv := MemRef → Option (MemorySpace × MemRef)

def MemoryEnv.bind (env : MemoryEnv) (id : MemRef) (binding : MemorySpace × MemRef) : MemoryEnv :=
  fun other => if other = id then some binding else env other

def MemoryEnv.bindArgs : List Parameter → List Value → MemoryEnv
  | p :: ps, v :: vs =>
      let rest := MemoryEnv.bindArgs ps vs
      match v.memoryBinding with
      | some binding => rest.bind ⟨p.name⟩ binding
      | none => rest
  | _, _ => fun _ => none

/-- A block-local byte region. Its size is evaluated by the host at launch. -/
structure SharedDecl where
  name : MemRef
  size : AExpr
  deriving Repr, DecidableEq

inductive Stmt where
  /-- Allocate zeroed global bytes and bind the descriptor within the continuation. -/
  | memAlloc : Var → AExpr → Stmt → Stmt
  /-- Consume a live allocation before running the continuation. -/
  | memFree : Var → Stmt → Stmt
  | skip : Stmt
  | assign : Var → AExpr → Stmt
  /-- Byte accesses use memory identifiers, never arithmetic mem expressions. -/
  | read : Var → Location → Stmt
  | write : Location → AExpr → Stmt
  | seq : Stmt → Stmt → Stmt
  | ifThenElse : BExpr → Stmt → Stmt → Stmt
  | whileDo : BExpr → Stmt → Stmt
  | call : List Var → String → List AExpr → Stmt
  | ret : List AExpr → Stmt
  /-- Synchronize all threads in the current block. -/
  | barrier : Nat → Stmt
  /-- Run the body on the grid stored in a local variable, then resume the host. -/
  | parallelFor (grid : Var) (body : Stmt) (shared : List SharedDecl := []) : Stmt
  deriving Repr, DecidableEq

/-- Lifetime operations require the allocation semantics. This is independent of
whether a backend supports their execution at a particular location. -/
def Stmt.hasLifetimes : Stmt → Bool
  | .memAlloc .. | .memFree .. => true
  | .seq a b | .ifThenElse _ a b => a.hasLifetimes || b.hasLifetimes
  | .whileDo _ b | .parallelFor _ b _ => b.hasLifetimes
  | _ => false

/-- External implementations are resolved through the consumer-supplied environment. -/
inductive Implementation where
  | defined : Stmt → Implementation
  | external : Implementation

inductive ExecutionDomain where
  | host | kernel
  deriving Repr, DecidableEq

structure Function where
  name : String
  signature : Signature
  contract : Contract signature := {}
  /-- Used only for external calls; independent of the logical contract. -/
  behavior : ExternalBehavior signature := {}
  locals : List Parameter := []
  implementation : Implementation
  domain : ExecutionDomain := .host

/-- Whether a declaration requires a runtime implementation. This does not mark it
trusted: only the consumer may supply such declarations to program assembly. -/
def Function.isExternal (f : Function) : Bool :=
  match f.implementation with | .external => true | .defined _ => false

/-- Abstract allowed results of an external declaration. No implementation is run. -/
def Function.Allows (f : Function) (args results : List Value) : Prop :=
  ∃ inputs : InputValues f.signature, ∃ outputs : OutputValues f.signature,
    inputs.toList = args ∧ outputs.toList = results ∧
    f.behavior.pre inputs ∧ f.behavior.post inputs outputs

/-- Faults allowed by an external declaration's behavior. -/
def Function.Fails (f : Function) (args : List Value) : Prop :=
  ∃ inputs : InputValues f.signature, inputs.toList = args ∧ f.behavior.fault inputs

/-- Functions precede their dependencies; only the tail is visible in a body. -/
abbrev Functions := List Function

def Functions.resolve : Functions → String → Option (Function × Functions)
  | [], _ => none
  | f :: fs, name => if f.name = name then some (f, fs) else Functions.resolve fs name

theorem Functions.resolve_mem (h : Functions.resolve fs name = some (f, prior)) : f ∈ fs := by
  induction fs with
  | nil => simp [Functions.resolve] at h
  | cons head tail ih =>
      simp only [Functions.resolve] at h
      split at h
      · cases h; exact List.mem_cons_self
      · exact List.mem_cons_of_mem _ (ih h)

theorem Functions.resolve_name (h : Functions.resolve fs name = some (f, prior)) : f.name = name := by
  induction fs with
  | nil => simp [Functions.resolve] at h
  | cons head tail ih =>
    simp only [Functions.resolve] at h
    split at h
    · cases h; assumption
    · exact ih h

def State.bind (s : State) : List Var → List Value → State
  | x :: xs, v :: vs =>
      match v.localValue with
      | some value => (s.update x value).bind xs vs
      | none => s.bind xs vs
  | _, _ => s

/-- Undeclared/uninitialized slots are inaccessible to validated programs. -/
def Function.initial (f : Function) (args : List Value) : State :=
  State.bind (fun _ => 0) (f.signature.inputs.map Parameter.name) args

/-- Memory arguments are bound independently of locals and never assigned. -/
def Function.memoryEnv (f : Function) (args : List Value) : MemoryEnv :=
  MemoryEnv.bindArgs f.signature.inputs args

def AExpr.reads : AExpr → List Var
  | .lit _ | .thread _ => []
  | .var x => [x]
  | .toU64 a | .memSize a => a.reads
  | .add a b | .sub a b | .mul a b | .div a b | .mod a b => a.reads ++ b.reads

def BExpr.reads : BExpr → List Var
  | .lit _ => []
  | .eq a b | .sameMemory a b | .le a b => a.reads ++ b.reads
  | .not b => b.reads
  | .and a b => a.reads ++ b.reads

/-- Shared memory is supplied separately from locals at kernel entry. -/
def contextMemories : List Parameter := [⟨"shared", .shared⟩]

/-- ABI binding resolves the memory name; only the scalar index is evaluated.
Validity of an address is determined separately by membership in the heap domain. -/
def Location.eval (location : Location) (memories : MemoryEnv) (store : State) (ctx : Option ThreadContext := none) : Option Address := do
  let (space, memory) ← memories location.memory
  let .u64 index ← location.index.eval store ctx | none
  pure ⟨space, memory, index, if space == .shared then (ctx.map fun t => t.2.blockId.val).getD 0 else 0⟩

theorem Location.eval_congr (left right : Location) (memories : MemoryEnv) (store : State)
    (hmemory : memories left.memory = memories right.memory)
    (hindex : left.index.eval store = right.index.eval store) :
    left.eval memories store = right.eval memories store := by
  simp only [Location.eval, hmemory, hindex]

end CatenaLean
