import CatenaLean.Semantics.Execution
namespace CatenaLean.Machine

abbrev Store := Execution.Store
abbrev Memories := List (MemRef × MemorySpace × MemRef)
abbrev Cells := Execution.Cells
abbrev Local := Execution.Local
abbrev Control := Execution.Control
abbrev Configuration := Execution.Configuration

/-- Canonical DSL transition. -/
abbrev step := Execution.step

def «initialize» (p : Execution.Program) (values : List Value) (heap : Cells) : Except String Configuration := do
  if p.body.hasLifetimes then throw "allocation/free statements currently execute through native code"
  unless values.map Value.type == p.parameters.map Parameter.type do throw "input signature mismatch"
  unless (p.parameters.map Parameter.name).Nodup do throw "duplicate parameter"
  unless (heap.map Prod.fst).Nodup do throw "duplicate heap cell"
  let buffers := values.filterMap fun v => match v with | .mem b => some b | _ => none
  unless (buffers.map (·.memory)).Nodup do throw "aliased owned buffers"
  unless buffers.all (fun b => b.byteLength < 2^64) do throw "mem extent exceeds ABI bounds"
  for v in values do
    unless v.type.isABI do throw s!"{v.type} cannot enter the host ABI"
  for (a, _) in heap do
    unless a.space == .global && a.blockId == 0 && buffers.any (fun b => b.memory == a.memory && a.index.toNat < b.byteLength) do
      throw "heap cell outside ABI buffers"
  unless heap.length == buffers.foldl (fun n b => n + b.byteLength) 0 do throw "incomplete ABI heap"
  return p.initialize values heap

inductive OutputShape where
  | scalar : Value → OutputShape
  | buffer : Nat → OutputShape

inductive OutputValue where
  | scalar : Value → OutputValue
  | buffer : List (BitVec 8) → OutputValue

private def outputType : OutputShape → Except String ValueType
  | .scalar v => do
    unless v.type.isABI && v.type != .mem do throw "expected an ABI scalar"
    return v.type
  | .buffer length => do
    unless length < 2^64 do throw "mem extent exceeds ABI bounds"
    return .mem

def validateOutputShape (p : Execution.Program) (outputs : List OutputShape) : Except String Unit := do
  let some types := p.outputs | throw "missing output signature"
  unless (← outputs.mapM outputType) == types do throw "output signature mismatch"

/-- Extract owned ABI outputs, enforcing the caller's byte limit before allocation. -/
def returnedOutput (p : Execution.Program) (c : Configuration) (maxBytes : Nat) :
    Except String (Option (List OutputValue)) := do
  let .returned values := c.control | return none
  validateOutputShape p (values.map fun v => match v with
    | .mem b => .buffer b.byteLength
    | _ => .scalar v)
  let buffers := values.filterMap fun v => match v with | .mem b => some b | _ => none
  unless (buffers.map (·.memory)).Nodup do throw "aliased owned outputs"
  let byteCount := buffers.foldl (fun n b => n + b.byteLength) 0
  unless byteCount ≤ maxBytes && byteCount ≤ c.heap.length do throw "output size limit exceeded"
  let outputs ← values.mapM fun v => do
    match v with
    | .mem b =>
      let bytes ← (List.range b.byteLength).mapM fun i => do
        let a : Address := ⟨.global, b.memory, BitVec.ofNat 64 i, 0⟩
        let some byte := Execution.read c.heap a | throw "missing output byte"
        return byte
      return OutputValue.buffer bytes
    | _ => return OutputValue.scalar v
  return some outputs

/-- Bounded canonical execution, counting actual transitions. -/
def advance (c : Configuration) (fuel : Nat) : Except String (Option String × Configuration × Nat) := do
  let mut current := c
  let mut count := 0
  for _ in [:fuel] do
    let (status, next) ← step current
    if status != "advanced" then return (some status, next, count)
    current := next
    count := count + 1
  return (current.control.terminal, current, count)

/-- Compare finite maps independently of entry order. The first occurrence wins. -/
private def sameMap [BEq α] [BEq β] (xs ys : List (α × β)) : Bool :=
  xs.all (fun (k, _) => xs.lookup k == ys.lookup k) &&
  ys.all (fun (k, _) => xs.lookup k == ys.lookup k)

private def sameLocal (a b : Local) : Bool :=
  sameMap a.store b.store && sameMap a.memories b.memories &&
    decide (a.context = b.context)

private def sameCells (a b : List Address) : Bool :=
  a.length == b.length && a.all (fun x => a.count x == b.count x)

private partial def sameControl (a b : Control) : Bool :=
  let blocksEqual := fun (xs ys : List (List Control)) =>
    xs.length == ys.length && (xs.zip ys).all (fun (xs, ys) =>
      xs.length == ys.length && (xs.zip ys).all (fun (x, y) => sameControl x y))
  match a, b with
  | .run s l, .run t m => s == t && sameLocal l m
  | .sequence a s l, .sequence b t m => sameControl a b && s == t && sameLocal l m
  | .invoke ds f vs l, .invoke es g ws m
  | .callReturn ds f vs l, .callReturn es g ws m => ds == es && f == g && vs == ws && sameLocal l m
  | .callFault ds f l, .callFault es g m => ds == es && f == g && sameLocal l m
  | .parallel xs l, .parallel ys m | .finished xs l, .finished ys m => blocksEqual xs ys && sameLocal l m
  | .sharedScope xs a, .sharedScope ys b => sameCells xs ys && sameControl a b
  | .done l, .done m => sameLocal l m
  | .returned vs, .returned ws => vs == ws
  | .abort, .abort => true
  | _, _ => false

def sameConfiguration (a b : Configuration) : Bool :=
  sameControl a.control b.control && sameMap a.heap b.heap

/-- Check exactly one canonical transition. -/
def checkTransition (before after : Configuration) : Except String Bool := do
  let (status, next) ← step before
  return status == "advanced" && sameConfiguration next after

end CatenaLean.Machine
