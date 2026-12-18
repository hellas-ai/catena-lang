import CatenaLean.Semantics.Execution.State
import CatenaLean.Stdlib.Runtime

namespace CatenaLean.Execution
open Stdlib.Runtime

/-- The DSL's local rule exposes either a transition, a residual context, or a
parallel region. This is the computable implementation of the interleaving rules.
Functions here only rebuild residual configurations, never execute a command. -/
inductive Action where
  | stop
  | next : Configuration → Action
  | context : Configuration → (Configuration → Configuration) → Action
  | schedule : List (List Control) → Local → Cells → Action

/-- Label-matched collective releases, in block order. Offers are not steps. -/
def releases (blocks : List (List Control)) (caller : Local) (heap : Cells) : List Configuration :=
  (List.range blocks.length).filterMap fun bi =>
    let ts := blocks[bi]!
    let offers := ts.map offer
    if !ts.isEmpty && offers.all Option.isSome then
      let label := offers.head!.get!.1
      if offers.all (fun x => x.get!.1 == label) then
        some ⟨.parallel (blocks.set bi (offers.map (fun x => x.get!.2))) caller, heap⟩
      else none
    else none

/-- Replace one participant. Fault propagation is a separate interleaving step. -/
def threadResult (blocks : List (List Control)) (caller : Local)
    (bi ti : Nat) (n : Configuration) : Configuration :=
  ⟨.parallel (blocks.set bi (blocks[bi]!.set ti n.control)) caller,n.heap⟩

/-- One syntax-directed local rule. Resource limits do not change the mathematical
DSL relation. Native operations retain the pinned execution profile. -/
def unfold (c : Configuration) : Except String Action := do
  let heap := c.heap
  let next (control : Control) (h : Cells := heap) := Action.next ⟨control,h⟩
  let done (l : Local) := next (.done l)
  let fault := next .abort
  match c.control with
  | .run stmt l =>
    match stmt with
    | .skip => return done l
    | .memAlloc .. | .memFree .. => return .stop
    | .barrier _ => return .stop
    | .assign x a =>
      let some v := eval l a | return fault
      return done { l with store := put l.store x v }
    | .read x a =>
      let some a := location l a | return fault
      let some v := read heap a | return fault
      return done { l with store := put l.store x (.u8 v) }
    | .write a v =>
      let some a := location l a | return fault
      let some (.u8 v) := eval l v | return fault
      let some h := write heap a v | return fault
      return next (.done l) h
    | .seq a b => return next (.sequence (.run a l) b l)
    | .ifThenElse b yes no =>
      let some b := test l b | return fault
      return next (.run (if b then yes else no) l)
    | .whileDo b body =>
      let some b := test l b | return fault
      return if b then next (.sequence (.run body l) stmt l) else done l
    | .ret xs =>
      let some vs := arguments l xs | return fault
      return next (.returned vs)
    | .call dst name xs =>
      let f ← operation name
      let some vs := arguments l xs | return fault
      unless vs.map Value.type == f.signature.inputs.map Parameter.type &&
          dst.length == f.signature.outputs.length && dst.Nodup do return fault
      return next (.invoke dst name vs l)
    | .parallelFor g body declarations =>
      let .grid grid := storeState l.store g | return fault
      unless grid.valid do return fault
      let some sizes := SharedDecl.evaluate declarations (storeState l.store) | return fault
      let used := if declarations.isEmpty then [] else sharedNames heap
      let stem := "_" ++ String.join (used.mergeSort (· ≤ ·))
      let layout := SharedLayout.named sizes stem
      let memories := layout.regions.map (fun (n, m, _) => (n, .shared, m)) ++ l.memories
      let blocks := (List.finRange grid.blockCount).map fun b =>
        (List.finRange grid.threadsPerBlock).map fun t =>
          Control.run body { l with memories, context := some ⟨grid, ⟨b, t⟩⟩ }
      if declarations.isEmpty then return next (.parallel blocks l)
      let cells := layout.cells grid
      return next (.sharedScope cells (.parallel blocks l)) (allocate heap cells)
  | .sequence active following caller =>
    match active with
    | .done resultLocal | .finished _ resultLocal =>
      return next (.run following { caller with store := resultLocal.store })
    | .returned vs => return next (.returned vs)
    | .abort => return fault
    | _ => return .context ⟨active,heap⟩ fun n => ⟨sequence n.control following caller,n.heap⟩
  | .invoke dst name vs l =>
    match ← invoke name vs with
    | none => return next (.callFault dst name l)
    | some vs => return next (.callReturn dst name vs l)
  | .callFault _ _ _ => return fault
  | .callReturn dst name vs l =>
    let f ← operation name
    unless vs.map Value.type == f.signature.outputs.map Parameter.type do return fault
    return done { l with store := bindValues l.store dst vs }
  | .sharedScope cells active =>
    match active with
    | .done _ | .returned _ | .finished _ _ | .abort =>
      return next active (release heap cells)
    | _ => return .context ⟨active,heap⟩ fun n => ⟨.sharedScope cells n.control,n.heap⟩
  | .parallel blocks caller =>
    if blocks.any (fun ts => ts.any (fun t => match t with | .abort => true | _ => false)) then
      return fault
    if blocks.all (fun ts => ts.all Control.completed) then
      return next (.finished blocks caller)
    return .schedule blocks caller heap
  | .done _ | .returned _ | .finished _ _ | .abort => return .stop

/-- Scan participants in order, executing only until the first enabled step.
A waiting participant contributes no transition. -/
def firstRunnable (step : α → Except String (Option β))
    : List α → Except String (Option (Nat × β))
  | [] => .ok none
  | c :: cs =>
    match step c with
    | .error e => .error e
    | .ok (some n) => .ok (some (0,n))
    | .ok none => (firstRunnable step cs).map (Option.map fun (i,n) => (i+1,n))

/-- E: first runnable participant, otherwise first collective release. The depth
budget bounds traversal of residual contexts; it never counts semantic steps. -/
def advance : Nat → Configuration → Except String (Option Configuration)
  | 0, _ => .error "control traversal budget exhausted"
  | fuel+1, c =>
    match unfold c with
    | .error e => .error e
    | .ok .stop => .ok none
    | .ok (.next n) => .ok (some n)
    | .ok (.context active resume) => (advance fuel active).map (Option.map resume)
    | .ok (.schedule blocks caller heap) =>
      match firstRunnable (fun threads =>
          firstRunnable (fun t => advance fuel ⟨t,heap⟩) threads) blocks with
      | .error e => .error e
      | .ok (some (bi,ti,n)) => .ok (some (threadResult blocks caller bi ti n))
      | .ok none => .ok (releases blocks caller heap).head?

def successor (c : Configuration) : Except String (Option Configuration) :=
  advance (controlDepth c.control) c

/-- API status observation. Terminal observations are not semantic transitions. -/
def step (c : Configuration) : Except String (String × Configuration) :=
  match c.control.terminal with
  | some status => .ok (status,c)
  | none =>
    match successor c with
    | .error e => .error e
    | .ok none => .ok ("blocked",c)
    | .ok (some n) => .ok ("advanced",n)

end CatenaLean.Execution
