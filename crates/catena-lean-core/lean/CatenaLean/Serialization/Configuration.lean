import CatenaLean.Serialization.Program
import CatenaLean.Machine

namespace CatenaLean.Serialization.Configuration
open Lean Serialization.Program Machine

-- Snapshots contain data only, including control and every scheduling-relevant field.
def addressJson (a : Address) := obj [("space", toJson (if a.space == .global then "global" else "shared")),
  ("memory", toJson a.memory.name), ("index", toJson (toString a.index.toNat)), ("block", toJson (toString a.blockId))]
def readAddress (j : Json) : Decode Address := do
  fields j ["space", "memory", "index", "block"]
  let space ← str (← field j "space")
  unless space == "global" || space == "shared" do throw "invalid memory space"
  return ⟨if space == "global" then .global else .shared, ⟨← str (← field j "memory")⟩,
    ← bits 64 (← field j "index"), ← natural (← field j "block")⟩
def cellsJson (h : Cells) := toJson ((h.mergeSort (fun a b => (addressJson a.1).compress ≤ (addressJson b.1).compress)).map fun (a, v) => toJson [addressJson a, toJson (toString v.toNat)])
def readCells (j : Json) : Decode Cells := do
  let cells ← (← j.getArr?).toList.mapM fun pair => do
    let a ← args pair 2
    return (← readAddress a[0]!, ← bits 8 a[1]!)
  unless (cells.map Prod.fst).Nodup do throw "duplicate heap cell"
  return cells

def effectiveMemories (xs : Memories) : Memories :=
  match xs with
  | [] => []
  | x :: rest => x :: (effectiveMemories rest).filter (·.1 != x.1)
-- Execution reads the first binding; Json.mkObj keeps the last insertion.
-- Reverse before constructing the object so shadowed entries cannot override it.
def storeJson (s : Store) : Json := obj (s.reverse.map fun (k,v) => (k,valueJson v))
def readStore (j : Json) : Decode Store := do
  (← j.getObj?).toList.mapM fun (k,v) => do return (k, ← readValue v)
def localJson (l : Local) := obj [
  ("store", storeJson l.store),
  ("memories", toJson (((effectiveMemories l.memories).mergeSort (fun a b => a.1.name ≤ b.1.name)).map fun (k, s, m) => toJson [toJson k.name, toJson (s == MemorySpace.shared), toJson m.name])),
  ("context", match l.context with
    | none => Json.null
    | some ⟨g, t⟩ => toJson [gridJson g, toJson (toString t.blockId.val), toJson (toString t.inBlockThreadId.val)])]
def readLocal (j : Json) : Decode Local := do
  fields j ["store", "memories", "context"]
  let store ← readStore (← field j "store")
  let memories ← (← (← field j "memories").getArr?).toList.mapM fun p => do
    let a ← args p 3
    return (⟨← str a[0]!⟩, if ← a[1]!.getBool? then MemorySpace.shared else .global, ⟨← str a[2]!⟩)
  let c ← field j "context"
  let context ← if c == Json.null then Pure.pure none else do
    let a ← args c 3
    let g ← readGrid a[0]!
    let b ← natural a[1]!
    let t ← natural a[2]!
    if hb : b < g.blockCount then
      if ht : t < g.threadsPerBlock then Pure.pure (some ⟨g, ⟨⟨b,hb⟩,⟨t,ht⟩⟩⟩)
      else throw "invalid thread index"
    else throw "invalid block index"
  return ⟨store, memories, context⟩
partial def controlJson : Control → Json
  | .run s l => tag "run" (toJson [sJson s, localJson l])
  | .sequence a b l => tag "sequence" (toJson [controlJson a, sJson b, localJson l])
  | .invoke dst name vs l => tag "invoke" (toJson [toJson dst, toJson name, toJson (vs.map valueJson), localJson l])
  | .callFault dst name l => tag "callFault" (toJson [toJson dst, toJson name, localJson l])
  | .callReturn dst name vs l => tag "callReturn" (toJson [toJson dst, toJson name, toJson (vs.map valueJson), localJson l])
  | .parallel bs l => tag "parallel" (toJson [toJson (bs.map (fun ts => toJson (ts.map (controlJson)))), localJson l])
  | .finished bs l => tag "finished" (toJson [toJson (bs.map (fun ts => toJson (ts.map (controlJson)))), localJson l])
  | .sharedScope cells a => tag "sharedScope" (toJson [toJson ((cells.mergeSort (fun a b => (addressJson a).compress ≤ (addressJson b).compress)).map addressJson), controlJson a])
  | .done l => tag "done" (localJson l)
  | .returned vs => tag "returned" (toJson (vs.map valueJson))
  | .abort => tag "abort"
def readValues (j : Json) := j.getArr? >>= fun a => a.toList.mapM readValue
partial def readControl (n : Nat) (j : Json) : Decode Control := do
  if n == 0 then throw "configuration nesting limit exceeded"
  let (k, a) ← unpack j
  match k with
  | "run" => let a ← args a 2; return .run (← readS 256 a[0]!) (← readLocal a[1]!)
  | "sequence" => let a ← args a 3; return .sequence (← readControl (n-1) a[0]!) (← readS 256 a[1]!) (← readLocal a[2]!)
  | "invoke" => let a ← args a 4; return .invoke (← fromJson? a[0]!) (← str a[1]!) (← readValues a[2]!) (← readLocal a[3]!)
  | "callFault" => let a ← args a 3; return .callFault (← fromJson? a[0]!) (← str a[1]!) (← readLocal a[2]!)
  | "callReturn" => let a ← args a 4; return .callReturn (← fromJson? a[0]!) (← str a[1]!) (← readValues a[2]!) (← readLocal a[3]!)
  | "parallel" =>
    let a ← args a 2
    let bs ← (← a[0]!.getArr?).toList.mapM fun ts => do (← ts.getArr?).toList.mapM (readControl (n-1))
    return .parallel bs (← readLocal a[1]!)
  | "finished" =>
    let a ← args a 2
    let bs ← (← a[0]!.getArr?).toList.mapM fun ts => do
      (← ts.getArr?).toList.mapM (readControl (n-1))
    unless bs.all (fun ts => ts.all Execution.Control.completed) do
      throw "unfinished thread in completed grid"
    return .finished bs (← readLocal a[1]!)
  | "sharedScope" => let a ← args a 2; return .sharedScope (← (← a[0]!.getArr?).toList.mapM readAddress) (← readControl (n-1) a[1]!)
  | "done" => return .done (← readLocal a)
  | "returned" => return .returned (← readValues a)
  | "abort" => return .abort
  | _ => throw "unknown control state"
def snapshot (c : Configuration) := obj [("control", controlJson c.control), ("heap", obj (c.heap.reverse.map fun (a,v) => ((addressJson a).compress,toJson (toString v.toNat))))]
def restore (j : Json) : Decode Configuration := do
  fields j ["control", "heap"]
  let heap ← (← (← field j "heap").getObj?).toList.mapM fun (k,v) => do
    return (← readAddress (← Json.parse k), ← bits 8 v)
  unless (heap.map Prod.fst).Nodup do throw "duplicate heap address"
  return ⟨← readControl 256 (← field j "control"), heap⟩
end CatenaLean.Serialization.Configuration
