import CatenaLean.Semantics.Execution.State
import Lean.Data.Json

namespace CatenaLean.Serialization.Program
open Lean

abbrev Decode := Except String

def obj := Json.mkObj
def field (j : Json) (key : String) : Decode Json := j.getObjVal? key
def str (j : Json) : Decode String := j.getStr?
def fields (j : Json) (allowed : List String) : Decode Unit := do
  let o ← j.getObj?
  for (k, _) in o.toList do
    unless k ∈ allowed do throw s!"unknown field {k}"
  for k in allowed do discard <| field j k

def natural (j : Json) : Decode Nat := do
  let s ← str j
  unless !s.isEmpty && s.toList.all Char.isDigit do throw "expected unsigned decimal string"
  match s.toNat? with | some n => Pure.pure n | none => throw "invalid natural"

def bits (w : Nat) (j : Json) : Decode (BitVec w) := do
  let n ← natural j
  unless n < 2^w do throw "literal exceeds its declared bit width"
  Pure.pure (BitVec.ofNat w n)

def tag (kind : String) (args : Option Json := none) : Json :=
  obj <| [("kind", toJson kind)] ++ (args.toList.map ("args", ·))
def unpack (j : Json) : Decode (String × Json) := do
  let k ← str (← field j "kind")
  let args := (j.getObjVal? "args").toOption
  fields j (if args.isSome then ["kind", "args"] else ["kind"])
  Pure.pure (k, args.getD Json.null)
def args (j : Json) (count : Nat) : Decode (Array Json) := do
  let a ← j.getArr?
  unless a.size == count do throw s!"expected {count} arguments"
  Pure.pure a

def typeJson (t : ValueType) := tag (toString t)
def readType (j : Json) : Decode ValueType := do
  let (k, a) ← unpack j
  unless a == Json.null do throw "unexpected type arguments"
  match k with
  | "bool" => Pure.pure .bool | "u16" => Pure.pure .u16 | "u32" => Pure.pure .u32
  | "u8" => Pure.pure .u8 | "u64" => Pure.pure .u64
  | "f32" => Pure.pure .f32 | "bf16" => Pure.pure .bf16 | "grid" => Pure.pure .grid
  | "shared" => Pure.pure .shared | "mem" => Pure.pure .mem
  | _ => throw s!"unknown value type {k}"
def gridJson (g : Grid) := obj [("block_count", toJson (toString g.blockCount)), ("threads_per_block", toJson (toString g.threadsPerBlock))]
def readGrid (j : Json) : Decode Grid := do
  fields j ["block_count", "threads_per_block"]
  return ⟨← natural (← field j "block_count"), ← natural (← field j "threads_per_block")⟩
def valueJson : Value → Json
  | .bool x => tag "bool" (toJson x)
  | .u16 x => tag "u16" (toJson (toString x.toNat))
  | .u32 x => tag "u32" (toJson (toString x.toNat))
  | .u8 x => tag "u8" (toJson (toString x.toNat))
  | .u64 x => tag "u64" (toJson (toString x.toNat))
  | .f32 x => tag "f32" (toJson (toString x.bits.toNat))
  | .bf16 x => tag "bf16" (toJson (toString x.bits.toNat))
  | .shared x => tag "shared" (toJson x.name)
  | .grid x => tag "grid" (gridJson x)
  | .mem x => tag "mem" (obj [("memory", toJson x.memory.name), ("byte_length", toJson (toString x.byteLength))])
def readValue (j : Json) : Decode Value := do
  let (k, a) ← unpack j
  match k with
  | "bool" => return .bool (← a.getBool?)
  | "u16" => return .u16 (← bits 16 a)
  | "u32" => return .u32 (← bits 32 a)
  | "u8" => return .u8 (← bits 8 a)
  | "u64" => return .u64 (← bits 64 a)
  | "f32" => return .f32 ⟨← bits 32 a⟩
  | "bf16" => return .bf16 ⟨← bits 16 a⟩
  | "shared" => return .shared ⟨← str a⟩
  | "grid" => return .grid (← readGrid a)
  | "mem" =>
    fields a ["memory", "byte_length"]
    return .mem ⟨⟨← str (← field a "memory")⟩, ← natural (← field a "byte_length")⟩
  | _ => throw s!"unknown value {k}"
def threadJson (t : ThreadField) := tag (match t with
  | .threadId => "threadId" | .blockId => "blockId" | .inBlockThreadId => "inBlockThreadId"
  | .blockCount => "blockCount" | .threadsPerBlock => "threadsPerBlock")
def readThread (j : Json) : Decode ThreadField := do
  let (k, a) ← unpack j
  unless a == Json.null do throw "unexpected thread-field arguments"
  match k with
  | "threadId" => Pure.pure .threadId | "blockId" => Pure.pure .blockId
  | "inBlockThreadId" => Pure.pure .inBlockThreadId | "blockCount" => Pure.pure .blockCount
  | "threadsPerBlock" => Pure.pure .threadsPerBlock | _ => throw "unknown thread field"
def aJson : AExpr → Json
  | .lit v => tag "lit" (valueJson v)
  | .var n => tag "var" (toJson n)
  | .thread t => tag "thread" (threadJson t)
  | .toU64 a => tag "toU64" (aJson a)
  | .memSize a => tag "memSize" (aJson a)
  | .add a b => tag "add" (toJson [aJson a, aJson b])
  | .sub a b => tag "sub" (toJson [aJson a, aJson b])
  | .mul a b => tag "mul" (toJson [aJson a, aJson b])
  | .div a b => tag "div" (toJson [aJson a, aJson b])
  | .mod a b => tag "mod" (toJson [aJson a, aJson b])
def readA : Nat → Json → Decode AExpr
  | 0, _ => throw "DSL nesting limit (256) exceeded"
  | n+1, j => do
    let (k, a) ← unpack j
    match k with
    | "lit" => return .lit (← readValue a)
    | "var" => return .var (← str a)
    | "thread" => return .thread (← readThread a)
    | "toU64" => return .toU64 (← readA n a)
    | "memSize" => return .memSize (← readA n a)
    | _ =>
      let xs ← args a 2
      let x ← readA n xs[0]!
      let y ← readA n xs[1]!
      match k with
      | "add" => Pure.pure (.add x y) | "sub" => Pure.pure (.sub x y) | "mul" => Pure.pure (.mul x y)
      | "div" => Pure.pure (.div x y) | "mod" => Pure.pure (.mod x y) | _ => throw s!"unknown expression {k}"
def bJson : BExpr → Json
  | .lit b => tag "lit" (toJson b)
  | .not b => tag "not" (bJson b)
  | .and a b => tag "and" (toJson [bJson a, bJson b])
  | .sameMemory a b => tag "sameMemory" (toJson [aJson a, aJson b])
  | .eq a b => tag "eq" (toJson [aJson a, aJson b])
  | .le a b => tag "le" (toJson [aJson a, aJson b])
def readB : Nat → Json → Decode BExpr
  | 0, _ => throw "DSL nesting limit (256) exceeded"
  | n+1, j => do
    let (k, a) ← unpack j
    match k with
    | "lit" => return .lit (← a.getBool?)
    | "not" => return .not (← readB n a)
    | "and" => let xs ← args a 2; return .and (← readB n xs[0]!) (← readB n xs[1]!)
    | "sameMemory" => let xs ← args a 2; return .sameMemory (← readA n xs[0]!) (← readA n xs[1]!)
    | "eq" => let xs ← args a 2; return .eq (← readA n xs[0]!) (← readA n xs[1]!)
    | "le" => let xs ← args a 2; return .le (← readA n xs[0]!) (← readA n xs[1]!)
    | _ => throw s!"unknown boolean expression {k}"
def locationJson (l : Location) := obj [("memory", toJson l.memory.name), ("index", aJson l.index)]
def readLocation (n : Nat) (j : Json) : Decode Location := do
  fields j ["memory", "index"]
  return ⟨⟨← str (← field j "memory")⟩, ← readA n (← field j "index")⟩
def sharedJson (s : SharedDecl) := obj [("name", toJson s.name.name), ("size", aJson s.size)]
def readShared (n : Nat) (j : Json) : Decode SharedDecl := do
  fields j ["name", "size"]
  return ⟨⟨← str (← field j "name")⟩, ← readA n (← field j "size")⟩
def sJson : Stmt → Json
  | .memAlloc name bytes next => tag "memAlloc" (toJson [toJson name, aJson bytes, sJson next])
  | .memFree name next => tag "memFree" (toJson [toJson name, sJson next])
  | .skip => tag "skip"
  | .assign x a => tag "assign" (toJson [toJson x, aJson a])
  | .read x l => tag "read" (toJson [toJson x, locationJson l])
  | .write l a => tag "write" (toJson [locationJson l, aJson a])
  | .seq a b => tag "seq" (toJson [sJson a, sJson b])
  | .ifThenElse c a b => tag "ifThenElse" (toJson [bJson c, sJson a, sJson b])
  | .whileDo c a => tag "whileDo" (toJson [bJson c, sJson a])
  | .call dst f xs => tag "call" (toJson [toJson dst, toJson f, toJson (xs.map aJson)])
  | .ret xs => tag "ret" (toJson (xs.map aJson))
  | .barrier n => tag "barrier" (toJson (toString n))
  | .parallelFor g b ss => tag "parallelFor" (toJson [toJson g, sJson b, toJson (ss.map sharedJson)])
def readS : Nat → Json → Decode Stmt
  | 0, _ => throw "DSL nesting limit (256) exceeded"
  | n+1, j => do
    let (k, a) ← unpack j
    match k with
    | "memAlloc" => let xs ← args a 3; return .memAlloc (← str xs[0]!) (← readA n xs[1]!) (← readS n xs[2]!)
    | "memFree" => let xs ← args a 2; return .memFree (← str xs[0]!) (← readS n xs[1]!)
    | "skip" =>
      unless a == Json.null do throw "unexpected skip arguments"
      return .skip
    | "barrier" => return .barrier (← natural a)
    | "ret" => return .ret (← (← a.getArr?).toList.mapM (readA n))
    | "assign" => let xs ← args a 2; return .assign (← str xs[0]!) (← readA n xs[1]!)
    | "read" => let xs ← args a 2; return .read (← str xs[0]!) (← readLocation n xs[1]!)
    | "write" => let xs ← args a 2; return .write (← readLocation n xs[0]!) (← readA n xs[1]!)
    | "seq" => let xs ← args a 2; return .seq (← readS n xs[0]!) (← readS n xs[1]!)
    | "ifThenElse" => let xs ← args a 3; return .ifThenElse (← readB n xs[0]!) (← readS n xs[1]!) (← readS n xs[2]!)
    | "whileDo" => let xs ← args a 2; return .whileDo (← readB n xs[0]!) (← readS n xs[1]!)
    | "call" => let xs ← args a 3; return .call (← fromJson? xs[0]!) (← str xs[1]!) (← (← xs[2]!.getArr?).toList.mapM (readA n))
    | "parallelFor" => let xs ← args a 3; return .parallelFor (← str xs[0]!) (← readS n xs[1]!) (← (← xs[2]!.getArr?).toList.mapM (readShared n))
    | _ => throw s!"unknown statement {k}"
def parameterJson (p : Parameter) := obj [("name", toJson p.name), ("value_type", typeJson p.type)]
def programJson (p : Execution.Program) := obj <| [("parameters", toJson (p.parameters.map parameterJson)), ("body", sJson p.body)] ++ p.outputs.toList.map (fun ts => ("outputs", toJson (ts.map typeJson)))
def readProgram (j : Json) : Decode Execution.Program := do
  fields j (["parameters", "body"] ++ (if (j.getObjVal? "outputs").isOk then ["outputs"] else []))
  let parameters ← (← (← field j "parameters").getArr?).toList.mapM fun p => do
    fields p ["name", "value_type"]
    return (⟨← str (← field p "name"), ← readType (← field p "value_type")⟩ : Parameter)
  let outputs ← match j.getObjVal? "outputs" with
    | .error _ => Pure.pure none
    | .ok xs => some <$> ((← xs.getArr?).toList.mapM readType)
  return { parameters, body := ← readS 256 (← field j "body"), outputs }
end CatenaLean.Serialization.Program
