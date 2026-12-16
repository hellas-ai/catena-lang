import CatenaLean.Semantics.Execution.State
import CatenaLean.Stdlib.Validation
import Lean
namespace CatenaLean.Codegen
open Lean Stdlib.Validation Stdlib.Runtime

def nativeName : String → Except String String
  | "grid.make" => .ok "catena_make_grid"
  | "u8.to-u64" => .ok "uint64_t" | "u64.to-u8" => .ok "uint8_t"
  | "f32.to-bf16" => .ok "catena_to_bf16" | "bf16.to-f32" => .ok "catena_from_bf16"
  | "u64.to-f32" => .ok "float" | "u64.bits-to-f32" => .ok "catena_f32"
  | "f32.bits-to-u64" => .ok "catena_bits" | "f32.neg" => .ok "catena_neg"
  | "f32.sqrt" => .ok "sqrtf" | "f32.exp" => .ok "expf" | "f32.sin" => .ok "sinf"
  | "f32.cos" => .ok "cosf" | "f32.pow" => .ok "powf" | "f32.max" => .ok "catena_max"
  | n => .error s!"no native implementation for {n}"


abbrev E := Except String
structure Variable where
  name : String
  type : ValueType
  deriving BEq
instance : Inhabited Variable := ⟨⟨"", .u64⟩⟩
structure Expression where
  text : String
  type : ValueType
structure Lower where
  symbol : String
  device : Bool := false
  env : List (String × Variable) := []
  slots : List (String × Variable) := []
  inputs : List Variable := []
  memories : List (String × Variable) := []
  shared : List Variable := []
  locals : List Variable := []
  kernels : List String := []
  identities : List (String × Nat) := []
  next : Nat := 0
abbrev M := StateT Lower E

def cname : ValueType → String
  | .u8 => "uint8_t" | .u64 => "uint64_t" | .nat => "catena_nat"
  | .f32 => "float" | .bf16 => "uint16_t" | .grid => "catena_grid"
  | .mem | .shared | .buffer => "catena_memory"
def symbol (s : String) : String := "catena_fn_" ++ String.join (s.toUTF8.data.toList.map fun b =>
  if b.toNat ≥ 48 && b.toNat ≤ 57 || b.toNat ≥ 65 && b.toNat ≤ 90 || b.toNat ≥ 97 && b.toNat ≤ 122 then
    String.singleton (Char.ofNat b.toNat)
  else "_" ++ String.ofList ["0123456789abcdef".toList[b.toNat / 16]!, "0123456789abcdef".toList[b.toNat % 16]!])
def word (n : Nat) : E String := do
  unless n < 2^64 do throw "literal exceeds native descriptor width"
  return s!"UINT64_C({n})"
def require (e : Expression) (t : ValueType) : E Expression := do
  unless e.type == t do throw s!"expected {t}, got {e.type}"
  return e
def lookup (l : Lower) (n : String) : E Variable :=
  match l.env.find? (·.1 == n) with
  | some (_, v) => .ok v
  | none => .error s!"local {n} is not definitely initialized with one static type"
def memory (l : Lower) (n : MemRef) : E Variable :=
  match l.memories.find? (·.1 == n.name) with
  | some (_, v) => .ok v | none => .error s!"unbound memory {n}"
def setPair (xs : List (String × α)) (k : String) (v : α) := (k, v) :: xs.filter (·.1 != k)
def slot (name : String) (t : ValueType) : M Variable := do
  let l ← get
  let v := ((l.slots.find? (fun (n,v) => n == name && v.type == t)).map Prod.snd).getD ⟨s!"v{l.next}", t⟩
  let fresh := !(l.slots.any (fun (n,v) => n == name && v.type == t))
  set { l with
    env := setPair l.env name v
    slots := if fresh then (name,v)::l.slots else l.slots
    next := l.next + (if fresh then 1 else 0)
    locals := if l.inputs.contains v || l.locals.contains v then l.locals else l.locals ++ [v] }
  return v

partial def aexpr (l : Lower) : AExpr → E Expression
  | .lit v => do
    let text ← (show E String from do
      match v with
      | .u8 x => return s!"uint8_t({← word x.toNat})"
      | .u64 x => word x.toNat
      | .nat x => return s!"catena_nat::decimal(\"{x}\")"
      | .f32 x => return s!"catena_f32({← word x.bits.toNat})"
      | .bf16 x => return s!"uint16_t({← word x.bits.toNat})"
      | .grid g => return "catena_grid{" ++ (← word g.blockCount) ++ ", " ++ (← word g.threadsPerBlock) ++ "}"
      | .mem m | .shared m =>
        let id := ((l.identities.find? (·.1 == m.name)).map Prod.snd).getD 0
        return s!"catena_memory\{nullptr, 0, UINT64_C({id})}"
      | .buffer b =>
        let id := ((l.identities.find? (·.1 == b.memory.name)).map Prod.snd).getD 0
        return "catena_memory{nullptr, " ++ (← word b.byteLength) ++ s!", UINT64_C({id})" ++ "}")
    return ⟨text, v.type⟩
  | .var n => do
    let v ← lookup l n
    unless !v.type.isMemory do throw "memory handles are not readable local values"
    return ⟨v.name, v.type⟩
  | .thread t => do
    unless l.device do throw "thread fields require a kernel"
    return ⟨match t with
      | .threadId => "(uint64_t(blockIdx.x)*uint64_t(blockDim.x)+uint64_t(threadIdx.x))"
      | .blockId => "uint64_t(blockIdx.x)" | .inBlockThreadId => "uint64_t(threadIdx.x)"
      | .blockCount => "uint64_t(gridDim.x)" | .threadsPerBlock => "uint64_t(blockDim.x)", .u64⟩
  | .toNat a => do
    let a ← aexpr l a
    unless a.type == .u8 || a.type == .u64 do throw "toNat requires u8/u64"
    return ⟨"catena_nat{uint64_t(" ++ a.text ++ ")}", .nat⟩
  | .toU64 a => do
    let a ← require (← aexpr l a) .nat
    return ⟨s!"({a.text}).low64()", .u64⟩
  | .bufferSize a => do
    let a ← require (← aexpr l a) .buffer
    return ⟨"catena_nat{(" ++ a.text ++ ").bytes}", .nat⟩
  | .bufferRef a => do
    let a ← require (← aexpr l a) .buffer
    return ⟨a.text, .mem⟩
  | .add a b => binary a b "+" "add"
  | .sub a b => binary a b "-" "sub"
  | .mul a b => binary a b "*" "mul"
  | .div a b => binary a b "/" "div"
  | .mod a b => binary a b "%" "mod"
where
  binary (a b : AExpr) (op fn : String) : E Expression := do
    let a ← aexpr l a
    let b ← require (← aexpr l b) a.type
    let text ← (show E String from do
      match a.type with
      | .nat => return s!"(({a.text}) {op} ({b.text}))"
      | .u8 | .u64 =>
        if op == "/" || op == "%" then return s!"{cname a.type}(catena_{fn}(uint64_t({a.text}), uint64_t({b.text})))"
        else return s!"{cname a.type}((uint64_t({a.text})) {op} (uint64_t({b.text})))"
      | .f32 =>
        if op == "%" then throw "floating-point remainder is unsupported"
        return s!"catena_f{fn}({a.text}, {b.text})"
      | _ => throw "unsupported arithmetic type")
    return ⟨text, a.type⟩
partial def bexpr (l : Lower) : BExpr → E String
  | .lit b => return if b then "true" else "false"
  | .not b => return s!"!({← bexpr l b})"
  | .and a b => return s!"catena_and({← bexpr l a}, {← bexpr l b})"
  | .eq a b => compare a b true
  | .le a b => compare a b false
where
  compare (a b : AExpr) (eq : Bool) : E String := do
    let a ← aexpr l a
    let b ← require (← aexpr l b) a.type
    if !eq then
      unless [.u8,.u64,.nat].contains a.type do throw "ordering requires unsigned integers or naturals"
      return s!"(({a.text}) <= ({b.text}))"
    match a.type with
    | .u8 | .u64 | .nat | .bf16 => return s!"(({a.text}) == ({b.text}))"
    | .f32 => return s!"(catena_bits({a.text}) == catena_bits({b.text}))"
    | .mem => return s!"(({a.text}).identity == ({b.text}).identity)"
    | .grid => return s!"catena_grid_eq({a.text}, {b.text})"
    | _ => throw "unsupported equality type"

def pack (e : Expression) : String :=
  if [.mem,.shared,.buffer].contains e.type then
    s!"catena_pack_memory({if e.type == .mem then 6 else if e.type == .shared then 7 else 8}, {e.text})"
  else s!"catena_pack_{e.type}({e.text})"
def join := String.intercalate ", "

-- Indent structured fragments as they are nested, without parsing emitted C++.
def indent (source : String) : String :=
  String.intercalate "\n" ((source.splitOn "\n").map fun line =>
    if line.isEmpty then line else "    " ++ line)

def arguments (items : List String) : String :=
  if items.isEmpty then "()"
  else "(\n" ++ indent (String.intercalate ",\n" items) ++ "\n)"

def renderFunction (l : Lower) (body : String) : String := Id.run do
  let mut inputs := l.inputs.map fun v =>
    if v.type == .nat then s!"catena_nat_view {v.name}_view" else s!"{cname v.type} {v.name}"
  inputs := inputs ++ l.shared.flatMap (fun v => [s!"uint64_t {v.name}_offset", s!"uint64_t {v.name}_bytes"])
  unless l.device do inputs := inputs ++ ["catena_result* result"]
  let signature := (if l.device then "__global__" else "extern \"C\" __host__") ++
    s!" void {l.symbol}" ++ arguments inputs ++ " {\n"
  let mut out := ""
  if l.device && !l.shared.isEmpty then
    out := out ++ "extern __shared__ unsigned char catena_shared[];\n"
    for (v,i) in l.shared.zipIdx do
      out := out ++ s!"catena_memory {v.name}" ++ "{catena_shared+" ++ s!"{v.name}_offset, {v.name}_bytes, UINT64_C({i+1})" ++ "};\n"
  for v in l.inputs do
    if v.type == .nat then out := out ++ s!"catena_nat {v.name}({v.name}_view);\n"
  for v in l.locals do out := out ++ s!"{cname v.type} {v.name}" ++ "{};\n"
  unless l.device do
    out := out ++ "catena_assert(result != nullptr);\n*result = {false, 0, nullptr};\n"
    let buffers := l.inputs.filter (·.type == .buffer)
    for (v,i) in buffers.zipIdx do
      out := out ++ s!"catena_check_buffer({v.name});\n"
      for b in buffers.take i do out := out ++ s!"catena_check_disjoint({v.name}, {b.name});\n"
    for v in l.inputs do
      if v.type == .mem then
        let checks := buffers.map fun b => s!"({v.name}.identity=={b.name}.identity && {v.name}.data=={b.name}.data && {v.name}.bytes=={b.name}.bytes)"
        out := out ++ "catena_assert(" ++ (if checks.isEmpty then "false" else String.intercalate " || " checks) ++ ");\n"
    for (_,v) in l.memories do
      out := out ++ s!"const catena_memory {v.name} = arg{v.name.drop 6};\n"
  return signature ++ indent (out ++ body) ++ "}\n\n"

partial def statements (s : Stmt) : M (String × Bool) := do
  let l ← get
  let memPlace := if l.device then "device" else "host"
  match s with
  | .skip => return ("", true)
  | .seq a b =>
    let (a, live) ← statements a
    if !live then return (a, false)
    let (b, live) ← statements b
    return (a ++ b, live)
  | .assign n a =>
    let a ← aexpr l a
    let v ← slot n a.type
    return (s!"{v.name} = {a.text};\n", true)
  | .read n a =>
    let m ← memory l a.memory
    let i ← require (← aexpr l a.index) .u64
    let v ← slot n .u8
    return (s!"{v.name} = catena_{memPlace}_load({m.name}, {i.text});\n", true)
  | .write a x =>
    let m ← memory l a.memory
    let i ← require (← aexpr l a.index) .u64
    let x ← require (← aexpr l x) .u8
    return (s!"catena_{memPlace}_store({m.name}, {i.text}, {x.text});\n", true)
  | .ifThenElse c yes no =>
    let c ← bexpr l c
    let (yes, yl) ← statements yes
    let ye := (← get).env
    modify fun s => { s with env := l.env }
    let (no, nl) ← statements no
    let ne := (← get).env
    let env := if yl && !nl then ye else if !yl && nl then ne else if !yl then [] else
      ye.filter fun (n,v) => ne.any (fun (m,w) => n == m && v == w)
    modify fun s => { s with env }
    return ("if (" ++ c ++ ") {\n" ++ indent yes ++ "} else {\n" ++ indent no ++ "}\n", yl || nl)
  | .whileDo c body =>
    let c ← bexpr l c
    let (body, live) ← statements body
    if live then
      for (n,v) in l.env do
        unless (← get).env.any (fun (m,w) => n == m && v == w) do
          throw s!"loop changes live type of {n}"
    modify fun s => { s with env := l.env }
    return ("while (" ++ c ++ ") {\n" ++ indent body ++ "}\n", true)
  | .call dst name xs =>
    let f ← operation name
    unless dst.length == 1 && xs.length == f.signature.inputs.length do throw s!"wrong arity for {name}"
    let xs ← (xs.zip f.signature.inputs).mapM fun (a,p) => do require (← aexpr l a) p.type
    let target ← nativeName name
    let [output] := f.signature.outputs | throw "unsupported output arity"
    let v ← slot dst.head! output.type
    return (s!"{v.name} = {target}({join (xs.map (·.text))});\n", true)
  | .ret xs =>
    let xs ← xs.mapM (fun a => (aexpr l a : E Expression))
    let body := if l.device then String.join (xs.map fun e => s!"(void)({e.text});\n") else
      s!"catena_begin_result(result, true, {xs.length});\n" ++ String.join (xs.zipIdx.map fun (e,i) => s!"result->values[{i}] = {pack e};\n")
    return (body ++ "return;\n", false)
  | .barrier label =>
    unless l.device do throw "barrier requires device execution"
    return (s!"__syncthreads(); // barrier {label}\n", true)
  | .parallelFor g body shared =>
    unless !l.device do throw "nested device launches are not supported"
    let g ← lookup l g
    unless g.type == .grid do throw "parallelFor requires a grid"
    let kernel := s!"{l.symbol}_kernel{l.kernels.length}"
    let captures := ((l.env.map Prod.snd ++ l.memories.map Prod.snd).mergeSort (fun a b => a.name ≤ b.name)).eraseDups
    let mut child : Lower := { l with symbol := kernel, device := true, inputs := captures, locals := [], shared := [], kernels := [] }
    let mut allocations : List (Variable × Expression) := []
    unless (shared.map (·.name)).Nodup do throw "duplicate shared memory declaration"
    for (d,i) in shared.zipIdx do
      let sz ← require (← aexpr l d.size) .u64
      let v : Variable := ⟨s!"shared{i}", .shared⟩
      child := { child with memories := setPair child.memories d.name.name v, shared := child.shared ++ [v] }
      allocations := allocations ++ [(v,sz)]
    let ((body,_), finalChild) ← (statements body).run child
    child := finalChild
    modify fun s => { s with kernels := s.kernels ++ [renderFunction child body] }
    let mut out := "size_t shared_bytes = 0;\n"
    let mut args : List String := []
    for v in captures do
      if v.type == .nat then
        out := out ++ s!"catena_nat_upload {v.name}_upload({v.name});\n"
        args := args ++ [s!"{v.name}_upload.view()"]
      else args := args ++ [v.name]
    for (v, sz) in allocations do
      out := out ++ s!"uint64_t {v.name}_bytes = {sz.text};\nuint64_t {v.name}_offset = catena_shared_append(shared_bytes, {v.name}_bytes);\n"
      args := args ++ [s!"{v.name}_offset", s!"{v.name}_bytes"]
    out := out ++ s!"catena_check_launch({g.name}, shared_bytes);\n{kernel}<<<dim3(uint32_t({g.name}.blocks)), dim3(uint32_t({g.name}.threads)), shared_bytes>>>" ++ arguments args ++ ";\n"
    return ("{\n" ++ indent (out ++ "catena_gpu_check(@GPU@GetLastError());\ncatena_gpu_check(@GPU@DeviceSynchronize());\n") ++ "}\n", true)

-- Literal identities are collected from serialized AST data, not a second syntax tree.
private def valueIdentities : Value → List String
  | .mem m | .shared m => [m.name]
  | .buffer b => [b.memory.name]
  | _ => []
private def expressionIdentities : AExpr → List String
  | .lit v => valueIdentities v
  | .add a b | .sub a b | .mul a b | .div a b | .mod a b => expressionIdentities a ++ expressionIdentities b
  | .toNat a | .toU64 a | .bufferSize a | .bufferRef a => expressionIdentities a
  | _ => []
private def conditionIdentities : BExpr → List String
  | .eq a b | .le a b => expressionIdentities a ++ expressionIdentities b
  | .and a b => conditionIdentities a ++ conditionIdentities b
  | .not a => conditionIdentities a
  | .lit _ => []
private def identities : Stmt → List String
  | .assign _ a => expressionIdentities a
  | .read _ l => expressionIdentities l.index
  | .write l a => expressionIdentities l.index ++ expressionIdentities a
  | .seq a b => identities a ++ identities b
  | .ifThenElse c a b => conditionIdentities c ++ identities a ++ identities b
  | .whileDo c body => conditionIdentities c ++ identities body
  | .call _ _ args | .ret args => args.flatMap expressionIdentities
  | .parallelFor _ body shared => identities body ++ shared.flatMap (fun d => expressionIdentities d.size)
  | _ => []

structure Generated where
  target : String
  source : String
  flags : List String
  identities : List (String × Nat)
  name : String
  symbol : String
  parameters : List Parameter

def generate (program : Execution.Program) (name target : String) : E Generated := do
  unless target == "cuda" || target == "hip" do throw "unsupported GPU target"
  validateCalls program.body
  let ids := ((identities program.body).mergeSort (· ≤ ·)).eraseDups.zipIdx.map fun (s,i) => (s,i+1)
  let mut l : Lower := { symbol := symbol name, identities := ids }
  unless (program.parameters.map (·.name)).Nodup do throw "duplicate parameter"
  for (p,i) in program.parameters.zipIdx do
    unless p.type != .shared do throw "shared references cannot enter through the host ABI"
    let v : Variable := ⟨s!"arg{i}", p.type⟩
    l := { l with inputs := l.inputs ++ [v] }
    if p.type == .buffer || p.type == .mem then
      l := { l with memories := l.memories ++ [(p.name, ⟨s!"memory{i}", p.type⟩)] }
    if p.type != .mem then
      l := { l with env := l.env ++ [(p.name,v)], slots := l.slots ++ [(p.name,v)] }
  let ((body,_),finalLower) ← (statements program.body).run l
  l := finalLower
  let header := if target == "cuda" then "cuda_runtime.h" else "hip/hip_runtime.h"
  let guard := if target == "cuda" then "__CUDA_ARCH__" else "__HIP_DEVICE_COMPILE__"
  let prelude := s!"#include <{header}>\n#include <stdint.h>\n#include <stddef.h>\n#include <stdlib.h>\n#include <string.h>\n#include <stdio.h>\n#include <math.h>\n#if defined({guard})\n#define CATENA_DEVICE\n#endif\n" ++
    (include_str "Codegen/support.hpp") ++ "\n" ++ (include_str "Codegen/runtime.hpp") ++ "\n"
  let source := (prelude ++ String.join l.kernels ++ renderFunction l body).replace "@GPU@" target |>.replace "@PROPERTIES@" (if target == "cuda" then "cudaDeviceProp" else "hipDeviceProp_t")
  let flags := if target == "cuda" then ["--std=c++17", "--fmad=false", "--ftz=false", "--prec-div=true", "--prec-sqrt=true"] else
    ["--std=c++17", "-ffp-contract=off", "-fno-fast-math", "-fdenormal-fp-math=ieee"]
  return ⟨target, source, flags, ids, name, l.symbol, program.parameters⟩
end CatenaLean.Codegen
