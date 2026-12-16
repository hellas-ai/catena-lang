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
  owner : Option String := none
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
  outputs : Option (List ValueType) := none
  -- Stable snapshots of live allocations; aliases refer to these names.
  owners : List String := []
  provenance : List (String × String) := []
  allocationSlots : List String := []
abbrev M := StateT Lower E

def cname : ValueType → String
  | .bool => "uint8_t" | .u16 => "uint16_t" | .u32 => "uint32_t"
  | .u8 => "uint8_t" | .u64 => "uint64_t"
  | .f32 => "float" | .bf16 => "uint16_t" | .grid => "catena_grid"
  | .shared | .mem => "catena_memory"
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
      | .bool x => return if x then "uint8_t(1)" else "uint8_t(0)"
      | .u16 x => return s!"uint16_t({← word x.toNat})"
      | .u32 x => return s!"uint32_t({← word x.toNat})"
      | .u8 x => return s!"uint8_t({← word x.toNat})"
      | .u64 x => word x.toNat
      | .f32 x => return s!"catena_f32({← word x.bits.toNat})"
      | .bf16 x => return s!"uint16_t({← word x.bits.toNat})"
      | .grid g => return "catena_grid{" ++ (← word g.blockCount) ++ ", " ++ (← word g.threadsPerBlock) ++ "}"
      | .shared m =>
        let id := ((l.identities.find? (·.1 == m.name)).map Prod.snd).getD 0
        return s!"catena_memory\{nullptr, 0, UINT64_C({id})}"
      | .mem b =>
        let id := ((l.identities.find? (·.1 == b.memory.name)).map Prod.snd).getD 0
        return "catena_memory{nullptr, " ++ (← word b.byteLength) ++ s!", UINT64_C({id})" ++ "}")
    return ⟨text, v.type, none⟩
  | .var n => do
    let v ← lookup l n
    unless !v.type.isHandle do throw "memory handles are not readable local values"
    return ⟨v.name, v.type, (l.provenance.find? (·.1 == v.name)).map Prod.snd⟩
  | .thread t => do
    unless l.device do throw "thread fields require a kernel"
    return ⟨match t with
      | .threadId => "(uint64_t(blockIdx.x)*uint64_t(blockDim.x)+uint64_t(threadIdx.x))"
      | .blockId => "uint64_t(blockIdx.x)" | .inBlockThreadId => "uint64_t(threadIdx.x)"
      | .blockCount => "uint64_t(gridDim.x)" | .threadsPerBlock => "uint64_t(blockDim.x)", .u64, none⟩
  | .toU64 a => do
    let a ← aexpr l a
    unless [.u8,.u16,.u32,.u64].contains a.type do throw "toU64 requires an unsigned integer"
    return ⟨s!"uint64_t({a.text})", .u64, none⟩
  | .memSize a => do
    let a ← require (← aexpr l a) .mem
    return ⟨s!"({a.text}).bytes", .u64, none⟩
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
      | .u8 | .u16 | .u32 | .u64 =>
        if op == "/" || op == "%" then return s!"{cname a.type}(catena_{fn}(uint64_t({a.text}), uint64_t({b.text})))"
        else return s!"{cname a.type}((uint64_t({a.text})) {op} (uint64_t({b.text})))"
      | .f32 =>
        if op == "%" then throw "floating-point remainder is unsupported"
        return s!"catena_f{fn}({a.text}, {b.text})"
      | _ => throw "unsupported arithmetic type")
    return ⟨text, a.type, none⟩
partial def bexpr (l : Lower) : BExpr → E String
  | .lit b => return if b then "true" else "false"
  | .not b => return s!"!({← bexpr l b})"
  | .and a b => return s!"catena_and({← bexpr l a}, {← bexpr l b})"
  | .sameMemory a b => do
    let a ← require (← aexpr l a) .mem
    let b ← require (← aexpr l b) .mem
    return s!"(({a.text}).identity == ({b.text}).identity)"
  | .eq a b => compare a b true
  | .le a b => compare a b false
where
  compare (a b : AExpr) (eq : Bool) : E String := do
    let a ← aexpr l a
    let b ← require (← aexpr l b) a.type
    if !eq then
      unless [.u8,.u16,.u32,.u64].contains a.type do throw "ordering requires unsigned integers"
      return s!"(({a.text}) <= ({b.text}))"
    match a.type with
    | .bool | .u8 | .u16 | .u32 | .u64 | .bf16 => return s!"(({a.text}) == ({b.text}))"
    | .f32 => return s!"(catena_bits({a.text}) == catena_bits({b.text}))"
    | .grid => return s!"catena_grid_eq({a.text}, {b.text})"
    | _ => throw "unsupported equality type"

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
    s!"{cname v.type} {v.name}"
  inputs := inputs ++ l.shared.flatMap (fun v => [s!"uint64_t {v.name}_offset", s!"uint64_t {v.name}_bytes"])
  unless l.device do inputs := inputs ++ ((l.outputs.getD []).zipIdx.map fun (t,i) => s!"{cname t}* out{i}")
  let signature := (if l.device then "__global__" else "extern \"C\" __host__") ++
    s!" void {l.symbol}" ++ arguments inputs ++ (if l.device then " {\n" else " noexcept {\n")
  let mut out := ""
  if l.device && !l.shared.isEmpty then
    out := out ++ "extern __shared__ unsigned char catena_shared[];\n"
    for (v,i) in l.shared.zipIdx do
      out := out ++ s!"catena_memory {v.name}" ++ "{catena_shared+" ++ s!"{v.name}_offset, {v.name}_bytes, UINT64_C({i+1})" ++ "};\n"
  for v in l.locals do out := out ++ s!"{cname v.type} {v.name}" ++ "{};\n"
  unless l.device do
    for (_,i) in (l.outputs.getD []).zipIdx do
      out := out ++ s!"catena_assert(out{i} != nullptr);\n"
    for v in l.inputs do
      if v.type == .bool then out := out ++ s!"catena_assert({v.name} <= 1);\n"
    let buffers := l.inputs.filter (·.type == .mem)
    for (v,i) in buffers.zipIdx do
      out := out ++ s!"catena_check_buffer({v.name});\n"
      for b in buffers.take i do out := out ++ s!"catena_check_disjoint({v.name}, {b.name});\n"
    for (v,i) in l.inputs.zipIdx do
      if v.type == .mem then
        out := out ++ s!"const catena_memory memory{i} = arg{i};\n"
  unless l.device do
    for name in l.allocationSlots do out := out ++ s!"catena_memory {name}" ++ "{};\n"
    for (v,i) in l.inputs.zipIdx do
      if v.type == .mem then out := out ++ s!"bool memory{i}_live = true;\n"
    for name in l.allocationSlots do out := out ++ s!"bool {name}_live = false;\n"
  return signature ++ indent (out ++ body) ++ "}\n\n"

-- Stable allocation snapshots survive local reassignment. Liveness flags track
-- branches; unknown returned aliases additionally need identity comparisons.
def cleanup (l : Lower) (outputs : List Expression) : String := Id.run do
  let mut code := if l.owners.isEmpty then "" else "catena_gpu_check(@GPU@DeviceSynchronize());\n"
  let returned := outputs.filterMap (·.owner)
  let unknown := outputs.zipIdx.filterMap fun (e,i) =>
    if e.type == .mem && e.owner.isNone then some s!"result{i}" else none
  for owner in l.owners do
    unless returned.contains owner do
      let tests := [s!"{owner}_live"] ++
        unknown.map (fun result => s!"{owner}.identity != {result}.identity")
      code := code ++ ("if (" ++ String.intercalate " && " tests ++ ") ") ++
        s!"catena_mem_free({owner});\n"
  return code

partial def statements (s : Stmt) : M (String × Bool) := do
  let l ← get
  let memPlace := if l.device then "device" else "host"
  match s with
  | .memAlloc name bytes next => do
      if l.device then throw "memAlloc requires host execution"
      let bytes ← require (← aexpr (← get) bytes) .u64
      let v ← slot name .mem
      let owner := s!"allocation{(← get).allocationSlots.length}"
      modify fun l => { l with
        allocationSlots := l.allocationSlots ++ [owner], owners := l.owners ++ [owner]
        provenance := setPair l.provenance v.name owner
        memories := setPair l.memories name ⟨owner, .mem⟩ }
      let (next, live) ← statements next
      modify fun s => { s with memories := l.memories }
      return (s!"{owner} = catena_mem_alloc({bytes.text});\n{owner}_live = true;\n{v.name} = {owner};\n" ++ next, live)
  | .memFree name next => do
      if l.device then throw "memFree requires host execution"
      let l ← get
      let v ← lookup l name
      unless v.type == .mem do throw "memFree expects a memory descriptor"
      let mut code := "catena_gpu_check(@GPU@DeviceSynchronize());\n"
      if let some (_, owner) := l.provenance.find? (·.1 == v.name) then
        unless l.owners.contains owner do throw "double free"
        code := code ++ s!"catena_mem_free({owner});\n{owner}_live = false;\n"
        modify fun s => { s with owners := s.owners.filter (· != owner) }
      else
        code := code ++ s!"catena_mem_free({v.name});\n"
        for owner in l.owners do
          code := code ++ s!"if ({owner}.identity == {v.name}.identity) {owner}_live = false;\n"
      let (next, live) ← statements next
      return (code ++ next, live)
  | .skip => return ("", true)
  | .seq a b =>
    let (a, live) ← statements a
    if !live then return (a, false)
    let (b, live) ← statements b
    return (a ++ b, live)
  | .assign n a =>
    let a ← aexpr l a
    let v ← slot n a.type
    modify fun s => { s with provenance := match a.owner with
      | some owner => setPair s.provenance v.name owner
      | none => s.provenance.filter (·.1 != v.name) }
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
    let yp := (← get).provenance
    let yo := (← get).owners
    modify fun s => { s with env := l.env, memories := l.memories, owners := l.owners, provenance := l.provenance }
    let (no, nl) ← statements no
    let ne := (← get).env
    let np := (← get).provenance
    let noOwners := (← get).owners
    let owners := if yl && !nl then yo else if !yl && nl then noOwners else (yo ++ noOwners).eraseDups
    let provenance := if yl && !nl then yp else if !yl && nl then np else
      yp.filter fun pair => np.contains pair
    let env := if yl && !nl then ye else if !yl && nl then ne else if !yl then [] else
      ye.filter fun (n,v) => ne.any (fun (m,w) => n == m && v == w)
    modify fun s => { s with env, provenance, owners, memories := l.memories }
    return ("if (" ++ c ++ ") {\n" ++ indent yes ++ "} else {\n" ++ indent no ++ "}\n", yl || nl)
  | .whileDo c body =>
    if body.hasLifetimes then throw "allocation/free inside loops is not supported by GPU codegen"
    -- Assignments in earlier iterations can change which allocation a local names.
    modify fun s => { s with provenance := [] }
    let c ← bexpr l c
    let (body, live) ← statements body
    if live then
      for (n,v) in l.env do
        unless (← get).env.any (fun (m,w) => n == m && v == w) do
          throw s!"loop changes live type of {n}"
    modify fun s => { s with env := l.env, provenance := [] }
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
    unless l.device do
      for x in xs do
        unless x.type.isABI do throw s!"{x.type} cannot be returned through the host ABI"
      let owners := xs.filterMap (·.owner)
      unless owners.eraseDups.length == owners.length do throw "duplicated memory output"
      for owner in owners do
        unless l.owners.contains owner do throw "return of freed memory"
      let types := xs.map (·.type)
      if let some expected := l.outputs then
        unless types == expected do throw "host return does not match output signature"
      else modify fun s => { s with outputs := some types }
    let body := if l.device then String.join (xs.map fun e => s!"(void)({e.text});\n") else
      -- Evaluate every expression before committing ownership or writing outputs.
      "{\n" ++ String.join (xs.zipIdx.map fun (e,i) => s!"{cname e.type} result{i} = {e.text};\n") ++
      cleanup l xs ++
      String.join (xs.zipIdx.map fun (_,i) => s!"*out{i} = result{i};\n") ++ "}\n"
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
    args := captures.map (·.name)
    for (v, sz) in allocations do
      out := out ++ s!"uint64_t {v.name}_bytes = {sz.text};\nuint64_t {v.name}_offset = catena_shared_append(shared_bytes, {v.name}_bytes);\n"
      args := args ++ [s!"{v.name}_offset", s!"{v.name}_bytes"]
    out := out ++ s!"catena_check_launch({g.name}, shared_bytes);\n{kernel}<<<dim3(uint32_t({g.name}.blocks)), dim3(uint32_t({g.name}.threads)), shared_bytes>>>" ++ arguments args ++ ";\n"
    return ("{\n" ++ indent (out ++ "catena_gpu_check(@GPU@GetLastError());\ncatena_gpu_check(@GPU@DeviceSynchronize());\n") ++ "}\n", true)

-- Literal identities are collected from serialized AST data, not a second syntax tree.
private def valueIdentities : Value → List String
  | .shared m => [m.name]
  | .mem b => [b.memory.name]
  | _ => []
private def expressionIdentities : AExpr → List String
  | .lit v => valueIdentities v
  | .add a b | .sub a b | .mul a b | .div a b | .mod a b => expressionIdentities a ++ expressionIdentities b
  | .toU64 a | .memSize a => expressionIdentities a
  | _ => []
private def conditionIdentities : BExpr → List String
  | .eq a b | .sameMemory a b | .le a b => expressionIdentities a ++ expressionIdentities b
  | .and a b => conditionIdentities a ++ conditionIdentities b
  | .not a => conditionIdentities a
  | .lit _ => []
private def identities : Stmt → List String
  | .memAlloc _ bytes next => expressionIdentities bytes ++ identities next
  | .memFree _ next => identities next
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
  outputs : List ValueType

def generate (program : Execution.Program) (name target : String) : E Generated := do
  unless target == "cuda" || target == "hip" do throw "unsupported GPU target"
  validateCalls program.body
  let allIds := identities program.body
  let ids := (allIds.mergeSort (· ≤ ·)).eraseDups.zipIdx.map fun (s,i) => (s,i+1)
  let mut l : Lower := { symbol := symbol name, identities := ids, outputs := program.outputs }
  unless (program.parameters.map (·.name)).Nodup do throw "duplicate parameter"
  for (p,i) in program.parameters.zipIdx do
    unless p.type.isABI do throw s!"{p.type} cannot enter through the host ABI"
    let v : Variable := ⟨s!"arg{i}", p.type⟩
    l := { l with inputs := l.inputs ++ [v] }
    if p.type == .mem then
      l := { l with
        memories := l.memories ++ [(p.name, ⟨s!"memory{i}", p.type⟩)]
        owners := l.owners ++ [s!"memory{i}"]
        provenance := l.provenance ++ [(v.name, s!"memory{i}")] }
    l := { l with env := l.env ++ [(p.name,v)], slots := l.slots ++ [(p.name,v)] }
  let lower := statements program.body
  let ((body,live),finalLower) ← lower.run l
  l := finalLower
  if live && !(l.outputs.getD []).isEmpty then throw "host fallthrough cannot supply declared outputs"
  for t in l.outputs.getD [] do
    unless t.isABI do throw "unsupported output ABI type"
  let header := if target == "cuda" then "cuda_runtime.h" else "hip/hip_runtime.h"
  let guard := if target == "cuda" then "__CUDA_ARCH__" else "__HIP_DEVICE_COMPILE__"
  let body := String.join l.kernels ++ renderFunction l (body ++ (if live then cleanup l [] else ""))
  let hasMemory := body.contains "catena_memory"
  let hasAllocation := body.contains "catena_mem_alloc"
  let hasGpu := hasMemory || body.contains "catena_gpu_check" || body.contains "catena_check_launch"
  let hasArithmetic := ["catena_div", "catena_mod", "catena_and", "catena_f32", "catena_fadd", "catena_fsub",
    "catena_fmul", "catena_fdiv", "catena_from_bf16", "catena_bits", "catena_to_bf16", "catena_neg", "catena_max"].any (fun name => body.contains name)
  let prelude := (if hasGpu then s!"#include <{header}>\n" else "#define __host__\n#define __device__\n") ++
    s!"#include <stdint.h>\n#include <stddef.h>\n#include <stdlib.h>\n#include <string.h>\n#include <stdio.h>\n#include <math.h>\n#if defined({guard})\n#define CATENA_DEVICE\n#endif\n" ++
    (include_str "Codegen/types.hpp") ++ "\n" ++
    (if hasArithmetic then (include_str "Codegen/arithmetic.hpp") ++ "\n" else "") ++
    (if hasGpu then (include_str "Codegen/gpu.hpp") ++ "\n" else "") ++
    (if hasMemory then (include_str "Codegen/memory.hpp") ++ "\n" else "") ++
    (if hasAllocation then (include_str "Codegen/allocation.hpp") ++ "\n" else "")
  let source := (prelude ++ body).replace "@GPU@" target |>.replace "@PROPERTIES@" (if target == "cuda" then "cudaDeviceProp" else "hipDeviceProp_t")
  let flags := if target == "cuda" then ["--std=c++17", "--fmad=false", "--ftz=false", "--prec-div=true", "--prec-sqrt=true"] else
    ["--std=c++17", "-ffp-contract=off", "-fno-fast-math", "-fdenormal-fp-math=ieee"]
  return ⟨target, source, flags, ids, name, l.symbol, program.parameters, l.outputs.getD []⟩
end CatenaLean.Codegen
