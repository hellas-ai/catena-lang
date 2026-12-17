import CatenaLean.Codegen.IR
import Lean

namespace CatenaLean.Codegen.Render
open Lean

def nativeName : String → Except String String
  | "grid.make" => .ok "catena_make_grid"
  | "u8.to-u64" => .ok "uint64_t" | "u64.to-u8" => .ok "uint8_t"
  | "f32.to-bf16" => .ok "catena_to_bf16" | "bf16.to-f32" => .ok "catena_from_bf16"
  | "u64.to-f32" => .ok "float" | "u64.bits-to-f32" => .ok "catena_f32"
  | "f32.bits-to-u64" => .ok "catena_bits" | "f32.neg" => .ok "catena_neg"
  | "f32.sqrt" => .ok "sqrtf" | "f32.exp" => .ok "expf" | "f32.sin" => .ok "sinf"
  | "f32.cos" => .ok "cosf" | "f32.pow" => .ok "powf" | "f32.max" => .ok "catena_max"
  | n => .error s!"no native implementation for {n}"


def cname : ValueType → String
  | .bool => "uint8_t" | .u16 => "uint16_t" | .u32 => "uint32_t"
  | .u8 => "uint8_t" | .u64 => "uint64_t"
  | .f32 => "float" | .bf16 => "uint16_t" | .grid => "catena_grid"
  | .shared | .mem => "catena_memory"
def word (n : Nat) : String := s!"UINT64_C({n})"

partial def renderExpr : Expr → String
  | .literal v id => match v with
    | .bool x => if x then "uint8_t(1)" else "uint8_t(0)"
    | .u8 x => s!"uint8_t({word x.toNat})"
    | .u16 x => s!"uint16_t({word x.toNat})"
    | .u32 x => s!"uint32_t({word x.toNat})"
    | .u64 x => word x.toNat
    | .f32 x => s!"catena_f32({word x.bits.toNat})"
    | .bf16 x => s!"uint16_t({word x.bits.toNat})"
    | .grid g => "catena_grid{" ++ word g.blockCount ++ ", " ++ word g.threadsPerBlock ++ "}"
    | .shared _ => "catena_memory{nullptr, 0, " ++ word id ++ "}"
    | .mem b => "catena_memory{nullptr, " ++ word b.byteLength ++ ", " ++ word id ++ "}"
  | .variable n => n
  | .thread t => match t with
    | .threadId => "(uint64_t(blockIdx.x)*uint64_t(blockDim.x)+uint64_t(threadIdx.x))"
    | .blockId => "uint64_t(blockIdx.x)" | .inBlockThreadId => "uint64_t(threadIdx.x)"
    | .blockCount => "uint64_t(gridDim.x)" | .threadsPerBlock => "uint64_t(blockDim.x)"
  | .cast t a => s!"{cname t}({renderExpr a})"
  | .member a field => s!"({renderExpr a}).{field}"
  | .arithmetic t op a b =>
    let a := renderExpr a
    let b := renderExpr b
    let fn := match op with
      | "+" => "add" | "-" => "sub" | "*" => "mul" | "/" => "div" | _ => "mod"
    if t == .f32 then s!"catena_f{fn}({a}, {b})"
    else if op == "/" || op == "%" then s!"{cname t}(catena_{fn}(uint64_t({a}), uint64_t({b})))"
    else s!"{cname t}((uint64_t({a})) {op} (uint64_t({b})))"
  | .call name args => s!"{name}({String.intercalate ", " (args.map renderExpr)})"
  | .boolean b => if b then "true" else "false"
  | .not a => s!"!({renderExpr a})"
  | .compare op a b => s!"(({renderExpr a}) {op} ({renderExpr b}))"
  | .conjunction terms => String.intercalate " && " (terms.map renderExpr)

def join := String.intercalate ", "

-- Indent structured fragments as they are nested, without parsing emitted C++.
def indent (source : String) : String :=
  String.intercalate "\n" ((source.splitOn "\n").map fun line =>
    if line.isEmpty then line else "    " ++ line)

def arguments (items : List String) : String :=
  if items.isEmpty then "()"
  else "(\n" ++ indent (String.intercalate ",\n" items) ++ "\n)"

partial def renderBody (body : List Instruction) : String :=
  String.join (body.map renderInstruction)
where
  renderInstruction : Instruction → String
    | .assign target value => s!"{target} = {renderExpr value};\n"
    | .load executionSpace result memory index =>
      s!"{result.name} = catena_{if executionSpace == .device then "device" else "host"}_load({memory.name}, {renderExpr index});\n"
    | .store executionSpace memory index value =>
      s!"catena_{if executionSpace == .device then "device" else "host"}_store({memory.name}, {renderExpr index}, {renderExpr value});\n"
    | .branch condition yes no =>
      "if (" ++ renderExpr condition ++ ") {\n" ++ indent (renderBody yes) ++
      "} else {\n" ++ indent (renderBody no) ++ "}\n"
    | .loop condition body =>
      "while (" ++ renderExpr condition ++ ") {\n" ++ indent (renderBody body) ++ "}\n"
    | .scope body => "{\n" ++ indent (renderBody body) ++ "}\n"
    | .letValue result value => s!"{cname result.type} {result.name} = {renderExpr value};\n"
    | .evaluate value => s!"(void)({renderExpr value});\n"
    | .publish index value => s!"*out{index} = {renderExpr value};\n"
    | .ret => "return;\n"
    | .sync => "catena_gpu_check(@GPU@DeviceSynchronize());\n"
    | .allocate owner bytes => s!"{owner} = catena_mem_alloc({renderExpr bytes});\n"
    | .free memory => s!"catena_mem_free({memory});\n"
    | .setLive owner live => s!"{owner}_live = {if live then "true" else "false"};\n"
    | .barrier label => s!"__syncthreads(); // barrier {label}\n"
    | .launch kernel grid captures shared => Id.run do
      let mut out := "size_t shared_bytes = 0;\n"
      let mut args := captures.map (·.name)
      for (v, sz) in shared do
        out := out ++ s!"uint64_t {v.name}_bytes = {renderExpr sz};\nuint64_t {v.name}_offset = catena_shared_append(shared_bytes, {v.name}_bytes);\n"
        args := args ++ [s!"{v.name}_offset", s!"{v.name}_bytes"]
      out := out ++ s!"catena_check_launch({grid.name}, shared_bytes);\n{kernel}<<<dim3(uint32_t({grid.name}.blocks)), dim3(uint32_t({grid.name}.threads)), shared_bytes>>>" ++ arguments args ++ ";\n"
      return "{\n" ++ indent (out ++ "catena_gpu_check(@GPU@GetLastError());\ncatena_gpu_check(@GPU@DeviceSynchronize());\n") ++ "}\n"

def renderFunction (l : Function) : String := Id.run do
  let mut inputs := l.parameters.map fun v =>
    s!"{cname v.type} {v.name}"
  inputs := inputs ++ l.sharedParameters.flatMap (fun v => [s!"uint64_t {v.name}_offset", s!"uint64_t {v.name}_bytes"])
  unless l.executionSpace == .device do inputs := inputs ++ (l.returnTypes.zipIdx.map fun (t,i) => s!"{cname t}* out{i}")
  let signature := (if l.executionSpace == .device then "__global__" else "extern \"C\" __host__") ++
    s!" void {l.functionSymbol}" ++ arguments inputs ++ (if l.executionSpace == .device then " {\n" else " noexcept {\n")
  let mut out := ""
  if l.executionSpace == .device && !l.sharedParameters.isEmpty then
    out := out ++ "extern __shared__ unsigned char catena_shared[];\n"
    for (v,i) in l.sharedParameters.zipIdx do
      out := out ++ s!"catena_memory {v.name}" ++ "{catena_shared+" ++ s!"{v.name}_offset, {v.name}_bytes, UINT64_C({i+1})" ++ "};\n"
  for v in l.localDeclarations do out := out ++ s!"{cname v.type} {v.name}" ++ "{};\n"
  unless l.executionSpace == .device do
    for (_,i) in l.returnTypes.zipIdx do
      out := out ++ s!"catena_assert(out{i} != nullptr);\n"
    for v in l.parameters do
      if v.type == .bool then out := out ++ s!"catena_assert({v.name} <= 1);\n"
    let buffers := l.parameters.filter (·.type == .mem)
    for (v,i) in buffers.zipIdx do
      out := out ++ s!"catena_check_buffer({v.name});\n"
      for b in buffers.take i do out := out ++ s!"catena_check_disjoint({v.name}, {b.name});\n"
    for (v,i) in l.parameters.zipIdx do
      if v.type == .mem then
        out := out ++ s!"const catena_memory memory{i} = arg{i};\n"
  unless l.executionSpace == .device do
    for name in l.allocationDeclarations do out := out ++ s!"catena_memory {name}" ++ "{};\n"
    -- Some owners are transferred directly to outputs, so their liveness flags
    -- need no cleanup check. Keep uniform bookkeeping without unused warnings.
    for (v,i) in l.parameters.zipIdx do
      if v.type == .mem then out := out ++ s!"[[maybe_unused]] bool memory{i}_live = true;\n"
    for name in l.allocationDeclarations do out := out ++ s!"[[maybe_unused]] bool {name}_live = false;\n"
  return signature ++ indent (out ++ renderBody l.instructions) ++ "}\n\n"

def renderModule (functions : List Function) (target : String) : String := Id.run do
  let header := if target == "cuda" then "cuda_runtime.h" else "hip/hip_runtime.h"
  let guard := if target == "cuda" then "__CUDA_ARCH__" else "__HIP_DEVICE_COMPILE__"
  let body := String.join (functions.map renderFunction)
  let hasMemory := body.contains "catena_memory"
  let hasAllocation := body.contains "catena_mem_alloc"
  let hasGpu := hasMemory || body.contains "catena_gpu_check" || body.contains "catena_check_launch"
  let hasArithmetic := ["catena_div", "catena_mod", "catena_and", "catena_f32", "catena_fadd", "catena_fsub",
    "catena_fmul", "catena_fdiv", "catena_from_bf16", "catena_bits", "catena_to_bf16", "catena_neg", "catena_max"].any (fun name => body.contains name)
  let prelude := (if hasGpu then s!"#include <{header}>\n" else "#define __host__\n#define __device__\n") ++
    s!"#include <stdint.h>\n#include <stddef.h>\n#include <stdlib.h>\n#include <string.h>\n#include <stdio.h>\n#include <math.h>\n#if defined({guard})\n#define CATENA_DEVICE\n#endif\n" ++
    (include_str "types.hpp") ++ "\n" ++
    (if hasArithmetic then (include_str "arithmetic.hpp") ++ "\n" else "") ++
    (if hasGpu then (include_str "gpu.hpp") ++ "\n" else "") ++
    (if hasMemory then (include_str "memory.hpp") ++ "\n" else "") ++
    (if hasAllocation then (include_str "allocation.hpp") ++ "\n" else "")
  return (prelude ++ body).replace "@GPU@" target |>.replace "@PROPERTIES@" (if target == "cuda" then "cudaDeviceProp" else "hipDeviceProp_t")

end CatenaLean.Codegen.Render
