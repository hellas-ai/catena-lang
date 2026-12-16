import CatenaLean

namespace Decode
open CatenaLean

-- Syntax coverage, deliberately not a certificate of executability.
def parameters : List Parameter := [⟨"u8", .u8⟩, ⟨"u64", .u64⟩, ⟨"nat", .nat⟩,
  ⟨"f32", .f32⟩, ⟨"bf16", .bf16⟩, ⟨"grid", .grid⟩, ⟨"mem", .mem⟩,
  ⟨"shared", .shared⟩, ⟨"buffer", .buffer⟩]

def literals : List AExpr := [
  .lit (.u8 255), .lit (.u64 (2^64-1)), .lit (.nat (2^128)),
  .lit (.f32 ⟨0x80000000⟩), .lit (.bf16 ⟨0x7fc1⟩),
  .lit (.mem ⟨"global"⟩), .lit (.shared ⟨"shared"⟩),
  .lit (.buffer ⟨⟨"buffer"⟩, 17⟩), .lit (.grid ⟨3, 5⟩)]

def expressions : List AExpr := literals ++ [
  .toNat (.lit 1), .toU64 (.lit (.nat 2)),
  .bufferSize (.var "buffer"), .bufferRef (.var "buffer"),
  .thread .threadId, .thread .blockId, .thread .inBlockThreadId,
  .thread .blockCount, .thread .threadsPerBlock,
  .add (.var "x") (.lit 1), .sub (.var "x") (.lit 1),
  .mul (.var "x") (.lit 2), .div (.var "x") (.lit 2),
  .mod (.var "x") (.lit 2)]

def statements : List Stmt := [
  .skip, .assign (String.ofList ['λ']) (.lit 7), .read "x" ⟨"buffer", .lit 0⟩,
  .write ⟨"buffer", .lit 1⟩ (.var "x"),
  .ifThenElse (.and (.not (.lit false)) (.eq (.lit 1) (.lit 1))) .skip (.ret []),
  .whileDo (.le (.var "x") (.lit 10)) (.assign "x" (.add (.var "x") (.lit 1))),
  .call ["result"] "f32.sqrt" [.lit (.f32 ⟨0⟩)],
  .barrier 42, .parallelFor "g" (.ret []) [⟨"tile", .lit 64⟩], .ret expressions]

def direct : Stdlib.Program where
  parameters := []
  validABI := ⟨⟨.nil⟩, by decide⟩
  body := statements.foldr Stmt.seq .skip

private def helper (n : Nat) (s : Stmt) : Stmt :=
  match n with | 0 => s | n+1 => helper n s

-- Exercise beta, let, projection, recursive helpers, and list computation.
def indirect : Stdlib.Program :=
  let pair := (direct, 3)
  (fun p => { p with body := helper pair.2 p.body }) pair.1

def tooDeep : Stdlib.Program :=
  { direct with body := (List.replicate 300 Stmt.skip).foldr Stmt.seq .skip }

def unknownCall : Stdlib.Program :=
  { direct with body := .call ["r"] "arbitrary.external" [] }

def wrongCallArity : Stdlib.Program :=
  { direct with body := .call ["r"] "f32.sqrt" [] }

def wrongCallType : Stdlib.Program :=
  { direct with body := .call ["r"] "f32.sqrt" [.lit (.u64 1)] }

opaque hidden : Stmt := .skip
def unsupported : Stdlib.Program := { direct with body := hidden }
end Decode
