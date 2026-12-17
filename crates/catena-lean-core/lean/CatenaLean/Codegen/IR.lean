import CatenaLean.Semantics.Execution.State

namespace CatenaLean.Codegen

inductive ExecutionSpace where
  | host
  | device
  deriving BEq

structure Variable where
  name : String
  type : ValueType
  deriving BEq
instance : Inhabited Variable := ⟨⟨"", .u64⟩⟩

-- Expressions remain trees so loop conditions are evaluated on every iteration.
inductive Expr where
  | literal (value : Value) (identity : Nat := 0)
  | variable (name : String)
  | thread (field : ThreadField)
  | cast (type : ValueType) (value : Expr)
  | member (value : Expr) (field : String)
  | arithmetic (type : ValueType) (op : String) (left right : Expr)
  | call (name : String) (args : List Expr)
  | boolean (value : Bool)
  | not (value : Expr)
  | compare (op : String) (left right : Expr)
  | conjunction (terms : List Expr)

structure Expression where
  value : Expr
  type : ValueType
  owner : Option String := none

inductive Instruction where
  | assign (target : String) (value : Expr)
  | load (executionSpace : ExecutionSpace) (result memory : Variable) (index : Expr)
  | store (executionSpace : ExecutionSpace) (memory : Variable) (index value : Expr)
  | branch (condition : Expr) (yes no : List Instruction)
  | loop (condition : Expr) (body : List Instruction)
  | scope (body : List Instruction)
  | letValue (result : Variable) (value : Expr)
  | evaluate (value : Expr)
  | publish (index : Nat) (value : Expr)
  | ret
  | sync
  | allocate (owner : String) (bytes : Expr)
  | free (memory : String)
  | setLive (owner : String) (live : Bool)
  | barrier (label : Nat)
  | launch (kernel : String) (grid : Variable) (captures : List Variable)
      (shared : List (Variable × Expr))

structure Function where
  functionSymbol : String
  executionSpace : ExecutionSpace := .host
  parameters : List Variable := []
  sharedParameters : List Variable := []
  localDeclarations : List Variable := []
  returnTypes : List ValueType := []
  allocationDeclarations : List String := []
  instructions : List Instruction := []

end CatenaLean.Codegen
