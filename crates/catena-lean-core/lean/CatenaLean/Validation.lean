import CatenaLean.Language.Syntax

namespace CatenaLean

/-- A path in the statement tree, independent of source-file locations. -/
inductive StmtStep where
  | seqFirst | seqSecond | thenBranch | elseBranch | loopBody | parallelBody
  deriving Repr, DecidableEq

inductive CheckErrorKind where
  | threadOutsideParallel
  | unknownFunction (name : String)
  | undeclaredVariable (name : Var)
  | uninitializedVariable (name : Var)
  | argumentCount (callee : String) (expected actual : Nat)
  | resultCount (callee : String) (expected actual : Nat)
  | returnCount (expected actual : Nat)
  | duplicateDestination (name : Var)
  | duplicateVariable (name : Var)
  | duplicateOutput (name : Var)
  | externalLocals (name : String)
  | kernelOnly (operation : String)
  | kernelOutputs
  | externalKernel (name : String)
  | unknownMemory (name : String)
  | duplicateMemory (name : String)
  | memoryLocal (name : String)
  | missingReturn
  | typeMismatch (site : String) (expected actual : ValueType)
  | unsupportedOperation (operation : String) (type : ValueType)
  | valueCount (site : String) (expected actual : Nat)
  deriving Repr, DecidableEq

structure CheckError where
  kind : CheckErrorKind
  functionName : Option String := none
  path : List StmtStep := []
  deriving Repr, DecidableEq

def CheckError.at (step : StmtStep) (error : CheckError) : CheckError :=
  { error with path := step :: error.path }

private def StmtStep.label : StmtStep → String
  | .seqFirst => "first"
  | .seqSecond => "second"
  | .thenBranch => "then"
  | .elseBranch => "else"
  | .loopBody => "loop"
  | .parallelBody => "parallel body"

def CheckErrorKind.message : CheckErrorKind → String
  | .threadOutsideParallel => "thread coordinates require a parallel body"
  | .unknownFunction name =>
      s!"unknown or unavailable function '{name}' (calls may only target earlier dependencies)"
  | .undeclaredVariable name => s!"undeclared variable '{name}'"
  | .uninitializedVariable name => s!"variable '{name}' may be uninitialized"
  | .argumentCount name expected actual =>
      s!"call to '{name}' expects {expected} arguments, got {actual}"
  | .resultCount name expected actual =>
      s!"call to '{name}' expects {expected} result destinations, got {actual}"
  | .returnCount expected actual => s!"return expects {expected} values, got {actual}"
  | .duplicateDestination name => s!"duplicate call destination '{name}'"
  | .duplicateVariable name => s!"duplicate input or local variable '{name}'"
  | .duplicateOutput name => s!"duplicate output name '{name}'"
  | .externalKernel name => s!"external function '{name}' cannot be a kernel entry"
  | .externalLocals name => s!"external function '{name}' cannot declare DSL locals"
  | .kernelOnly operation => s!"'{operation}' is only available in a kernel"
  | .kernelOutputs => "kernels return no values; write results to memory"
  | .unknownMemory name => s!"undeclared memory identifier '{name}'"
  | .duplicateMemory name => s!"duplicate memory identifier '{name}'"
  | .memoryLocal name => s!"memory binding '{name}' must be an input or kernel-provided memory, not a local variable"
  | .missingReturn => "function body may finish without returning"
  | .typeMismatch site expected actual => s!"{site}: expected {expected}, got {actual}"
  | .unsupportedOperation op type => s!"operation '{op}' is not defined for {type}"
  | .valueCount site expected actual => s!"{site}: expected {expected} values, got {actual}"

instance : ToString CheckError where
  toString error :=
    let context := match error.functionName with
      | some name => s!"function '{name}', body"
      | none => "program"
    let path := String.join (error.path.map (fun step => s!"/{step.label}"))
    s!"{context}{path}: {error.kind.message}"

def parameter? (params : List Parameter) (name : Var) : Option Parameter :=
  params.find? (fun p => p.name == name && !p.type.isHandle)

private def failure (kind : CheckErrorKind) : Except CheckError α :=
  .error ⟨kind, none, []⟩

def requireType (site : String) (expected actual : ValueType) : Except CheckError Unit :=
  if expected = actual then pure () else failure (.typeMismatch site expected actual)

private def integerResult (op : String) (left right : ValueType) : Except CheckError ValueType := do
  requireType s!"right operand of '{op}'" left right
  match left with
  | .u8 | .u16 | .u32 | .u64 => pure left
  | other => failure (.unsupportedOperation op other)

private def arithmeticResult (op : String) (left right : ValueType) : Except CheckError ValueType := do
  requireType s!"right operand of '{op}'" left right
  match left with
  | .f32 => pure .f32
  | _ => integerResult op left right

def AExpr.infer (params : List Parameter) (a : AExpr) (domain : ExecutionDomain := .host) : Except CheckError ValueType :=
  match a with
  | .thread _ => if domain == .kernel then pure .u64 else failure .threadOutsideParallel
  | .lit value => pure value.type
  | .var name =>
      match parameter? params name with
      | some p => pure p.type
      | none => failure (.undeclaredVariable name)
  | .toU64 a => do
      let t ← a.infer params domain
      if [.u8, .u16, .u32, .u64].contains t then pure .u64 else failure (.unsupportedOperation "toU64" t)
  | .memSize a => do
      requireType "memSize" .mem (← a.infer params domain)
      pure .u64
  | .add a b => do arithmeticResult "add" (← a.infer params domain) (← b.infer params domain)
  | .sub a b => do arithmeticResult "sub" (← a.infer params domain) (← b.infer params domain)
  | .mul a b => do arithmeticResult "mul" (← a.infer params domain) (← b.infer params domain)
  | .div a b => do arithmeticResult "div" (← a.infer params domain) (← b.infer params domain)
  | .mod a b => do integerResult "mod" (← a.infer params domain) (← b.infer params domain)

def BExpr.checkTypes (params : List Parameter) (b : BExpr) (domain : ExecutionDomain := .host) : Except CheckError Unit :=
  match b with
  | .lit _ => pure ()
  | .sameMemory a b => do
      requireType "sameMemory" .mem (← a.infer params domain)
      requireType "sameMemory" .mem (← b.infer params domain)
  | .eq a b => do
      let left ← a.infer params domain
      requireType "right operand of 'eq'" left (← b.infer params domain)
      match left with
      | .mem | .shared => failure (.unsupportedOperation "eq" left)
      | _ => pure ()
  | .le a b => do
      let _ ← integerResult "le" (← a.infer params domain) (← b.infer params domain)
      pure ()
  | .not b => b.checkTypes params domain
  | .and a b => do a.checkTypes params domain; b.checkTypes params domain

/-- Arity is checked by callers before pairing expressions with parameter types. -/
def checkArgumentTypes (site : String) (declared : List Parameter) (domain : ExecutionDomain := .host) :
    List Parameter → List AExpr → Except CheckError Unit
  | p :: ps, a :: args => do
      requireType s!"{site} '{p.name}'" p.type (← a.infer declared domain)
      checkArgumentTypes site declared domain ps args
  | [], [] => pure ()
  | ps, args => .error ⟨.valueCount site ps.length args.length, none, []⟩

private def failCheck (kind : CheckErrorKind) : Except CheckError α :=
  .error ⟨kind, none, []⟩

private def duplicate? : List String → Option String
  | [] => none
  | x :: xs => if xs.contains x then some x else duplicate? xs

private def checkReads (declared available : List Var) : List Var → Except CheckError Unit
  | [] => pure ()
  | x :: xs => do
      if !declared.contains x then failCheck (.undeclaredVariable x)
      else if !available.contains x then failCheck (.uninitializedVariable x)
      else checkReads declared available xs

private def checkDestinations (declared : List Var) : List Var → Except CheckError Unit
  | [] => pure ()
  | x :: xs =>
      if declared.contains x then checkDestinations declared xs
      else failCheck (.undeclaredVariable x)

private def checkMemory (declared : List Parameter) (reference : Location) : Except CheckError Unit :=
  if declared.any (fun p => p.name == reference.memory.name && (p.type.isHandle || p.type == .mem)) then pure ()
  else failCheck (.unknownMemory reference.memory.name)

/-- Definite initialization on normal completion, or an unconditional return. -/
inductive Flow where
  | normal : List Var → Flow
  | returned : Flow
  deriving Repr, DecidableEq

private def mergeFlow : Flow → Flow → Flow
  | .returned, other | other, .returned => other
  | .normal xs, .normal ys => .normal (xs.filter (fun x => ys.contains x))

/-- Return the first structural error, including its path in the statement tree.
Unreachable statements are still checked for scope and call signatures. -/
def Stmt.validate (fs : Functions) (declared returns : List Parameter)
    (available : List Var) (stmt : Stmt) (domain : ExecutionDomain := .host) : Except CheckError Flow :=
  let localDeclared := declared.filter (fun p => !p.type.isHandle)
  match stmt with
  | .memAlloc name bytes next => do
      checkReads (localDeclared.map Parameter.name) available bytes.reads
      requireType "allocation size" .u64 (← bytes.infer declared domain)
      next.validate fs (⟨name, .mem⟩ :: declared.filter (·.name != name)) returns
        (name :: available) domain
  | .memFree name next => do
      checkReads (localDeclared.map Parameter.name) available [name]
      requireType "free descriptor" .mem (← (AExpr.var name).infer declared domain)
      next.validate fs declared returns available domain
  | .parallelFor name body shared => do
      checkReads (localDeclared.map Parameter.name) available [name]
      requireType "parallelFor grid" .grid (← (AExpr.var name).infer declared)
      if let some name := duplicate? (shared.map (fun d => d.name.name)) then
        failCheck (.duplicateMemory name)
      for declaration in shared do
        if declared.any (fun p => p.name == declaration.name.name) then
          failCheck (.duplicateMemory declaration.name.name)
        checkReads (localDeclared.map Parameter.name) available declaration.size.reads
        requireType s!"shared size '{declaration.name.name}'" .u64
          (← declaration.size.infer declared)
      let memories := shared.map (fun d => Parameter.mk d.name.name .shared)
      let _ ← (body.validate fs (declared ++ memories) [] available .kernel).mapError
        (CheckError.at .parallelBody)
      pure (.normal available)
  | .skip => pure (.normal available)
  | .assign x a => do
      checkDestinations (localDeclared.map Parameter.name) [x]
      checkReads (localDeclared.map Parameter.name) available a.reads
      let some p := parameter? declared x | failCheck (.undeclaredVariable x)
      requireType s!"assignment to '{x}'" p.type (← a.infer declared domain)
      pure (.normal (x :: available))
  | .read x reference => do
      checkDestinations (localDeclared.map Parameter.name) [x]
      checkReads (localDeclared.map Parameter.name) available reference.index.reads
      checkMemory declared reference
      requireType "read index" .u64 (← reference.index.infer declared domain)
      let some p := parameter? declared x | failCheck (.undeclaredVariable x)
      requireType s!"read destination '{x}'" .u8 p.type
      pure (.normal (x :: available))
  | .write reference value => do
      checkReads (localDeclared.map Parameter.name) available (reference.index.reads ++ value.reads)
      checkMemory declared reference
      requireType "write index" .u64 (← reference.index.infer declared domain)
      requireType "write value" .u8 (← value.infer declared domain)
      pure (.normal available)
  | .seq first second => do
      let flow ← (first.validate fs declared returns available domain).mapError (CheckError.at .seqFirst)
      match flow with
      | .normal next =>
          (second.validate fs declared returns next domain).mapError (CheckError.at .seqSecond)
      | .returned =>
          let _ ← (second.validate fs declared returns (localDeclared.map Parameter.name) domain).mapError (CheckError.at .seqSecond)
          pure .returned
  | .ifThenElse b yes no => do
      checkReads (localDeclared.map Parameter.name) available b.reads
      b.checkTypes declared domain
      let left ← (yes.validate fs declared returns available domain).mapError (CheckError.at .thenBranch)
      let right ← (no.validate fs declared returns available domain).mapError (CheckError.at .elseBranch)
      pure (mergeFlow left right)
  | .whileDo b body => do
      checkReads (localDeclared.map Parameter.name) available b.reads
      b.checkTypes declared domain
      let _ ← (body.validate fs declared returns available domain).mapError (CheckError.at .loopBody)
      pure (.normal available)
  | .ret args => do
      if args.length != returns.length then failCheck (.returnCount returns.length args.length)
      else do
        checkReads (localDeclared.map Parameter.name) available (args.flatMap AExpr.reads)
        checkArgumentTypes "return" declared domain returns args
        pure .returned
  | .barrier _ =>
      if domain == .kernel then pure (.normal available) else failCheck (.kernelOnly "barrier")
  | .call destinations name args => do
      let some (f, _) := Functions.resolve fs name
        | failCheck (.unknownFunction name)
      if f.domain == .kernel then failCheck (.kernelOnly name) else pure ()
      if args.length != f.signature.inputs.length then
        failCheck (.argumentCount name f.signature.inputs.length args.length)
      else if destinations.length != f.signature.outputs.length then
        failCheck (.resultCount name f.signature.outputs.length destinations.length)
      else do
        if let some x := duplicate? destinations then
          failCheck (.duplicateDestination x)
        else do
          checkDestinations (localDeclared.map Parameter.name) destinations
          checkReads (localDeclared.map Parameter.name) available (args.flatMap AExpr.reads)
          checkArgumentTypes s!"argument of '{name}'" declared domain f.signature.inputs args
          checkArgumentTypes s!"destination of '{name}'" declared domain f.signature.outputs
            (destinations.map AExpr.var)
          pure (.normal (destinations ++ available))

def Function.validate (prior : Functions) (f : Function) : Except CheckError Unit :=
  let check : Except CheckError Unit := do
    let inputs := f.signature.inputs.map Parameter.name
    let context := if f.domain == .kernel then contextMemories else []
    let declared := f.signature.inputs ++ context ++ f.locals
    if let some x := duplicate? (f.signature.inputs.map Parameter.name) then failCheck (.duplicateVariable x)
    else if let some x := duplicate? ((declared.filter (fun p => !p.type.isHandle)).map Parameter.name) then
      failCheck (.duplicateVariable x)
    else if let some x := duplicate? ((declared.filter (fun p => p.type.isHandle)).map Parameter.name) then
      failCheck (.duplicateMemory x)
    else if let some p := f.locals.find? (fun p => p.type.isHandle) then failCheck (.memoryLocal p.name)
    else if let some x := duplicate? (f.signature.outputs.map Parameter.name) then
      failCheck (.duplicateOutput x)
    else do
      match f.implementation with
      | .defined body =>
          if f.domain == .kernel && !f.signature.outputs.isEmpty then failCheck .kernelOutputs
          else
            match ← body.validate prior declared f.signature.outputs
                (inputs ++ context.map Parameter.name) f.domain with
            | .returned => pure ()
            | .normal _ => failCheck .missingReturn
      | .external =>
          if !f.locals.isEmpty then failCheck (.externalLocals f.name)
          else if f.domain == .kernel then failCheck (.externalKernel f.name)
          else pure ()
  check.mapError (fun error => { error with functionName := some f.name })

def Functions.validate : Functions → Except CheckError Unit
  | [] => pure ()
  | f :: prior => do
      f.validate prior
      Functions.validate prior

end CatenaLean
