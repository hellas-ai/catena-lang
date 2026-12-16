import CatenaLean.Decode
import CatenaLean.Serialization.Declarations
import Lean

namespace CatenaLean.Verify
open Lean Serialization.Declarations

/-! Verification has two explicit stages: kernel proof checking and Catena admission.
Only checked exports may reach program reduction or certificate admission. -/

def permittedAxioms : List Name := [`propext, `Quot.sound, `Classical.choice]

/-- Only `checkProofs` constructs this value. Reduction uses the environment
returned by the kernel, never an unchecked environment assembled from input. -/
structure CheckedExport where
  private mk ::
  declarations : Export
  env : Lean.Environment

/-- Check every exported declaration and proof in a fresh Lean kernel environment.
This establishes well-typedness under the permitted axioms, not Catena admission.
No producer tactics, native code, or IO actions are executed. -/
def checkProofs (artifact : Export) : IO CheckedExport := do
  for (name, ci) in artifact.exported.constMap.toList do
    -- Kernel replay skips these declarations; never report them as checked.
    if ci.isUnsafe || ci.isPartial then
      throw (IO.userError s!"unsupported unsafe or partial declaration {name}")
    if ci matches .axiomInfo _ then
      unless name ∈ permittedAxioms do
        throw (IO.userError s!"unpermitted axiom {name}")
  let base ← Lean.mkEmptyEnvironment
  -- The kernel generates these when it checks Quot; compare them afterwards.
  let quotTargets := [`Quot.mk, `Quot.lift, `Quot.ind]
  let constants := quotTargets.foldl (fun cs n => cs.erase n) artifact.exported.constMap
  let checked ← base.toKernelEnv.replay constants
  for (name, ci) in artifact.exported.constMap.toList do
    unless (checked.find? name).isSome do
      throw (IO.userError s!"declaration was not kernel-checked: {name}")
    if name ∈ `Quot :: quotTargets then
      unless checked.find? name == some ci do
        throw (IO.userError s!"quotient declaration mismatch: {name}")
  return ⟨artifact, Lean.Environment.ofKernelEnv checked⟩

-- The build embeds the configuration alongside the exported declarations.
@[extern "catena_trusted_environment_config"]
private opaque bundledTrustedEnvironmentConfig : Unit → String

private def trustedEnvironmentConfig : Except String Json :=
  Json.parse (bundledTrustedEnvironmentConfig ())

/-- Declarations explicitly added to every export by the build recipe. -/
def alwaysExportedDeclarations : Except String (List String) := do
  fromJson? (← (← trustedEnvironmentConfig).getObjVal? "always_exported_declarations")

private def trustedEnvironmentDeclarations : Except String (List Name) := do
  let verificationContractDeclarations : List String ← fromJson? (← (← trustedEnvironmentConfig).getObjVal? "verification_contract_declarations")
  return (verificationContractDeclarations ++ (← alwaysExportedDeclarations)).map String.toName

/-- Trusted environment identity uses structural declaration equality, never producer names alone. -/
def checkTrustedEnvironment (trustedEnvironment artifact : Export) : Except String Nat := do
  unless (← trustedEnvironment.metadata.getObjVal? "lean") == (← artifact.metadata.getObjVal? "lean") do
    throw "artifact and trusted environment Lean metadata differ"
  for n in ← trustedEnvironmentDeclarations do
    unless trustedEnvironment.exported.constMap.contains n do throw s!"trusted environment lacks configured declaration {n}"
  let mut matched := 0
  for (n, ci) in artifact.exported.constMap.toList do
    match trustedEnvironment.exported.constMap[n]? with
    | some expected =>
      unless ci == expected do throw s!"trusted environment mismatch for {n}"
      matched := matched + 1
    | none =>
      if ci matches .axiomInfo _ | .quotInfo _ then throw s!"unbound primitive declaration {n}"
  return matched

private def defeq (artifact : CheckedExport) (a b : Expr) : Except String Bool :=
  (Kernel.isDefEq artifact.env {} a b).mapError fun _ => "definitional equality failed"

/-- The accepted claim; rendering a receipt belongs to the consumer boundary. -/
structure Receipt where
  matchedDeclarations : Nat
  claim : Array Expr
  checkedDeclarations : Nat
  trustedEnvironmentDeclarations : Nat
  certificateType : String := "CatenaLean.Certification.ProgramCertificate"

/-- The selected program must be closed, have the trusted Stdlib.Program type,
and decode to the supported DSL with valid standard-library calls. -/
def checkProgramAdmissibility (artifact : CheckedExport) (program : Name) :
    Except String Execution.Program := do
  let some p := artifact.declarations.exported.constMap[program]? | throw "program declaration not found"
  unless p.levelParams.isEmpty do throw "program must be a closed declaration"
  let matchesType (name : Name) : Except String Bool :=
    if (artifact.env.find? name).isSome then defeq artifact p.type (mkConst name) else .ok false
  let standard ← matchesType `CatenaLean.Stdlib.Program
  unless standard do
    throw "program must have type Stdlib.Program"
  Decode.program artifact.env program

/-- A valid proof is admitted only when it is a closed ProgramCertificate for
this exact program, trusted function environment, and ABI precondition.
The postcondition is the producer's declared claim, not an externally required goal. -/
def checkCertificateAdmissibility (artifact : CheckedExport) (program certificate : Name) :
    Except String (Array Expr) := do
  let some cert := artifact.declarations.exported.constMap[certificate]? | throw "certificate declaration not found"
  unless cert.levelParams.isEmpty do throw "expected a closed certificate"
  unless cert matches .defnInfo _ | .opaqueInfo _ do throw "expected a closed definition or opaque certificate"
  let ty := cert.type
  if ty.getAppFn == mkConst `CatenaLean.Lifetime.Certificate && ty.getAppNumArgs == 2 then
    let a := ty.getAppArgs
    unless ← defeq artifact (mkConst program) a[0]! do
      throw "program does not match lifetime certificate"
    let parameters := mkApp (mkConst `CatenaLean.Stdlib.Program.parameters) (mkConst program)
    return #[a[0]!, mkApp (mkConst `CatenaLean.ABI.precondition) parameters, a[1]!]
  unless ty.getAppFn == mkConst `CatenaLean.Certification.ProgramCertificate && ty.getAppNumArgs == 3 do
    throw "expected a direct application of CatenaLean.Certification.ProgramCertificate"
  let a := ty.getAppArgs
  let p := mkConst program
  let expectedProgram := mkApp (mkConst `CatenaLean.Stdlib.Program.toProgram) p
  unless ← defeq artifact expectedProgram a[0]! do
    throw "program or execution environments do not match certificate"
  let parameters := mkApp (mkConst `CatenaLean.Stdlib.Program.parameters) p
  let expectedPre := mkApp (mkConst `CatenaLean.ABI.precondition) parameters
  unless ← defeq artifact expectedPre a[1]! do
    throw "certificate precondition must be the trusted ABI precondition"
  return a

/-- Stage two: admit a program/certificate pair after stage one has checked
all declarations and proofs. Proof validity alone never implies admission. -/
def checkAdmissibility (trustedEnvironment artifact : CheckedExport) (program certificate : Name) :
    Except String (Execution.Program × Receipt) := do
  let matched ← checkTrustedEnvironment trustedEnvironment.declarations artifact.declarations
  let executable ← checkProgramAdmissibility artifact program
  let claim ← checkCertificateAdmissibility artifact program certificate
  return (executable, ⟨matched, claim, artifact.declarations.exported.constMap.size,
    trustedEnvironment.declarations.exported.constMap.size,
    (artifact.declarations.exported.constMap[certificate]!).type.getAppFn.constName!.toString⟩)

-- The C shim supplies immutable bytes generated alongside this native core.
@[extern "catena_bundled_trusted_environment"]
private opaque bundledTrustedEnvironment : Unit → String

private initialize trustedEnvironmentCache : IO.Ref (Option CheckedExport) ← IO.mkRef none

/-- Parse and check the bundled trusted environment once, on the single core runtime thread. -/
private def loadTrustedEnvironment : IO CheckedExport := do
  if let some trustedEnvironment ← trustedEnvironmentCache.get then return trustedEnvironment
  let trustedEnvironment ← checkProofs (← Serialization.Declarations.parse (bundledTrustedEnvironment ()))
  discard <| IO.ofExcept (checkTrustedEnvironment trustedEnvironment.declarations trustedEnvironment.declarations)
  trustedEnvironmentCache.set (some trustedEnvironment)
  return trustedEnvironment

private def checkInput (text : String) : IO CheckedExport := do
  try
    checkProofs (← Serialization.Declarations.parse text)
  catch e => throw (IO.userError s!"proof checking failed: {e}")

/-- Public verification is atomic: proof checking and admission always run together. -/
def verify (text : String) (program certificate : Name) : IO (Execution.Program × Receipt) := do
  let trustedEnvironment ← loadTrustedEnvironment
  let artifact ← checkInput text
  IO.ofExcept <| (checkAdmissibility trustedEnvironment artifact program certificate).mapError
    fun e => s!"admissibility check failed: {e}"

/-- Loading requires trusted meanings and program admission, but no certificate. -/
def loadProgram (text : String) (program : Name) : IO Execution.Program := do
  let trustedEnvironment ← loadTrustedEnvironment
  let artifact ← checkInput text
  IO.ofExcept <| (do
    discard <| checkTrustedEnvironment trustedEnvironment.declarations artifact.declarations
    checkProgramAdmissibility artifact program).mapError
      fun e => s!"program admission failed: {e}"

end CatenaLean.Verify
