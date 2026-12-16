import CatenaLean.Verify
import CatenaLean.Codegen
import CatenaLean.Serialization.Program
import CatenaLean.Serialization.Configuration

namespace CatenaLean.Api.FFI
open Lean Serialization.Program Serialization.Configuration

/-! The C entrypoint wrapped by catena-lean-core. JSON is decoded here into typed
operation arguments, and typed results are encoded here for consumers. -/

/-- C consumers own opaque handles. Programs and configurations remain the existing
DSL and execution types; the JSON view is explicitly an external representation. -/
private inductive Handle where
  | empty
  | program : Execution.Program → String → Handle
  | configuration : Execution.Configuration → Execution.Program → Handle


private def getProgram : Handle → IO (Execution.Program × String)
  | .program p name => return (p, name)
  | _ => throw (IO.userError "expected program handle")
private def getConfiguration : Handle → IO (Execution.Configuration × Execution.Program)
  | .configuration c p => return (c, p)
  | _ => throw (IO.userError "expected configuration handle")

private def boundConfiguration (program configuration : Handle) : IO Execution.Configuration := do
  let (p, _) ← getProgram program
  let (c, owner) ← getConfiguration configuration
  unless p.parameters == owner.parameters && p.body == owner.body && p.outputs == owner.outputs do
    throw (IO.userError "configuration belongs to a different program")
  return c


private def loadProgram (p : Execution.Program) (name : String) : IO Handle := do
  IO.ofExcept (Stdlib.Validation.validateCalls p.body)
  return .program p name

private def semanticsVersion := "catena-canonical-v1"
private def stringField (j : Json) (name : String) : IO String := IO.ofExcept (str =<< field j name)
private def key (p : Execution.Program) := (programJson p).compress
private def restoreBound (j : Json) (p : Execution.Program) : IO Execution.Configuration := do
  IO.ofExcept (fields j ["semantics_version", "program", "configuration"])
  unless (← stringField j "semantics_version") == semanticsVersion do
    throw (IO.userError "unsupported semantics version")
  unless (← stringField j "program") == key p do
    throw (IO.userError "configuration belongs to a different program")
  IO.ofExcept (Serialization.Configuration.restore (← IO.ofExcept (field j "configuration")))

private def receiptJson (r : Verify.Receipt) : Json := obj [
  ("checked_declarations", toJson r.checkedDeclarations),
  ("checks", obj [
    ("proofs", obj [("status", toJson "checked"),
      ("artifact_declarations", toJson r.checkedDeclarations),
      ("trusted_environment_declarations", toJson r.trustedEnvironmentDeclarations)]),
    ("admissibility", obj [("status", toJson "accepted"),
      ("trusted_environment", toJson true), ("program", toJson true), ("certificate", toJson true)])]),
  ("certificate_policy", toJson (if r.certificateType == "CatenaLean.Lifetime.Certificate" then
    "lifetime_derivation_v1" else "hoare_derivation_v2")),
  ("certificate_type", toJson r.certificateType),
  ("matched_trusted_environment_declarations", toJson r.matchedDeclarations),
  ("permitted_axioms", toJson (Verify.permittedAxioms.map toString)),
  ("claim", obj <| (["program", "precondition", "postcondition"].zip r.claim.toList).map fun (name, e) =>
    (name, obj [("expression", toJson (toString e))]))]

private def generatedJson (g : Codegen.Generated) : Json := obj [
  ("schema_version", toJson (7 : Nat)), ("dialect", toJson g.target), ("source", toJson g.source),
  ("compiler_flags", toJson g.flags), ("memory_identities", obj (g.identities.map fun (n,i) => (n,toJson i))),
  ("functions", toJson [obj [("source_name",toJson g.name), ("symbol",toJson g.symbol),
    ("inputs",toJson (g.parameters.map parameterJson)), ("outputs",toJson (g.outputs.map typeJson))]])]

private def stepReply (p : Execution.Program) (status : String)
    (c : Execution.Configuration) (steps : Nat) : Handle × Json :=
  (.configuration c p, obj [("status", toJson status),
    ("result", match c.control with | .returned vs => toJson (vs.map valueJson) | _ => Json.null),
    ("steps", toJson steps)])

private def snapshotJson (configuration : Handle) : IO Json := do
  let (c, p) ← getConfiguration configuration
  return obj [("semantics_version",toJson semanticsVersion), ("program",toJson (key p)),
    ("configuration",Serialization.Configuration.snapshot c)]

@[extern "catena_test_support_enabled"]
private opaque testSupportEnabled : Unit → Bool

private def dispatch (op payload : String) (first second : Handle) : IO (Handle × Json) := do
  let j ← IO.ofExcept (Json.parse payload)
  match op with
  | "abi" => return (.empty, obj [("abi_version",toJson (1 : Nat)), ("semantics_version",toJson semanticsVersion),
      ("permitted_axioms",toJson (Verify.permittedAxioms.map toString)),
      ("always_exported_declarations",toJson (← IO.ofExcept Verify.alwaysExportedDeclarations)),
      ("capabilities",toJson ["verify", "load_program", "codegen", "initialize", "step", "advance", "check_transition"]),
      ("codegen_targets",toJson ["cuda", "hip"]), ("snapshot_version",toJson (1 : Nat))])
  | "load_program" =>
    let name ← stringField j "program_name"
    let p ← Verify.loadProgram (← stringField j "content") name.toName
    return (.program p name, obj [])
  | "verify" =>
    let name ← stringField j "program_name"
    let certificate ← stringField j "certificate_name"
    let (p, receipt) ← Verify.verify (← stringField j "content") name.toName certificate.toName
    return (.program p name, receiptJson receipt)
  | "test_load_program" =>
    unless testSupportEnabled () do throw (IO.userError "test support is disabled")
    let version ← IO.ofExcept ((← IO.ofExcept (field j "schema_version")).getNat?)
    unless version == 1 do throw (IO.userError "unsupported program artifact version")
    unless (← stringField j "status") == "decoded_program" do throw (IO.userError "expected decoded_program artifact")
    unless (← stringField j "semantics_version") == semanticsVersion do throw (IO.userError "unsupported semantics version")
    let p ← IO.ofExcept (readProgram (← IO.ofExcept (field j "ast")))
    return (← loadProgram p (← stringField j "declaration"), obj [])
  | "test_export_program" =>
    unless testSupportEnabled () do throw (IO.userError "test support is disabled")
    let (p, n) ← getProgram first
    return (.empty, obj [("schema_version",toJson (1 : Nat)), ("status",toJson "decoded_program"),
      ("semantics_version",toJson semanticsVersion), ("declaration",toJson n), ("ast",programJson p)])
  | "codegen" =>
    let (p, name) ← getProgram first
    return (.empty, generatedJson (← IO.ofExcept (Codegen.generate p name (← stringField j "target"))))
  | "initialize" =>
    let inputs ← IO.ofExcept (readValues (← IO.ofExcept (field j "inputs")))
    let heap ← IO.ofExcept (readCells (← IO.ofExcept (field j "heap")))
    let (p, _) ← getProgram first
    if p.body.hasLifetimes then throw (IO.userError "allocation/free statements currently execute through native code")
    return (.configuration (← IO.ofExcept (Machine.initialize p inputs heap)) p, obj [])
  | "step" =>
    let c ← boundConfiguration first second
    let (p, _) ← getProgram first
    let (status, next) ← IO.ofExcept (Machine.step c)
    return stepReply p status next (if status == "advanced" then 1 else 0)
  | "advance" =>
    let fuel ← IO.ofExcept ((← IO.ofExcept (field j "max_steps")).getNat?)
    let c ← boundConfiguration first second
    let (p, _) ← getProgram first
    let (status, next, count) ← IO.ofExcept (Machine.advance c fuel)
    return stepReply p status next count
  | "check_transition" =>
    let (p, _) ← getProgram first
    let before ← boundConfiguration first second
    let after ← restoreBound j p
    return (.empty, obj [("valid",toJson (← IO.ofExcept (Machine.checkTransition before after)))])
  | "snapshot" => return (.empty, ← snapshotJson first)
  | "restore" =>
    let (p, _) ← getProgram first
    return (.configuration (← restoreBound j p) p, obj [])
  | _ => throw (IO.userError s!"unknown core operation {op}")

/-- Owned arguments and result, wrapped by native/shim.c. -/
@[export catena_core_request]
def request (op payload : String) (first second : Handle) : IO (Handle × String) := do
  try
    let (handle, result) ← dispatch op payload first second
    return (handle, (Json.mkObj [("ok", result)]).compress)
  catch e => return (.empty, (Json.mkObj [("error", toJson e.toString)]).compress)
end CatenaLean.Api.FFI
