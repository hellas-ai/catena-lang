import CatenaLean.Language.Shared

namespace CatenaLean.Execution

/-- Finite representation of the interleaving configurations for execution and serialization. -/
abbrev Store := List (String × Value)
abbrev Cells := List (Address × BitVec 8)
def storeState (s : Store) : State := fun x => ((s.find? (·.1 == x)).map Prod.snd).getD 0
def put (s : Store) (x : Var) (v : Value) : Store := (x, v) :: s.filter (·.1 != x)
def bindValues (s : Store) (xs : List Var) (vs : List Value) : Store :=
  (xs.zip vs).foldl (fun s (x, v) => if v.localValue.isSome then put s x v else s) s

def read (h : Cells) (a : Address) : Option (BitVec 8) := (h.find? (·.1 == a)).map Prod.snd
def write (h : Cells) (a : Address) (v : BitVec 8) : Option Cells :=
  if h.any (·.1 == a) then some (h.map fun (b,w) => (b, if a == b then v else w)) else none
def sharedNames (h : Cells) : List String :=
  (h.filterMap fun (a,_) => if a.space == .shared then some a.memory.name else none).eraseDups

def allocate (h : Cells) (cells : List Address) : Cells := cells.map (·, 0) ++ h
def release (h : Cells) (cells : List Address) : Cells := h.filter (fun x => !cells.contains x.1)

structure Local where
  store : Store
  memories : List (MemRef × MemorySpace × MemRef)
  context : Option ThreadContext := none

/-- Interpret DSL parameters as the initial locals and memory bindings. ABI
ownership validation belongs to the API adapter, not to this binding operation. -/
def Local.ofArguments (parameters : List Parameter) (values : List Value) : Local :=
  ⟨bindValues [] (parameters.map Parameter.name) values,
    (parameters.zip values).filterMap fun (p, v) =>
      v.memoryBinding.map fun (space, memory) => (⟨p.name⟩, space, memory), none⟩

/-- Residual controls retain the DSL statements and their local environments.
Each constructor represents an interleaving control; it adds no operational rules. -/
inductive Control where
  | run : Stmt → Local → Control
  | sequence : Control → Stmt → Local → Control
  | invoke : List String → String → List Value → Local → Control
  | callReturn : List String → String → List Value → Local → Control
  | callFault : List String → String → Local → Control
  | parallel : List (List (Control)) → Local → Control
  | finished : List (List (Control)) → Local → Control
  | sharedScope : List Address → Control → Control
  | done : Local → Control
  | returned : List Value → Control
  | abort : Control
instance : Inhabited (Control) := ⟨.abort⟩

structure Configuration where
  control : Control
  heap : Cells

/-- Executable DSL input. Certification adds proofs to this syntax; the wire
adapter does not define a separate program language. -/
structure Program where
  parameters : List Parameter
  body : Stmt
  outputs : Option (List ValueType) := none

/-- The semantics' initial configuration. The API validates the ABI before
calling this pure constructor. -/
def Program.initialize (program : Program) (values : List Value) (heap : Cells) : Configuration :=
  ⟨.run program.body (Local.ofArguments program.parameters values), heap⟩

def memoryEnv (l : Local) : MemoryEnv :=
  fun x => (l.memories.find? (·.1 == x)).map Prod.snd

def eval (l : Local) (a : AExpr) : Option Value := a.eval (storeState l.store) l.context
def test (l : Local) (b : BExpr) : Option Bool := b.eval (storeState l.store) l.context
def arguments (l : Local) (args : List AExpr) : Option (List Value) :=
  evalArgs (storeState l.store) args l.context
def location (l : Local) (a : Location) : Option Address :=
  a.eval (memoryEnv l) (storeState l.store) l.context

/-- Only completed residuals are terminal; DSL `skip` takes its explicit step. -/
def Control.completed : Control → Bool
  | .done _ | .returned _ | .finished _ _ => true
  | _ => false

def Control.terminal : Control → Option String
  | .done _ | .returned _ | .finished _ _ => some "halted"
  | .abort => some "faulted"
  | _ => none

/-- Residual continuation frames retain their lexical memory environment.
Abrupt exits remain explicit transitions, as in the authoritative Lean rules. -/
def sequence (active : Control) (next : Stmt) (caller : Local) : Control :=
  .sequence active next caller

/-- Offers do not execute. Sequence contexts propagate them structurally. -/
def offer : Control → Option (Nat × Control)
  | .run (.barrier n) l => some (n, .done l)
  | .sequence active next l =>
      (offer active).map fun (n, active) => (n, sequence active next l)
  | _ => none
termination_by c => sizeOf c

-- Defined structurally to avoid a dependence on the representation of Store.
def controlDepth : Control → Nat
  | .sequence a _ _ | .sharedScope _ a => controlDepth a + 1
  | .parallel blocks _ =>
    (blocks.map (fun ts => (ts.map controlDepth).foldl max 0)).foldl max 0 + 1
  | _ => 1
termination_by c => sizeOf c
decreasing_by
  all_goals simp_wf
  all_goals try omega
  have h := List.sizeOf_lt_of_mem ‹ts ∈ blocks›
  have h' := List.sizeOf_lt_of_mem ‹_ ∈ ts›
  omega

end CatenaLean.Execution
