import CatenaLean.Language.Shared

namespace CatenaLean

inductive Outcome where
  | normal : State → Outcome
  | returned : List Value → Outcome

/-- Runtime control, including explicit sequence and call frames. Frames nest to
form the continuation/call stack; they are not part of the producer's syntax.
Each active command retains its function scope and ABI memory bindings. -/
inductive ThreadState where
  | run (fs : Functions) (stmt : Stmt) (store : State) (memories : MemoryEnv)
      (context : Option ThreadContext := none) : ThreadState
  | sequence (active : ThreadState) (fs : Functions) (next : Stmt) (memories : MemoryEnv)
      (context : Option ThreadContext := none) : ThreadState
  | invoke : Function → Functions → List Value → ThreadState
  | callFrame : ThreadState → State → List Var → List Parameter → ThreadState
  | parallel : List (List ThreadState) → State → ThreadState
  | sharedScope : List Address → ThreadState → ThreadState
  | done : Outcome → ThreadState
  | abort : ThreadState

/-- Initial thread states for one grid. Memory cells must already exist. -/
def Grid.threads (grid : Grid) (fs : Functions) (body : Stmt) (store : State)
    (memories : MemoryEnv) : List (List ThreadState) :=
  (List.finRange grid.blockCount).map fun block =>
    (List.finRange grid.threadsPerBlock).map fun localId =>
      .run fs body store memories (some ⟨grid, ⟨block, localId⟩⟩)

/-- Barriers are labeled offers, not ordinary steps. Offers propagate through
frames without changing stores or memory and execute only via collective release. -/
inductive Offers : ThreadState → Nat → ThreadState → Prop where
  | barrier : Offers (.run fs (.barrier label) s env ctx) label (.done (.normal s))
  | sequence : Offers active label next →
      Offers (.sequence active fs c env ctx) label (.sequence next fs c env ctx)
  | call : Offers active label next →
      Offers (.callFrame active s destinations outputs) label (.callFrame next s destinations outputs)

inductive AllOffer (label : Nat) : List ThreadState → List ThreadState → Prop where
  | nil : AllOffer label [] []
  | cons : Offers thread label next → AllOffer label threads nexts →
      AllOffer label (thread :: threads) (next :: nexts)

/-- One local transition. A defined call enters a body; it never executes that
body atomically. Sequence/call frames propagate exactly one inner transition. -/
inductive LocalStep : ThreadState → Heap → ThreadState → Heap → Prop where
  | skip : LocalStep (.run fs .skip s env ctx) heap (.done (.normal s)) heap
  | assign : a.eval s ctx = some value →
      LocalStep (.run fs (.assign x a) s env ctx) heap (.done (.normal (s.update x value))) heap
  | assignFault : a.eval s ctx = none →
      LocalStep (.run fs (.assign x a) s env ctx) heap .abort heap
  | read : location.eval env s ctx = some address → heap.read address = some byte →
      LocalStep (.run fs (.read x location) s env ctx) heap (.done (.normal (s.update x (.u8 byte)))) heap
  | readFault : location.eval env s ctx = none ∨
      (∃ address, location.eval env s ctx = some address ∧ heap.read address = none) →
      LocalStep (.run fs (.read x location) s env ctx) heap .abort heap
  | write : location.eval env s ctx = some address → value.eval s ctx = some (.u8 byte) →
      heap.write address byte = some final →
      LocalStep (.run fs (.write location value) s env ctx) heap (.done (.normal s)) final
  | writeFault : ¬ (∃ address byte final, location.eval env s ctx = some address ∧
      value.eval s ctx = some (.u8 byte) ∧ heap.write address byte = some final) →
      LocalStep (.run fs (.write location value) s env ctx) heap .abort heap
  | seq : LocalStep (.run fs (.seq a b) s env ctx) heap
      (.sequence (.run fs a s env ctx) fs b env ctx) heap
  | sequenceStep : LocalStep active heap next final →
      LocalStep (.sequence active fs c env ctx) heap (.sequence next fs c env ctx) final
  | sequenceDone : LocalStep (.sequence (.done (.normal s)) fs c env ctx) heap (.run fs c s env ctx) heap
  | sequenceReturn : LocalStep (.sequence (.done (.returned values)) fs c env ctx) heap
      (.done (.returned values)) heap
  | sequenceAbort : LocalStep (.sequence .abort fs c env ctx) heap .abort heap
  | ifTrue : b.eval s ctx = some true →
      LocalStep (.run fs (.ifThenElse b yes no) s env ctx) heap (.run fs yes s env ctx) heap
  | ifFalse : b.eval s ctx = some false →
      LocalStep (.run fs (.ifThenElse b yes no) s env ctx) heap (.run fs no s env ctx) heap
  | ifFault : b.eval s ctx = none →
      LocalStep (.run fs (.ifThenElse b yes no) s env ctx) heap .abort heap
  | whileTrue : b.eval s ctx = some true →
      LocalStep (.run fs (.whileDo b body) s env ctx) heap
        (.sequence (.run fs body s env ctx) fs (.whileDo b body) env ctx) heap
  | whileFalse : b.eval s ctx = some false →
      LocalStep (.run fs (.whileDo b body) s env ctx) heap (.done (.normal s)) heap
  | whileFault : b.eval s ctx = none →
      LocalStep (.run fs (.whileDo b body) s env ctx) heap .abort heap
  | ret : evalArgs s args ctx = some values →
      LocalStep (.run fs (.ret args) s env ctx) heap (.done (.returned values)) heap
  | retFault : evalArgs s args ctx = none →
      LocalStep (.run fs (.ret args) s env ctx) heap .abort heap
  | call : Functions.resolve fs name = some (f, prior) → evalArgs s args ctx = some inputs →
      inputs.map Value.type = f.signature.inputs.map Parameter.type →
      destinations.length = f.signature.outputs.length → destinations.Nodup →
      f.domain = .host →
      LocalStep (.run fs (.call destinations name args) s env ctx) heap
        (.callFrame (.invoke f prior inputs) s destinations f.signature.outputs) heap
  | callFault : ¬ (∃ f prior inputs, Functions.resolve fs name = some (f, prior) ∧
      evalArgs s args ctx = some inputs ∧ inputs.map Value.type = f.signature.inputs.map Parameter.type ∧
      destinations.length = f.signature.outputs.length ∧ destinations.Nodup ∧ f.domain = .host) →
      LocalStep (.run fs (.call destinations name args) s env ctx) heap .abort heap
  | invokeDefined : f.implementation = .defined body →
      LocalStep (.invoke f prior args) heap (.run prior body (f.initial args) (f.memoryEnv args)) heap
  /-- An abstract successful runtime return. An inconsistent contract may allow
  no result; this rule assumes neither executability nor termination of native code. -/
  | invokeExternal : f.implementation = .external → f.Allows args values →
      LocalStep (.invoke f prior args) heap (.done (.returned values)) heap
  | invokeExternalFault : f.implementation = .external → f.Fails args →
      LocalStep (.invoke f prior args) heap .abort heap
  | parallelLaunch : s name = .grid grid → grid.Bounded →
      LocalStep (.run fs (.parallelFor name body []) s env ctx) heap
        (.parallel (grid.threads fs body s env) s) heap
  | parallelAllocate {layout : SharedLayout} : s name = .grid grid → grid.Bounded → declarations ≠ [] →
      SharedDecl.evaluate declarations s = some sizes → layout.Matches sizes →
      layout.Fresh heap →
      LocalStep (.run fs (.parallelFor name body declarations) s env ctx) heap
        (.sharedScope (layout.cells grid)
          (.parallel (grid.threads fs body s (layout.memories env)) s))
        (heap.allocate (layout.cells grid) initial)
  | parallelFault : ¬ (∃ grid sizes, s name = .grid grid ∧ grid.Bounded ∧
      SharedDecl.evaluate declarations s = some sizes) →
      LocalStep (.run fs (.parallelFor name body declarations) s env ctx) heap .abort heap
  | sharedStep : LocalStep active heap next final →
      LocalStep (.sharedScope cells active) heap (.sharedScope cells next) final
  | sharedDone : LocalStep (.sharedScope cells (.done result)) heap
      (.done result) (heap.release cells)
  | sharedAbort : LocalStep (.sharedScope cells .abort) heap .abort (heap.release cells)
  | parallelThread (before after : List (List ThreadState)) (left right : List ThreadState) :
      LocalStep active heap next final →
      LocalStep (.parallel (before ++ (left ++ active :: right) :: after) caller) heap
        (.parallel (before ++ (left ++ next :: right) :: after) caller) final
  | parallelRelease (before after : List (List ThreadState)) :
      AllOffer label threads nexts → threads ≠ [] → nexts ≠ [] →
      LocalStep (.parallel (before ++ threads :: after) caller) heap
        (.parallel (before ++ nexts :: after) caller) heap
  | parallelAbort (before after : List (List ThreadState)) (left right : List ThreadState) :
      LocalStep (.parallel (before ++ (left ++ .abort :: right) :: after) caller) heap .abort heap
  | parallelDone (results : List (List Outcome)) :
      LocalStep (.parallel (results.map (List.map ThreadState.done)) caller) heap
        (.done (.normal caller)) heap
  | callStep : LocalStep active heap next final →
      LocalStep (.callFrame active caller destinations outputs) heap
        (.callFrame next caller destinations outputs) final
  | callReturn : values.map Value.type = outputs.map Parameter.type →
      LocalStep (.callFrame (.done (.returned values)) caller destinations outputs) heap
        (.done (.normal (caller.bind destinations values))) heap
  | callReturnFault : values.map Value.type ≠ outputs.map Parameter.type →
      LocalStep (.callFrame (.done (.returned values)) caller destinations outputs) heap .abort heap
  | callFallthrough : LocalStep (.callFrame (.done (.normal s)) caller destinations outputs) heap .abort heap
  | callAbort : LocalStep (.callFrame .abort caller destinations outputs) heap .abort heap

/-- Finite local traces. The length is only a proof-induction measure, not program
state or a logical resource. Public execution predicates hide it. -/
inductive LocalTrace : Nat → ThreadState → Heap → ThreadState → Heap → Prop where
  | refl : LocalTrace 0 t heap t heap
  | cons : LocalStep first heap next middle → LocalTrace n next middle last final →
      LocalTrace (n + 1) first heap last final

theorem LocalTrace.sharedScope (trace : LocalTrace n state heap (.done result) final) :
    LocalTrace (n + 1) (.sharedScope cells state) heap (.done result) (final.release cells) := by
  generalize equal : ThreadState.done result = last at trace
  induction trace with
  | refl => cases equal; exact .cons .sharedDone .refl
  | cons step rest ih => exact .cons (.sharedStep step) (ih equal)

def LocalSteps (first : ThreadState) (heap : Heap) (last : ThreadState) (final : Heap) : Prop :=
  ∃ n, LocalTrace n first heap last final

/-- Completed execution is reachability through small steps, not a second semantics. -/
def Exec (fs : Functions) (c : Stmt) (s : State) (result : Outcome)
    (memories : MemoryEnv := fun _ => none) (heap : Heap := {}) (final : Heap := {}) : Prop :=
  LocalSteps (.run fs c s memories) heap (.done result) final

def Function.Exec (f : Function) (prior : Functions) (args : List Value)
    (result : Outcome) (heap : Heap := {}) (final : Heap := {}) : Prop :=
  LocalSteps (.invoke f prior args) heap (.done result) final

namespace LocalTrace

theorem done (h : LocalTrace n (.done result) heap last final) :
    n = 0 ∧ last = .done result ∧ final = heap := by
  cases h with
  | refl => exact ⟨rfl, rfl, rfl⟩
  | cons step rest => cases step

theorem abort (h : LocalTrace n .abort heap (.done result) final) : False := by
  cases h with
  | cons step rest => cases step

theorem trans (h₁ : LocalTrace n a h b k) (h₂ : LocalTrace m b k c l) :
    LocalTrace (m + n) a h c l := by
  induction h₁ with
  | refl => simpa using h₂
  | cons step rest ih => simpa [Nat.add_assoc] using LocalTrace.cons step (ih h₂)

theorem sequence (h : LocalTrace n a heap b final) :
    LocalTrace n (.sequence a fs c env) heap (.sequence b fs c env) final := by
  induction h with
  | refl => exact .refl
  | cons step rest ih => exact .cons (.sequenceStep step) ih

theorem callFrame (h : LocalTrace n a heap b final) :
    LocalTrace n (.callFrame a s dests outputs) heap (.callFrame b s dests outputs) final := by
  induction h with
  | refl => exact .refl
  | cons step rest ih => exact .cons (.callStep step) ih

theorem sequence_inv (h : LocalTrace n (.sequence active fs c env) heap (.done result) final) :
    (∃ k m middle state, LocalTrace k active heap (.done (.normal state)) middle ∧
      LocalTrace m (.run fs c state env) middle (.done result) final ∧ k + m + 1 = n) ∨
    (∃ k values, LocalTrace k active heap (.done (.returned values)) final ∧
      result = .returned values ∧ k + 1 = n) := by
  induction n generalizing active heap with
  | zero => cases h
  | succ n ih =>
    cases h with
    | cons step rest =>
      cases step with
      | sequenceStep step =>
        rcases ih rest with ⟨k, m, middle, state, left, right, hn⟩ | ⟨k, values, left, hr, hn⟩
        · exact Or.inl ⟨k+1, m, middle, state, .cons step left, right, by omega⟩
        · exact Or.inr ⟨k+1, values, .cons step left, hr, by omega⟩
      | sequenceDone => exact Or.inl ⟨0, n, _, _, .refl, rest, by omega⟩
      | sequenceReturn =>
        obtain ⟨rfl, heq, rfl⟩ := rest.done
        cases heq
        exact Or.inr ⟨0, _, .refl, rfl, rfl⟩
      | sequenceAbort => exact False.elim rest.abort

theorem callFrame_inv (h : LocalTrace n (.callFrame active caller dests outputs) heap (.done result) final) :
    ∃ k values, LocalTrace k active heap (.done (.returned values)) final ∧
      values.map Value.type = outputs.map Parameter.type ∧
      result = .normal (caller.bind dests values) ∧ k + 1 = n := by
  induction n generalizing active heap with
  | zero => cases h
  | succ n ih =>
    cases h with
    | cons step rest =>
      cases step with
      | callStep step =>
        obtain ⟨k, values, left, ht, hr, hn⟩ := ih rest
        exact ⟨k+1, values, .cons step left, ht, hr, by omega⟩
      | callReturn ht =>
        obtain ⟨rfl, heq, rfl⟩ := rest.done
        cases heq
        exact ⟨0, _, .refl, ht, rfl, rfl⟩
      | callReturnFault => exact False.elim rest.abort
      | callFallthrough => exact False.elim rest.abort
      | callAbort => exact False.elim rest.abort

end LocalTrace

namespace Exec

theorem skip (heap : Heap := {}) : Exec fs .skip s (.normal s) env heap heap :=
  ⟨1, .cons .skip .refl⟩

theorem assign (h : a.eval s = some v) : Exec fs (.assign x a) s (.normal (s.update x v)) env heap heap :=
  ⟨1, .cons (.assign h) .refl⟩

theorem ret (h : evalArgs s args = some values) : Exec fs (.ret args) s (.returned values) env heap heap :=
  ⟨1, .cons (.ret h) .refl⟩

/-- Convenience lemmas compose traces; they do not add execution rules. -/
theorem read (hl : location.eval env s = some address) (hh : heap.read address = some byte) :
    Exec fs (.read x location) s (.normal (s.update x (.u8 byte))) env heap heap :=
  ⟨_, .cons (.read hl hh) .refl⟩

theorem call (hlookup : Functions.resolve fs name = some (f, prior))
    (heval : evalArgs s args = some inputs)
    (ht : inputs.map Value.type = f.signature.inputs.map Parameter.type)
    (hlen : destinations.length = f.signature.outputs.length) (hdup : destinations.Nodup)
    (hdomain : f.domain = .host)
    (hbody : f.Exec prior inputs (.returned values) heap final)
    (hout : values.map Value.type = f.signature.outputs.map Parameter.type) :
    Exec fs (.call destinations name args) s (.normal (s.bind destinations values)) env heap final := by
  obtain ⟨n, body⟩ := hbody
  exact ⟨_, .cons (.call hlookup heval ht hlen hdup hdomain)
    (body.callFrame.trans (.cons (.callReturn hout) .refl))⟩

theorem seq (h₁ : Exec fs a s (.normal middle) env heap shared)
    (h₂ : Exec fs b middle result env shared final) : Exec fs (.seq a b) s result env heap final := by
  obtain ⟨n, left⟩ := h₁
  obtain ⟨m, right⟩ := h₂
  exact ⟨_, .cons .seq (left.sequence.trans (.cons .sequenceDone right))⟩

theorem seqReturn (h : Exec fs a s (.returned values) env heap final) :
    Exec fs (.seq a b) s (.returned values) env heap final := by
  obtain ⟨n, left⟩ := h
  exact ⟨_, .cons .seq (left.sequence.trans (.cons .sequenceReturn .refl))⟩

theorem whileFalse (h : b.eval s = some false) :
    Exec fs (.whileDo b body) s (.normal s) env heap heap := ⟨_, .cons (.whileFalse h) .refl⟩

theorem whileTrue (h : b.eval s = some true)
    (h₁ : Exec fs body s (.normal middle) env heap shared)
    (h₂ : Exec fs (.whileDo b body) middle result env shared final) :
    Exec fs (.whileDo b body) s result env heap final := by
  obtain ⟨n, left⟩ := h₁
  obtain ⟨m, right⟩ := h₂
  exact ⟨_, .cons (.whileTrue h) (left.sequence.trans (.cons .sequenceDone right))⟩

theorem whileReturn (h : b.eval s = some true)
    (h₁ : Exec fs body s (.returned values) env heap final) :
    Exec fs (.whileDo b body) s (.returned values) env heap final := by
  obtain ⟨n, left⟩ := h₁
  exact ⟨_, .cons (.whileTrue h) (left.sequence.trans (.cons .sequenceReturn .refl))⟩

end Exec

theorem Function.exec_defined {f : Function} (himpl : f.implementation = .defined body) :
    f.Exec prior args result heap final ↔ CatenaLean.Exec prior body (f.initial args) result (f.memoryEnv args) heap final := by
  constructor
  · rintro ⟨n, h⟩
    cases h with
    | cons step rest =>
      cases step with
      | invokeDefined hi => cases himpl.symm.trans hi; exact ⟨_, rest⟩
      | invokeExternal hi _ => cases himpl.symm.trans hi
      | invokeExternalFault hi _ => cases himpl.symm.trans hi
  · rintro ⟨n, h⟩
    exact ⟨_, .cons (.invokeDefined himpl) h⟩

theorem Function.exec_external {f : Function} (himpl : f.implementation = .external) :
    f.Exec prior args result heap final ↔ ∃ values, f.Allows args values ∧ result = .returned values ∧ final = heap := by
  constructor
  · rintro ⟨n, h⟩
    cases h with
    | cons step rest =>
      cases step with
      | invokeDefined hi => cases himpl.symm.trans hi
      | invokeExternal hi ha =>
        obtain ⟨_, heq, hh⟩ := rest.done
        cases heq
        exact ⟨_, ha, rfl, hh⟩
      | invokeExternalFault _ _ => exact False.elim rest.abort
  · rintro ⟨values, ha, rfl, rfl⟩
    exact ⟨_, .cons (.invokeExternal himpl ha) .refl⟩

structure Block where
  threads : List ThreadState
  nonempty : threads ≠ []
  heap : Heap

inductive BlockState where
  | running : Block → BlockState
  | finished : List Outcome → Heap → BlockState
  | abort : BlockState

/-- Arbitrary interleavings. Finished threads remain participants, so an early
return cannot remove a thread from a later collective barrier. No fairness assumed. -/
inductive Step : BlockState → BlockState → Prop where
  | thread (before after : List ThreadState) : LocalStep t heap next final →
      Step (.running ⟨before ++ t :: after, by simp, heap⟩)
        (.running ⟨before ++ next :: after, by simp, final⟩)
  | release : AllOffer label block.threads threads → (hne : threads ≠ []) →
      Step (.running block) (.running ⟨threads, hne, block.heap⟩)
  | abort (before after : List ThreadState) :
      Step (.running ⟨before ++ .abort :: after, by simp, heap⟩) .abort
  | finish (results : List Outcome) (hne : results ≠ []) :
      Step (.running ⟨results.map ThreadState.done, by simpa using hne, heap⟩) (.finished results heap)

inductive Steps : BlockState → BlockState → Prop where
  | refl : Steps cfg cfg
  | cons : Step first next → Steps next last → Steps first last

theorem Steps.trans (left : Steps first middle) (right : Steps middle last) : Steps first last := by
  induction left with
  | refl => exact right
  | cons step rest ih => exact .cons step (ih right)

/-- A local trace can be scheduled within a block; other threads remain present. -/
theorem LocalTrace.inBlock (h : LocalTrace n first heap last final)
    (before after : List ThreadState) :
    Steps (.running ⟨before ++ first :: after, by simp, heap⟩)
      (.running ⟨before ++ last :: after, by simp, final⟩) := by
  induction h with
  | refl => exact .refl
  | cons step rest ih => exact .cons (.thread before after step) ih

def Block.Finished (block : Block) : Prop := ∃ results : List Outcome, block.threads = results.map ThreadState.done

/-- Every block transition is a local step, a collective release, an abort,
or completion. Useful for establishing that a configuration is deadlocked. -/
theorem Step.enabled (h : Step (.running block) next) :
    (∃ t ∈ block.threads, ∃ next final, LocalStep t block.heap next final) ∨
    (∃ label threads, AllOffer label block.threads threads) ∨
    ThreadState.abort ∈ block.threads ∨ block.Finished := by
  cases h with
  | thread before after step => exact .inl ⟨_, by simp, _, _, step⟩
  | release offers _ => exact .inr (.inl ⟨_, _, offers⟩)
  | abort before after => exact .inr (.inr (.inl (by simp)))
  | finish results _ => exact .inr (.inr (.inr ⟨results, rfl⟩))

def Block.Deadlocked (block : Block) : Prop :=
  ¬ ∃ next, Step (.running block) next

def Diverges (initial : BlockState) : Prop :=
  ∃ execution : Nat → BlockState, execution 0 = initial ∧ ∀ n, Step (execution n) (execution (n + 1))

/-- Multiple blocks sharing one heap. Shared-memory cells are indexed by block. -/
inductive GridState where
  | running : List (List ThreadState) → Heap → GridState
  | finished : List (List Outcome) → Heap → GridState
  | abort : GridState

/-- Step one block at a time. Barriers stay within a block; completion waits for all blocks. -/
inductive GridStep : GridState → GridState → Prop where
  | advance : LocalStep (.parallel first caller) heap (.parallel last caller) final →
      GridStep (.running first heap) (.running last final)
  | fault : LocalStep (.parallel threads caller) heap .abort final →
      GridStep (.running threads heap) .abort
  | finish (results : List (List Outcome)) :
      GridStep (.running (results.map (List.map ThreadState.done)) heap) (.finished results heap)

theorem GridStep.block (before after : List (List ThreadState))
    (h : Step (.running first) (.running last)) :
    GridStep (.running (before ++ first.threads :: after) first.heap)
      (.running (before ++ last.threads :: after) last.heap) := by
  cases h with
  | thread left right step => exact .advance (caller := fun _ => 0) (.parallelThread before after left right step)
  | release offers hne => exact .advance (caller := fun _ => 0) (.parallelRelease before after offers first.nonempty hne)

theorem GridStep.abort {block : Block} (before after : List (List ThreadState))
    (h : Step (.running block) .abort) :
    GridStep (.running (before ++ block.threads :: after) block.heap) .abort := by
  cases h with
  | abort left right => exact .fault (caller := fun _ => 0) (.parallelAbort before after left right)

inductive GridSteps : GridState → GridState → Prop where
  | refl : GridSteps cfg cfg
  | cons : GridStep first next → GridSteps next last → GridSteps first last

def BlockState.toGrid : BlockState → GridState
  | .running b => .running [b.threads] b.heap
  | .finished results heap => .finished [results] heap
  | .abort => .abort

theorem Step.inGrid (h : Step first last) : GridStep first.toGrid last.toGrid := by
  cases h with
  | thread before after step => exact .block [] [] (.thread before after step)
  | release offers hne => exact .block [] [] (.release offers hne)
  | abort before after => exact .abort [] [] (.abort before after)
  | finish results hne => exact .finish [results]

theorem Steps.inGrid (h : Steps first last) : GridSteps first.toGrid last.toGrid := by
  induction h with
  | refl => exact .refl
  | cons step rest ih => exact .cons step.inGrid ih

def GridState.Deadlocked (state : GridState) : Prop :=
  (∃ blocks heap, state = .running blocks heap) ∧ ¬ ∃ next, GridStep state next

def GridDiverges (initial : GridState) : Prop :=
  ∃ execution : Nat → GridState, execution 0 = initial ∧
    ∀ n, GridStep (execution n) (execution (n + 1))

end CatenaLean
