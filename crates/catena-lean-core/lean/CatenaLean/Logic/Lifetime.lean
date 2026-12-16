import CatenaLean.Logic.RaceFreedom
import CatenaLean.Stdlib.Program
import CatenaLean.Stdlib.Proofs.Contracts

namespace CatenaLean.Lifetime

/-- Lifetime ownership includes empty allocations, independently of byte shares. -/
structure State where
  store : CatenaLean.State
  memories : MemoryEnv
  live : List Mem

def State.allocate (s : State) (name : Var) (m : Mem) : State :=
  ⟨s.store.update name (.mem m), s.memories.bind ⟨name⟩ (.global, m.memory), m :: s.live⟩

def State.free (s : State) (m : Mem) : State :=
  { s with live := s.live.filter (· != m) }

def outputMemories (values : List Value) : List Mem :=
  values.filterMap fun v => match v with | .mem m => some m | _ => none

def unreturned (live : List Mem) (values : List Value) : List Address :=
  (live.filter (fun m => m ∉ outputMemories values)).flatMap Mem.cells

def Outputs (live : List Mem) (values : List Value) : Prop :=
  (∀ m ∈ outputMemories values, m ∈ live) ∧
    ((outputMemories values).map Mem.memory).Nodup

def Full (scale : PermissionScale) (r : Resource) (m : Mem) : Prop :=
  ∀ a ∈ m.cells, ∃ byte, r.memory a = some ⟨byte, scale.denominator⟩

/-- Safety of successful host operations. Environmental failures (allocation,
device execution, cleanup) terminate the process in native execution. They do not
produce successful program outputs. Ordinary commands retain their total semantics. -/
def Safe (post : List Value → Heap → Prop) : Stmt → State → Heap → Prop
  | .seq body next, s, heap =>
      RaceFree (.run Stdlib.functions body s.store s.memories none) heap ∧
      Total (fun result final => match result with
        | .normal store => Safe post next { s with store } final
        | .returned _ => False)
        (.run Stdlib.functions body s.store s.memories none) heap
  | .memAlloc name bytes next, s, heap =>
      ∃ n : BitVec 64, bytes.eval s.store = some (.u64 n) ∧
        ∀ m : Mem, m.byteLength = n.toNat → m.memory ∉ s.live.map Mem.memory →
          (∀ a ∈ m.cells, a ∉ heap.domain) →
          Safe post next (s.allocate name m) (heap.allocate m.cells (fun _ => 0))
  | .memFree name next, s, heap =>
      ∃ m, s.store name = .mem m ∧ m ∈ s.live ∧
        Safe post next (s.free m) (heap.release m.cells)
  | .ifThenElse condition yes no, s, heap =>
      ∃ b, condition.eval s.store = some b ∧
        (if b then Safe post yes s heap else Safe post no s heap)
  | .ret expressions, s, heap =>
      ∃ values, evalArgs s.store expressions = some values ∧ Outputs s.live values ∧
        post values (heap.release (unreturned s.live values))
  | _, _, _ => False

/-- Lifetime derivations retain the existing command Hoare logic. Allocation creates
full byte resources; free and return cleanup require them back in full. -/
inductive Derives (scale : PermissionScale) (post : List Value → Resource → Prop) :
    Stmt → State → Resource → Prop where
  | seq
      (proof : CommandDerives scale Stdlib.functions s.memories none
        (fun store r => store = s.store ∧ r = owned) body Q (fun _ _ => False))
      (next : ∀ store r, Q store r → Derives scale post code { s with store } r) :
      Derives scale post (.seq body code) s owned
  | memAlloc (evaluated : bytes.eval s.store = some (.u64 n))
      (next : ∀ m : Mem, m.byteLength = n.toNat → m.memory ∉ s.live.map Mem.memory →
        (∀ a ∈ m.cells, owned.memory a = none) →
        Derives scale post code (s.allocate name m)
          (owned.allocate scale m.cells (fun _ => 0))) :
      Derives scale post (.memAlloc name bytes code) s owned
  | memFree (lookup : s.store name = .mem m) (live : m ∈ s.live)
      (full : Full scale owned m)
      (next : Derives scale post code (s.free m) (owned.dispose m.cells)) :
      Derives scale post (.memFree name code) s owned
  | ifThenElse (evaluated : condition.eval s.store = some b)
      (next : Derives scale post (if b then yes else no) s owned) :
      Derives scale post (.ifThenElse condition yes no) s owned
  | ret (evaluated : evalArgs s.store expressions = some values)
      (outputs : Outputs s.live values) (full : ∀ m ∈ s.live, Full scale owned m)
      (tokens : owned.TokenFree)
      (finish : post values (owned.dispose (unreturned s.live values))) :
      Derives scale post (.ret expressions) s owned

private theorem absent_of_realizes {r : Resource} {heap : Heap} {cells : List Address} (concrete : r.memory.Realizes heap)
    (outside : ∀ a ∈ cells, a ∉ heap.domain) : ∀ a ∈ cells, r.memory a = none := by
  intro a member
  have h := concrete a
  simp only [Heap.read, outside a member, ↓reduceIte] at h
  cases found : r.memory a with
  | none => rfl
  | some cell => simp [found] at h

theorem Derives.sound (proof : Derives scale post code s owned)
    (valid : owned.Valid scale) (concrete : owned.memory.Realizes heap) :
    Safe (fun values heap => ∃ r, r.Valid scale ∧ r.memory.Realizes heap ∧ post values r) code s heap := by
  induction proof generalizing heap with
  | seq proof next ih =>
    refine ⟨proof.race_free Stdlib.functions_external Stdlib.environment_valid _ _ _ _ _
      (Resource.join_empty valid) concrete ⟨rfl, rfl⟩, ?_⟩
    apply (proof.sound (Stdlib.environment_valid (scale := scale)) _ _ _ _ _
      (Resource.join_empty valid) concrete ⟨rfl, rfl⟩).mono
    rintro result final ⟨r, total, joined, realizes, _, held⟩
    have same := Resource.join_unique joined (Resource.join_empty joined.leftValid)
    subst total
    cases result with
    | normal store => exact ih store r held joined.leftValid realizes
    | returned _ => exact held.elim
  | memAlloc evaluated next ih =>
    refine ⟨_, evaluated, ?_⟩
    intro m length fresh outside
    have absent := absent_of_realizes concrete outside
    exact ih m length fresh absent (Resource.allocate_valid valid)
      (Resource.allocate_realizes concrete)
  | memFree lookup live full next ih =>
    exact ⟨_, lookup, live, ih (Resource.dispose_valid valid) (Resource.dispose_realizes concrete)⟩
  | ifThenElse evaluated next ih =>
    refine ⟨_, evaluated, ?_⟩
    split <;> simp_all
  | ret evaluated outputs full tokens finish =>
    exact ⟨_, evaluated, outputs, _, Resource.dispose_valid valid,
      Resource.dispose_realizes concrete, finish⟩

/-- Bound to this exact program and ABI, with proof resources constructed from
arbitrary input contents. No producer-chosen external implementations are admitted. -/
structure Certificate (program : Stdlib.Program)
    (post : ABIArguments program.parameters → List Value → Resource → Prop) where
  scale : PermissionScale
  credits : Nat
  derivation : ∀ args : ABIArguments program.parameters, args.WellFormed →
    ∀ bytes, Derives scale (post args) program.body
      ⟨args.store, MemoryEnv.bindArgs program.parameters args.values.toList, args.memories⟩
      (args.ownedResource scale bytes credits)

theorem Certificate.sound (certificate : Certificate program post)
    (args : ABIArguments program.parameters) (valid : args.WellFormed) (bytes) :
    Safe
      (fun values heap => ∃ r, r.Valid certificate.scale ∧ r.memory.Realizes heap ∧ post args values r)
      program.body ⟨args.store, MemoryEnv.bindArgs program.parameters args.values.toList, args.memories⟩
      (args.initialState bytes).heap :=
  (certificate.derivation args valid bytes).sound args.ownedResource_valid args.ownedResource_realizes

end CatenaLean.Lifetime
