import CatenaLean.Logic.Allocation

/-! Trusted interpretation of host ABI arguments. Mem descriptors denote owned,
disjoint global allocations, not producer assertions about native pointers. A host
adapter must derive them from its allocations. No code generator is provided here. -/
namespace CatenaLean

/-- Initial local values and concrete memory for one call. Logical resources
(permission shares, credits, and tokens) are kept separately in the proof. -/
structure InitialState where
  store : State
  heap : Heap

/-- Enumerate the global byte addresses owned by this mem descriptor.
This describes existing memory; it does not allocate or read native memory. -/
def Mem.cells (mem : Mem) : List Address :=
  (List.range mem.byteLength).map fun i => ⟨.global, mem.memory, BitVec.ofNat 64 i, 0⟩

/-- Arguments for any supported parameter signature. `Values parameters` enforces
argument count and types. Scalars are included directly; buffers carry descriptors,
with their contents supplied separately to `initialState`. -/
structure ABIArguments (parameters : List Parameter) where
  values : Values parameters

/-- Extract runtime-owned memory descriptors. Scalars contribute no memory permissions. -/
def ABIArguments.memories (args : ABIArguments parameters) : List Mem :=
  args.values.toList.filterMap fun value => match value with
    | .mem b => some b
    | _ => none

/-- Bind argument values to parameter names using the language's local-value
interpretation. Other locals start at the default value, u64 zero. -/
def ABIArguments.store (args : ABIArguments parameters) : State :=
  State.bind (fun _ => 0) (parameters.map Parameter.name) args.values.toList

/-- Construct the modeled call state: argument bindings and a heap whose domain
is exactly the input mem cells. `bytes` supplies arbitrary contents on that domain;
its values outside the domain are inaccessible. No configuration check occurs here. -/
def ABIArguments.initialState (args : ABIArguments parameters)
    (bytes : Address → BitVec 8) : InitialState :=
  ⟨args.store, ⟨args.memories.flatMap Mem.cells, bytes⟩⟩

/-- Public values are bool, u8, u16, u32, u64, f32, bf16, and mem.
Grids and shared handles are internal. -/
def ABIValueValid (value : Value) : Prop := value.type.isABI = true

instance (value : Value) : Decidable (ABIValueValid value) := by
  unfold ABIValueValid; infer_instance

/-- Check distinct parameter names, distinct owned allocation identities, mem
lengths below 2^64, and public ABI value kinds. This does not check program-specific
relationships such as compatible matrix dimensions. A trusted adapter must establish
that descriptors faithfully represent owned allocations; these checks alone cannot
validate arbitrary native pointers. -/
def ABIArguments.WellFormed (args : ABIArguments parameters) : Prop :=
  (parameters.map Parameter.name).Nodup ∧
  (args.memories.map Mem.memory).Nodup ∧
  (∀ b ∈ args.memories, b.byteLength < 2^64) ∧
  ∀ value ∈ args.values.toList, ABIValueValid value

instance (args : ABIArguments parameters) : Decidable args.WellFormed :=
  inferInstanceAs (Decidable ((_ : List String).Nodup ∧ (_ : List MemRef).Nodup ∧ _ ∧
    ∀ value ∈ args.values.toList, _))

/-- Generic external-call precondition: well-formed typed arguments and exactly
the initial store and heap they describe. Contents are unrestricted: the existential
`bytes` admits every possible input contents. Program-specific configuration guards
belong in the executable body, not in this precondition. -/
def ABI.precondition (parameters : List Parameter)
    (args : ABIArguments parameters) (initial : InitialState) : Prop :=
  args.WellFormed ∧ ∃ bytes, initial = args.initialState bytes

/-- The separation-logic interpretation of owned ABI buffers. Credits are a
logical budget chosen by the proof, not data supplied by the caller. Each mem
cell receives full permission at `scale`; both token maps start empty. This is a
logical witness, not a runtime allocation. -/
def ABIArguments.ownedResource (args : ABIArguments parameters) (scale : PermissionScale)
    (bytes : Address → BitVec 8) (credits : Nat) : Resource :=
  { Resource.empty.allocate scale (args.memories.flatMap Mem.cells) bytes with
    credits := credits }

/-- The constructed resource satisfies the permission and token-map invariants. -/
theorem ABIArguments.ownedResource_valid (args : ABIArguments parameters) :
    (args.ownedResource scale bytes credits).Valid scale :=
  Resource.valid_credits (Resource.allocate_valid (Resource.empty_valid scale)) _

/-- An external call starts with no phase or synchronization tokens. -/
theorem ABIArguments.ownedResource_tokenFree (args : ABIArguments parameters) :
    (args.ownedResource scale bytes credits).TokenFree := ⟨rfl, rfl⟩

/-- The logical memory agrees with the initial heap in both domain and byte values. -/
theorem ABIArguments.ownedResource_realizes (args : ABIArguments parameters) :
    (args.ownedResource scale bytes credits).memory.Realizes (args.initialState bytes).heap := by
  intro address
  simp [ABIArguments.ownedResource, ABIArguments.initialState, Resource.allocate,
    Resource.empty, OwnedMemory.empty, Heap.read]

/-- An external call returns explicitly, giving back full ownership of every
input mem with no outstanding synchronization tokens. Mem contents and
return values are left to the program-specific postcondition; credits are internal.
Scalar arguments add no ownership obligations. At the native boundary generated
host code transfers allocations named in memory outputs to the caller and frees
the others. This logical postcondition establishes that all input resources have
been recovered before that cleanup; the program declares its output ABI types
separately. -/
def ABI.postcondition (args : ABIArguments parameters) (result : Outcome) (heap : Heap) : Prop :=
  ∃ values, result = .returned values ∧
    ∃ (scale : PermissionScale) (owned : Resource),
      owned.Valid scale ∧ owned.memory.Realizes heap ∧ owned.TokenFree ∧
      ∀ address ∈ args.memories.flatMap Mem.cells,
        ∃ byte, owned.memory address = some ⟨byte, scale.denominator⟩

/-- Returning without changing the initial heap satisfies the ABI postcondition.
Used by configuration-error branches before native ownership transfer and cleanup. This
only establishes the postcondition, not that any particular program returns. -/
theorem ABI.postcondition_initial (args : ABIArguments parameters) (bytes : Address → BitVec 8)
    (values : List Value) : postcondition args (.returned values) (args.initialState bytes).heap := by
  refine ⟨values, rfl, .unit, args.ownedResource .unit bytes 0,
    args.ownedResource_valid, args.ownedResource_realizes, args.ownedResource_tokenFree, ?_⟩
  intro address member
  exact ⟨bytes address, by simp only [ABIArguments.ownedResource, Resource.allocate, ite_eq_left member]⟩

end CatenaLean
