import CatenaLean.Semantics.Interleaving
import CatenaLean.Logic.Barriers

namespace CatenaLean


/-- An ownership condition, independent of local variables. -/
abbrev ResourcePredicate := Resource → Prop

/-- Assertions see local variables and owned resources, never the concrete heap. -/
abbrev Assertion := State → Resource → Prop
abbrev ReturnAssertion := List Value → Resource → Prop

def Entails (P Q : Assertion) : Prop := ∀ s r, P s r → Q s r

/-- Lift ownership into an assertion about a program state. -/
def Assertion.owns (P : ResourcePredicate) : Assertion := fun _ r => P r

def emp : ResourcePredicate := fun r => r = Resource.empty

def pure (P : State → Prop) : Assertion := fun s _ => P s

def and (P Q : Assertion) : Assertion := fun s r => P s r ∧ Q s r

def existsQ (P : α → Assertion) : Assertion := fun s r => ∃ x, P x s r

def star (scale : PermissionScale) (P Q : Assertion) : Assertion :=
  fun s r => ∃ left right, Resource.Join scale left right r ∧ P s left ∧ Q s right

def pointsTo (address : Address) (byte : BitVec 8) (share : Nat) : ResourcePredicate :=
  fun r => r = ⟨OwnedMemory.singleton address byte share, 0,
    TokenMap.empty, TokenMap.empty⟩

def credit (n : Nat) : ResourcePredicate :=
  fun r => r = ⟨OwnedMemory.empty, n, TokenMap.empty, TokenMap.empty⟩

def phase (thread : ThreadKey) (label : Nat) : ResourcePredicate :=
  fun r => r = ⟨OwnedMemory.empty, 0, TokenMap.singleton thread label, TokenMap.empty⟩

def sync (thread : ThreadKey) (protocol : Protocol) : ResourcePredicate :=
  fun r => r = ⟨OwnedMemory.empty, 0, TokenMap.empty, TokenMap.singleton thread protocol⟩

def memory (P : OwnedMemory → Prop) : ResourcePredicate :=
  fun r => r.MemoryOnly ∧ P r.memory

def TokenFree (P : Assertion) : Prop := ∀ s r, P s r → r.TokenFree

def MemoryOnly (P : Assertion) : Prop := ∀ s r, P s r → r.MemoryOnly

/-- Semantic free-variable condition for a frame. -/
def Stable (variables : List Var) (P : Assertion) : Prop :=
  ∀ s s' r, (∀ x, x ∉ variables → s x = s' x) → P s r → P s' r

def subst (ctx : Option ThreadContext) (Q : Assertion) (x : Var) (a : AExpr) : Assertion :=
  fun s r => ∃ value, a.eval s ctx = some value ∧ Q (s.update x value) r

/-- Standalone sequential satisfaction has no thread tokens. -/
def Satisfies (scale : PermissionScale) (P : Assertion) (s : State) (heap : Heap) : Prop :=
  ∃ r, r.Valid scale ∧ r.TokenFree ∧ r.memory.Realizes heap ∧ P s r

theorem star_comm : star scale P Q s r ↔ star scale Q P s r := by
  constructor <;> rintro ⟨a, b, join, ha, hb⟩
  · exact ⟨b, a, Resource.join_comm join, hb, ha⟩
  · exact ⟨b, a, Resource.join_comm join, hb, ha⟩

theorem star_assoc : star scale (star scale P Q) R s r ↔
    star scale P (star scale Q R) s r := by
  constructor
  · rintro ⟨ab, c, total, ⟨a, b, left, ha, hb⟩, hc⟩
    obtain ⟨bc, right, reassoc⟩ := Resource.join_assoc left total
    exact ⟨a, bc, reassoc, ha, b, c, right, hb, hc⟩
  · rintro ⟨a, bc, total, ha, b, c, right, hb, hc⟩
    obtain ⟨ba, left, reassoc⟩ := Resource.join_assoc
      (Resource.join_comm right) (Resource.join_comm total)
    exact ⟨ba, c, Resource.join_comm reassoc,
      ⟨a, b, Resource.join_comm left, ha, hb⟩, hc⟩

theorem star_emp (valid : r.Valid scale) : star scale P (Assertion.owns emp) s r ↔ P s r := by
  constructor
  · rintro ⟨a, b, join, ha, rfl⟩
    have eq := Resource.join_unique join (Resource.join_empty join.leftValid)
    simpa [eq] using ha
  · intro h
    exact ⟨r, Resource.empty, Resource.join_empty valid, h, rfl⟩

theorem star_mono (left : Entails P P') (right : Entails Q Q') :
    Entails (star scale P Q) (star scale P' Q') := by
  rintro s r ⟨a, b, join, ha, hb⟩
  exact ⟨a, b, join, left s a ha, right s b hb⟩

theorem credit_tokenFree : TokenFree (Assertion.owns (credit n)) := by
  rintro s r rfl
  exact ⟨rfl, rfl⟩

theorem pointsTo_memoryOnly : MemoryOnly (Assertion.owns (pointsTo address byte share)) := by
  rintro s r rfl
  exact ⟨⟨rfl, rfl⟩, rfl⟩

theorem memory_memoryOnly : MemoryOnly (Assertion.owns (memory P)) := fun _ _ h => h.1

theorem credit_valid (scale : PermissionScale) (n : Nat) :
    (Resource.mk OwnedMemory.empty n TokenMap.empty TokenMap.empty).Valid scale :=
  { Resource.empty_valid scale with memory := OwnedMemory.empty_valid scale }

theorem credit_split (scale : PermissionScale) :
    credit (n + m) r ↔ star scale (Assertion.owns (credit n)) (Assertion.owns (credit m)) s r := by
  constructor
  · intro h
    subst r
    refine ⟨⟨OwnedMemory.empty, n, TokenMap.empty, TokenMap.empty⟩,
      ⟨OwnedMemory.empty, m, TokenMap.empty, TokenMap.empty⟩, ?_, rfl, rfl⟩
    exact ⟨credit_valid scale n, credit_valid scale m, credit_valid scale (n+m),
      OwnedMemory.join_empty (OwnedMemory.empty_valid scale), rfl,
      TokenMap.join_empty _, TokenMap.join_empty _⟩
  · rintro ⟨a, b, join, rfl, rfl⟩
    have hm := OwnedMemory.join_unique join.memory
      (OwnedMemory.join_empty (OwnedMemory.empty_valid scale))
    have hp := join.phases.2
    have hs := join.sync.2
    have hk := join.credits
    change r.phases = TokenMap.empty at hp
    change r.sync = TokenMap.empty at hs
    change r.credits = n + m at hk
    change r = _
    cases r
    simp_all

theorem pointsTo_split (ha : 0 < a) (hb : 0 < b) (bound : a + b ≤ scale.denominator) :
    pointsTo address byte (a + b) r ↔
      star scale (Assertion.owns (pointsTo address byte a)) (Assertion.owns (pointsTo address byte b)) s r := by
  let left : Resource := ⟨OwnedMemory.singleton address byte a, 0, TokenMap.empty, TokenMap.empty⟩
  let right : Resource := ⟨OwnedMemory.singleton address byte b, 0, TokenMap.empty, TokenMap.empty⟩
  let total : Resource := ⟨OwnedMemory.singleton address byte (a+b), 0, TokenMap.empty, TokenMap.empty⟩
  have valid : ∀ n, 0 < n → n ≤ scale.denominator →
      (Resource.mk (OwnedMemory.singleton address byte n) 0 TokenMap.empty TokenMap.empty).Valid scale := by
    intro n positive bound
    exact ⟨OwnedMemory.singleton_valid ⟨positive, bound⟩,
      TokenMap.empty_finite, TokenMap.empty_finite, TokenMap.empty_uniform, TokenMap.empty_uniform⟩
  have joined : Resource.Join scale left right total :=
    ⟨valid a ha (by omega), valid b hb (by omega), valid (a+b) (by omega) bound,
      OwnedMemory.split_singleton ha hb bound, rfl, TokenMap.join_empty _, TokenMap.join_empty _⟩
  constructor
  · intro h
    subst r
    exact ⟨left, right, joined, rfl, rfl⟩
  · rintro ⟨l, r, join, rfl, rfl⟩
    exact Resource.join_unique join joined

/-- Removing the credit required by a loop preserves memory and protocol tokens. -/
theorem consume_credit (h : star scale (Assertion.owns (credit 1)) P s r) :
    ∃ rest, rest.Valid scale ∧ P s rest ∧
      r.memory = rest.memory ∧ r.phases = rest.phases ∧ r.sync = rest.sync ∧
      r.credits = rest.credits + 1 := by
  obtain ⟨budget, rest, joined, rfl, post⟩ := h
  have hm := OwnedMemory.join_unique joined.memory
    (OwnedMemory.join_comm (OwnedMemory.join_empty joined.rightValid.memory))
  have hp := joined.phases.2
  have hs := joined.sync.2
  refine ⟨rest, joined.rightValid, post, hm, ?_, ?_, ?_⟩
  · change r.phases = TokenMap.union TokenMap.empty rest.phases at hp
    exact hp
  · change r.sync = TokenMap.union TokenMap.empty rest.sync at hs
    exact hs
  · have hc := joined.credits
    dsimp at hc
    omega

/-- Every execution path makes progress and eventually returns successfully. -/
inductive Total (post : Outcome → Heap → Prop) : ThreadState → Heap → Prop where
  | done : post result heap → Total post (.done result) heap
  | step : (∃ next final, LocalStep state heap next final) →
      (∀ next final, LocalStep state heap next final → Total post next final) →
      Total post state heap

/-- Returned resources still join with the original frame. Only loops spend credits. -/
def Post (scale : PermissionScale) (frame : Resource) (budget : Nat)
    (Q : Assertion) (R : ReturnAssertion) (result : Outcome) (heap : Heap) : Prop :=
  ∃ owned total, Resource.Join scale owned frame total ∧ total.memory.Realizes heap ∧
    owned.credits ≤ budget ∧
    match result with
    | .normal s => Q s owned
    | .returned values => R values owned

def Valid (scale : PermissionScale) (fs : Functions) (env : MemoryEnv)
    (ctx : Option ThreadContext) (P : Assertion) (c : Stmt)
    (Q : Assertion) (R : ReturnAssertion) : Prop :=
  ∀ s owned frame total heap, Resource.Join scale owned frame total →
    total.memory.Realizes heap → P s owned →
    Total (Post scale frame owned.credits Q R) (.run fs c s env ctx) heap

/-- The callee starts with its ABI inputs and the ownership required by its contract. -/
def Function.entryAssertion (f : Function) (inputs : InputValues f.signature) : Assertion :=
  fun s r => s = f.initial inputs.toList ∧ f.contract.pre inputs r

def Function.returnAssertion (f : Function) (inputs : InputValues f.signature) : ReturnAssertion :=
  fun values r => ∃ outputs : OutputValues f.signature,
    outputs.toList = values ∧ f.contract.post inputs outputs r

def FunctionValid (scale : PermissionScale) (f : Function) (prior : Functions) : Prop :=
  ∀ inputs : InputValues f.signature,
    ∀ owned frame total heap, Resource.Join scale owned frame total →
      total.memory.Realizes heap → f.contract.pre inputs owned →
      Total (Post scale frame owned.credits (fun _ _ => False) (f.returnAssertion inputs))
        (.invoke f prior inputs.toList) heap

def FunctionsValid (scale : PermissionScale) (fs : Functions) : Prop :=
  ∀ name f prior, Functions.resolve fs name = some (f, prior) → FunctionValid scale f prior

/-- Obligations for the abstract, heap-preserving runtime semantics. -/
def ExternalContractValid (f : Function) : Prop :=
  ∀ (inputs : InputValues f.signature) r, f.contract.pre inputs r →
    ¬ f.behavior.fault inputs ∧
    (∃ outputs : OutputValues f.signature, f.behavior.pre inputs ∧ f.behavior.post inputs outputs) ∧
    (∀ outputs, f.behavior.pre inputs → f.behavior.post inputs outputs →
      f.contract.post inputs outputs r)

end CatenaLean
