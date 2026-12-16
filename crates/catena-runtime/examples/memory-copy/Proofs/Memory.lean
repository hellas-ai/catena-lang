import Program
import CatenaLean.Certification
import CatenaLean.Logic.Access
import CatenaLean.Stdlib.TiledMatmul.Proofs.Launch

/-! Resource construction, per-thread copy, and launch proofs using the existing
CatenaLean memory model. -/
namespace CatenaLean.RuntimeExamples.Copy
set_option linter.unusedSimpArgs false
abbrev scale := Stdlib.TiledMatmul.scale
open CatenaLean.Certification
open CatenaLean.Stdlib.TiledMatmul (gridKeys gridKeys_nodup gridKeys_member
  familyResource familyResource_valid familyResource_sum initial_blocks)

def cells (a b : MemRef) (n : Nat) : List Address :=
  Mem.cells ⟨a, n⟩ ++ Mem.cells ⟨b, n⟩

def resource (a b : MemRef) (n : Nat) (bytes : Address → BitVec 8) : Resource :=
  Resource.empty.allocate scale (cells a b n) bytes

theorem resource_valid : (resource a b n bytes).Valid scale :=
  Resource.allocate_valid (Resource.empty_valid _)

theorem resource_free : (resource a b n bytes).TokenFree := ⟨rfl, rfl⟩

theorem cell_member (h : i < n) : address a i ∈ cells a b n := by
  apply List.mem_append_left
  exact List.mem_map.mpr ⟨i, List.mem_range.mpr h, rfl⟩

theorem cell_member_right (h : i < n) : address b i ∈ cells a b n := by
  apply List.mem_append_right
  exact List.mem_map.mpr ⟨i, List.mem_range.mpr h, rfl⟩

theorem resource_lookup (h : p ∈ cells a b n) :
    (resource a b n bytes).memory p = some ⟨bytes p, scale.denominator⟩ := by
  simp [resource, Resource.allocate, h, scale]

def owner (p : Address) : ThreadKey := ⟨p.index.toNat, 0⟩

def shares (source : OwnedMemory) (key : ThreadKey) (p : Address) : Nat :=
  if key = owner p then OwnedCell.amount (source p) else 0

theorem sum_select [DecidableEq α] (xs : List α) (distinct : xs.Nodup)
    (x : α) (v : Nat) :
    (xs.map (fun k => if k = x then v else 0)).sum = if x ∈ xs then v else 0 := by
  induction xs with
  | nil => simp
  | cons k ks ih =>
    have hd := List.nodup_cons.mp distinct
    rw [List.map_cons, List.sum_cons, ih hd.2]
    by_cases eq : k = x
    · subst k; simp [hd.1]
    · simp [eq, Ne.symm eq]

theorem partition (source : OwnedMemory) (valid : source.Valid scale)
    (support : ∀ p c, source p = some c → owner p ∈ gridKeys ⟨n, 1⟩) :
    OwnedMemory.Sum scale
      ((gridKeys ⟨n, 1⟩).map fun key => source.withShares (shares source key)) source := by
  have h := OwnedMemory.sum_withShares
    ((gridKeys ⟨n, 1⟩).map (shares source)) valid.2 (by
      intro p
      simp only [List.map_map, Function.comp_def, shares]
      rw [sum_select _ gridKeys_nodup]
      cases found : source p with
      | none => simp [OwnedCell.amount]
      | some c => simp [support p c found])
  simpa only [List.map_map, Function.comp_def] using h

theorem resource_support (bound : n < 2^64) :
    ∀ p c, (resource a b n bytes).memory p = some c → owner p ∈ gridKeys ⟨n, 1⟩ := by
  intro p c found
  have member : p ∈ cells a b n := by
    by_cases h : p ∈ cells a b n
    · exact h
    · simp [resource, Resource.allocate, h, Resource.empty, OwnedMemory.empty] at found
  simp only [cells, Mem.cells, List.mem_append, List.mem_map, List.mem_range] at member
  rcases member with ⟨i, hi, rfl⟩ | ⟨i, hi, rfl⟩ <;>
    apply gridKeys_member.mpr <;>
    simp [owner, address, BitVec.toNat_ofNat, Nat.mod_eq_of_lt (Nat.lt_trans hi bound), hi]

def copied (a b : MemRef) (bytes : Address → BitVec 8) (p : Address) : BitVec 8 :=
  if p.memory = b then bytes (address a p.index.toNat) else bytes p

def kernel : Stmt :=
  .seq (.read "byte" ⟨"src", .thread .threadId⟩)
       (.write ⟨"dst", .thread .threadId⟩ (.var "byte"))

theorem selected (source : OwnedMemory) (valid : source.Valid scale)
    (key : ThreadKey) (p : Address) :
    source.withShares (shares source key) p = if key = owner p then source p else none := by
  by_cases same : key = owner p
  · cases h : source p with
    | none => simp [OwnedMemory.withShares, shares, same, h, OwnedCell.amount]
    | some c =>
      have pos := (valid.2 p c h).1
      simp [OwnedMemory.withShares, shares, same, h, OwnedCell.amount, Nat.ne_of_gt pos]
  · simp [OwnedMemory.withShares, shares, same]

def part (a b : MemRef) (n : Nat) (bytes : Address → BitVec 8) (key : ThreadKey) : Resource :=
  familyResource [key] ((resource a b n bytes).memory.withShares
    (shares (resource a b n bytes).memory key)) 0 []

theorem part_valid (key : ThreadKey) (member : key ∈ gridKeys ⟨n, 1⟩)
    (bound : n < 2^64) : (part a b n bytes key).Valid scale := by
  have sum := familyResource_sum gridKeys_nodup
    (partition (resource a b n bytes).memory resource_valid.memory (resource_support bound))
    resource_valid.memory (credits := 0) (protocol := [])
  exact sum.valid_members _ (List.mem_map.mpr ⟨key, member, rfl⟩)

theorem part_cell (bound : n < 2^64) (hi : i < n) :
    (part a b n bytes ⟨i, 0⟩).memory (address a i) = some ⟨bytes (address a i), scale.denominator⟩ ∧
    (part a b n bytes ⟨i, 0⟩).memory (address b i) = some ⟨bytes (address b i), scale.denominator⟩ := by
  have small : i < 2^64 := Nat.lt_trans hi bound
  constructor <;> change (resource a b n bytes).memory.withShares _ _ = _ <;>
    rw [selected _ resource_valid.memory] <;>
    simp [owner, address, Nat.mod_eq_of_lt small]
  · exact resource_lookup (cell_member hi)
  · exact resource_lookup (cell_member_right hi)

theorem part_write (distinct : a ≠ b) (bound : n < 2^64) (hi : i < n) :
    ((part a b n bytes ⟨i, 0⟩).write (address b i) (bytes (address a i)) scale).memory =
      (part a b n (copied a b bytes) ⟨i, 0⟩).memory := by
  funext p
  change (if p = address b i then some ⟨bytes (address a i), scale.denominator⟩ else
    (resource a b n bytes).memory.withShares _ p) =
      (resource a b n (copied a b bytes)).memory.withShares _ p
  rw [selected _ resource_valid.memory, selected _ resource_valid.memory]
  by_cases eq : p = address b i
  · subst p
    have hk : ThreadKey.mk i 0 = owner (address b i) := by
      simp [owner, address, Nat.mod_eq_of_lt (Nat.lt_trans hi bound)]
    simp only [hk, ↓reduceIte]
    rw [resource_lookup (cell_member_right hi)]
    simp [copied, address, Nat.mod_eq_of_lt (Nat.lt_trans hi bound)]
  · simp only [eq, ↓reduceIte]
    by_cases key : ThreadKey.mk i 0 = owner p
    · simp only [key, ↓reduceIte]
      by_cases member : p ∈ cells a b n
      · rw [resource_lookup member, resource_lookup member]
        congr 2
        have index : p.index.toNat = i := (congrArg ThreadKey.block key).symm
        have notDest : p.memory ≠ b := by
          intro dest
          simp only [cells, Mem.cells, List.mem_append, List.mem_map, List.mem_range] at member
          rcases member with ⟨j, hj, rfl⟩ | ⟨j, hj, rfl⟩
          · exact distinct dest
          · apply eq
            have jEq : j = i := by simpa [Nat.mod_eq_of_lt (Nat.lt_trans hj bound)] using index
            subst j
            rfl
        simp [copied, notDest]
      · simp [resource, Resource.allocate, member, Resource.empty, OwnedMemory.empty]
    · simp [key]

def finished (a b : MemRef) (n : Nat) (bytes : Address → BitVec 8)
    (key : ThreadKey) (_ : State) (r : Resource) : Prop :=
  r.memory = (part a b n (copied a b bytes) key).memory ∧ r.sync key = some []

theorem kernel_derives (distinct : a ≠ b) (bound : n < 2^64)
    (block : Fin n) (tid : Fin 1)
    (src : env "src" = some (.global, a)) (dst : env "dst" = some (.global, b))
    (caller : State) :
    Derives scale (fun _ => False) ⟨block.val, tid.val⟩ fs env
      (some ⟨⟨n, 1⟩, ⟨block, tid⟩⟩)
      (fun s r => s = caller ∧ r = part a b n bytes ⟨block.val, tid.val⟩)
      kernel (finished a b n bytes ⟨block.val, tid.val⟩) (fun _ _ => False) := by
  have tidZero : tid.val = 0 := by omega
  have valid := part_valid (a := a) (b := b) (bytes := bytes)
    ⟨block.val, tid.val⟩ (gridKeys_member.mpr ⟨block.isLt, tid.isLt⟩) bound
  have pair := part_cell (a := a) (b := b) (bytes := bytes) bound block.isLt
  have sourceEval : (Location.mk "src" (.thread .threadId)).eval env caller
      (some ⟨⟨n, 1⟩, ⟨block, tid⟩⟩) = some (address a block.val) := by
    simp [Location.eval, AExpr.eval, src, ThreadContext.get, Thread.threadId, tidZero, address]
  have destEval : (Location.mk "dst" (.thread .threadId)).eval env
      (caller.update "byte" (.u8 (bytes (address a block.val))))
      (some ⟨⟨n, 1⟩, ⟨block, tid⟩⟩) = some (address b block.val) := by
    simp [Location.eval, AExpr.eval, dst, ThreadContext.get, Thread.threadId, tidZero, address]
  have readProof := Derives.read_owned (x := "byte") (fs := fs)
    (table := fun _ => False) (thread := ⟨block.val, tid.val⟩) (R := fun _ _ => False) valid
    (by simpa [tidZero] using pair.1) sourceEval
  apply Derives.seq readProof
  apply Derives.consequence (fun _ _ h => h)
    (Derives.write_owned (value := .var "byte") (byte := bytes (address a block.val)) valid (by simpa [tidZero] using pair.2) destEval
      (by simp [AExpr.eval, State.update]))
  · rintro s r ⟨rfl, rfl⟩
    constructor
    · simpa [tidZero] using part_write (bytes := bytes) distinct bound block.isLt
    · simp [Resource.write, part, familyResource,
        CatenaLean.Stdlib.TiledMatmul.familyTokens]
  · intro _ _ h; exact h

theorem launch_certificate (distinct : a ≠ b) (bound : n < 2^64)
    (src : env "src" = some (.global, a)) (dst : env "dst" = some (.global, b))
    (caller : State) (bytes : Address → BitVec 8) :
    Nonempty (KernelCertificate scale fs env ⟨n, 1⟩ kernel caller (resource a b n bytes)
      (fun s r => s = caller ∧ r.memory = (resource a b n (copied a b bytes)).memory ∧ r.TokenFree)) := by
  let make (block : Fin n) (tid : Fin 1) : Participant scale (fun _ => False)
      (finished a b n bytes) (fun _ _ _ => False) kernel.loopBound := {
    key := ⟨block.val, tid.val⟩
    state := .run fs kernel caller env (some ⟨⟨n, 1⟩, ⟨block, tid⟩⟩)
    owned := part a b n bytes ⟨block.val, tid.val⟩
    proof := ThreadProof.run (by constructor <;> trivial)
      (kernel_derives distinct bound block tid src dst caller) ⟨rfl, rfl⟩
    bounded := Nat.le_refl _
    tokens := by
      intro other different
      have different' : other ≠ ⟨block.val, 0⟩ := by simpa using different
      simp [part, familyResource, Stdlib.TiledMatmul.familyTokens, different'] }
  have sum := familyResource_sum gridKeys_nodup
    (partition (resource a b n bytes).memory resource_valid.memory (resource_support bound))
    resource_valid.memory (credits := 0) (protocol := [])
  have flatSum : Resource.Sum scale
      ((List.finRange n).flatMap fun b => (List.finRange 1).map fun t => (make b t).owned)
      (familyResource (gridKeys ⟨n, 1⟩) (resource a b n bytes).memory 0 []) := by
    simpa [gridKeys, List.map_flatMap, List.map_map, Function.comp_def, make, part] using sum
  obtain ⟨blocks, layout, states, summed⟩ :=
    initial_blocks (grid := ⟨n, 1⟩) make (fun _ _ => rfl) _ flatSum
  refine ⟨{
    table := fun _ => False
    tableValid := by
      intro block label rows incoming frames ownedTotal total impossible
      exact False.elim (impossible ⟨0, by change 0 < 1; decide⟩).1
    normal := finished a b n bytes
    returned := fun _ _ _ => False
    bound := kernel.loopBound
    initial := blocks
    layout := layout
    states := by simpa [Grid.threads, make] using states
    privateOwned := _
    summed := summed
    ownership := rfl
    normalExit := fun _ _ _ h => h.2
    returnExit := fun _ _ _ h => h.elim
    collect := ?_ }⟩
  intro blocks total layout summed done
  let ps := blocks.flatMap BlockWitness.participants
  have posts : ∀ p ∈ ps, (finished a b n bytes p.key) caller p.owned := by
    intro p member
    obtain ⟨block, hb, hp⟩ := List.mem_flatMap.mp member
    have doneBlock : ∃ outcomes : List Outcome, block.states = outcomes.map ThreadState.done := by
      obtain ⟨outcomes, eq⟩ := done
      have hm : block.states ∈ blocks.map BlockWitness.states := List.mem_map.mpr ⟨block, hb, rfl⟩
      rw [eq] at hm
      obtain ⟨os, _, h⟩ := List.mem_map.mp hm
      exact ⟨os, h.symm⟩
    obtain ⟨result, _, post⟩ := block.exits doneBlock hp
    cases result with
    | normal s => exact post
    | returned vs => exact post.elim
  have keys : ps.map Participant.key = gridKeys ⟨n, 1⟩ := by
    simp only [ps, List.map_flatMap]
    have eq : (blocks.map BlockWitness.index).flatMap (fun b =>
        (List.finRange 1).map fun t => ThreadKey.mk b.val t.val) = gridKeys ⟨n, 1⟩ := by
      rw [layout]; rfl
    rw [← eq, List.flatMap_map]
    apply congrArg (fun f => blocks.flatMap f)
    funext block
    exact block.layout
  have memorySum := (summed.expand (fun block _ => block.summed)).memory
  have mapEq : ps.map (fun p => p.owned.memory) =
      (gridKeys ⟨n, 1⟩).map (fun key => (part a b n (copied a b bytes) key).memory) := by
    rw [← keys, List.map_map]
    exact List.map_congr_left (fun p hp => (posts p hp).1)
  have finalSum := partition (resource a b n (copied a b bytes)).memory
    resource_valid.memory (resource_support bound)
  refine ⟨rfl, ?_, Resource.eraseTokens_free _⟩
  change total.memory = _
  apply OwnedMemory.Sum.unique _ finalSum
  have ms : OwnedMemory.Sum scale (ps.map (fun p => p.owned.memory)) total.memory := by
    simpa only [ps, List.map_flatMap, List.map_map, Function.comp_def] using memorySum
  rw [mapEq] at ms
  exact ms

/-- The existing grid primitive carries no memory effects; frame all ABI resources. -/
theorem make_grid (n : BitVec 64) (positive : 0 < n.toNat)
    (value : state "n" = .u64 n) (valid : owned.Valid scale) :
    HostDerives scale Stdlib.functions env
      (fun s r => s = state ∧ r = owned)
      (.call ["g"] "grid.make" [.var "n", .lit (.u64 1)])
      (fun s r => s = state.update "g" (.grid ⟨n.toNat, 1⟩) ∧ r = owned) R := by
  let inputs : InputValues Stdlib.makeGrid.signature := .cons n (.cons 1 .nil)
  have bounded : (Grid.mk n.toNat 1).Bounded := by
    simp [Grid.Bounded, Grid.valid, positive, n.isLt]
  have call : Derives scale (fun _ => False) ⟨0, 0⟩ Stdlib.functions env none
      (fun s r => s = state ∧ r = Resource.empty)
      (.call ["g"] "grid.make" [.var "n", .lit (.u64 1)])
      (fun s r => s = state.update "g" (.grid ⟨n.toNat, 1⟩) ∧ r = Resource.empty)
      (fun _ _ => False) := by
    apply Derives.pre (Derives.call (f := Stdlib.makeGrid) (prior := Stdlib.functions.tail) rfl)
    rintro s r ⟨rfl, rfl⟩
    refine ⟨inputs, ?_, ?_, ?_⟩
    · simp [inputs, evalArgs, AExpr.eval, value, Values.toList, Value.ofTyped, Value.localValue]
    · exact ⟨bounded, rfl⟩
    · intro outputs r post
      cases outputs with | cons g rest =>
        cases rest
        have eq : g = ⟨n.toNat, 1⟩ := by
          have h := post.1
          change g.blockCount = n.toNat ∧ g.threadsPerBlock = 1 ∧ _ at h
          cases g
          simp_all
        subst g
        exact ⟨rfl, post.2⟩
  have framed := Derives.frame (c := .call ["g"] "grid.make" [.var "n", .lit (.u64 1)])
    (F := fun _ r => r = owned) (fun _ _ _ _ h => h) (Or.inl trivial) call
  apply HostDerives.sequential (c := .call ["g"] "grid.make" [.var "n", .lit (.u64 1)]) trivial
  apply Derives.consequence ?_ framed ?_ ?_
  · rintro s r ⟨rfl, rfl⟩
    exact ⟨_, _, Resource.join_comm (Resource.join_empty valid), ⟨rfl, rfl⟩, rfl⟩
  · rintro s r ⟨a, b, join, ⟨eq, rfl⟩, rfl⟩
    exact ⟨eq, Resource.join_unique join (Resource.join_comm (Resource.join_empty valid))⟩
  · rintro _ _ ⟨_, _, _, impossible, _⟩; exact impossible.elim

end CatenaLean.RuntimeExamples.Copy
