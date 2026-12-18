import Qwen3.Proofs.Reduction
import Qwen3.Proofs.Loops
import Qwen3.Proofs.Scalars

namespace CatenaLean.Models.Qwen3.Proofs
namespace Cooperative
open Reduction
variable {scratch : MemRef} {protocol : Protocol}

/-- Cooperative kernels retain global permissions while barriers exchange
shared permissions. Global byte values are allowed to change. -/
def Held (scale : PermissionScale) (scratch : MemRef) (key : ThreadKey)
    (label : Nat) (protocol : Protocol) (globalShares : Address → Nat) (credits : Nat) : Assertion :=
  fun s r => ∃ matrices, OwnedMemory.HasShares globalShares matrices ∧
    Own scale scratch key label protocol matrices credits s r

theorem Held.valid (h : Held scale scratch key label protocol globalShares credits s r) : r.Valid scale :=
  h.choose_spec.2.valid

theorem Held.state (h : Held scale scratch key label protocol globalShares credits s r) :
    Held scale scratch key label protocol globalShares credits s' r :=
  ⟨_, h.choose_spec.1, h.choose_spec.2.state⟩

theorem Held.credits_eq (h : Held scale scratch key label protocol globalShares credits s r) :
    r.credits = credits := h.choose_spec.2.credits_eq

theorem Held.spend (h : Held scale scratch key label protocol globalShares credits s r) :
    Held scale scratch key label protocol globalShares (credits-1) s {r with credits := r.credits-1} :=
  ⟨_, h.choose_spec.1, h.choose_spec.2.spend⟩

theorem Held.sync_eq (h : Held scale scratch key label protocol globalShares credits s r) :
    r.sync key = some protocol := h.choose_spec.2.protocol

theorem Held.footprint (h : Held scale scratch key label protocol globalShares credits s r) :
    OwnedMemory.HasShares (fun a => globalShares a + Reduction.shares scale scratch label key a) r.memory := by
  obtain ⟨matrices, globalShape, own⟩ := h
  obtain ⟨shared, sharedShape, joined⟩ := own.memory_parts
  intro a
  rw [(joined a).amount, sharedShape a, globalShape a, Nat.add_comm]

theorem barrier :
    Derives scale (table scale scratch) key Stdlib.functions env ctx
      (and (Held scale scratch key label (label::rest) globalShares credits) (pure B)) (.barrier label)
      (and (Held scale scratch key (Reduction.next label) rest globalShares credits) (pure B)) R := by
  apply Derives.pointwise
  rintro s r ⟨⟨matrices, shape, own⟩, pureB⟩
  refine Derives.consequence ?_ (Reduction.thread_barrier (rest := rest) (matrices := matrices) (credits := credits) (B := B)) ?_ (fun _ _ h => h)
  · rintro s' r' ⟨rfl, rfl⟩; exact ⟨own, pureB⟩
  · rintro s' r' ⟨own', pureB'⟩; exact ⟨⟨matrices, shape, own'⟩, pureB'⟩

theorem Held.readable (h : Held scale scratch key label protocol globalShares credits s r)
    (positive : 0 < globalShares a) : 0 < OwnedCell.amount (r.memory a) := by
  obtain ⟨matrices, shape, held⟩ := h
  exact held.global_readable (by rw [shape a]; exact positive)

theorem Held.writable (h : Held scale scratch key label protocol globalShares credits s r)
    (full : globalShares a = scale.denominator) : ∃ byte, r.memory a = some ⟨byte, scale.denominator⟩ := by
  obtain ⟨matrices, shape, held⟩ := h
  obtain ⟨old, cell⟩ := shape.writable full
  obtain ⟨sh, tail, j, _, ph, tail', j', hp, sy, frame, j'', hs, hf⟩ := held
  change ph = _ at hp
  change sy = _ at hs
  change frame = _ at hf
  subst ph; subst sy; subst frame
  have pair := (j''.memory a).comm
  dsimp only at pair
  rw [cell] at pair
  have pair' := (j'.memory a).comm
  rw [pair.full_left.2] at pair'
  have pair'' := (j.memory a).comm
  rw [pair'.full_left.2] at pair''
  exact ⟨old, pair''.full_left.2⟩

theorem Held.write (h : Held scale scratch key label protocol globalShares credits s r)
    (full : globalShares a = scale.denominator) :
    Held scale scratch key label protocol globalShares credits s (r.write a byte scale) := by
  obtain ⟨matrices, shape, held⟩ := h
  obtain ⟨old, cell⟩ := shape.writable full
  exact ⟨_, shape.write full, held.global_write cell⟩

theorem Held.store (h : Held scale scratch key label protocol globalShares credits s r)
    (full : ∀ i, i < k → globalShares (addresses i) = scale.denominator) :
    Held scale scratch key label protocol globalShares credits s (storeResource scale r addresses value k) := by
  induction k with
  | zero => exact h
  | succ k ih => exact (ih (fun i hi => full i (by omega))).write (full k (by omega))

theorem read_global {addresses : Nat → Address}
    (positive : ∀ i, i < 4 → 0 < globalShares (addresses i))
    (locations : ∀ s, Unchanged ["bits", "byte", "temp"] entry s →
      ∀ i, i < 4 → (address t index i).eval env s ctx = some (addresses i)) :
    Derives scale (table scale scratch) key Stdlib.functions env ctx
      (fun s r => s = entry ∧ Held scale scratch key label protocol globalShares credits s r)
      (read out t index)
      (fun s r => (∃ value, s out = .f32 value) ∧
        Unchanged [out, "bits", "byte", "temp"] entry s ∧
        Held scale scratch key label protocol globalShares credits s r) R := by
  apply Derives.pointwise
  rintro s r ⟨rfl, held⟩
  have load := read_footprint (table := table scale scratch) (thread := key) (out := out) (R := R)
    held.valid (show OwnedMemory.HasShares (fun a => OwnedCell.amount (r.memory a)) r.memory from fun _ => rfl)
    (fun i hi => held.readable (positive i hi)) locations
  refine Derives.consequence (fun _ _ h => h) load ?_ (fun _ _ h => h)
  rintro s' r' ⟨typed, kept, rfl⟩
  exact ⟨typed, kept, held.state⟩

theorem write_global {addresses : Nat → Address}
    (evaluates : expression.eval entry ctx = some (.f32 value))
    (writable : ∀ i, i < 4 → globalShares (addresses i) = scale.denominator)
    (locations : ∀ s, Unchanged ["bits", "byte"] entry s →
      ∀ i, i < 4 → (address t index i).eval env s ctx = some (addresses i)) :
    Derives scale (table scale scratch) key Stdlib.functions env ctx
      (fun s r => s = entry ∧ Held scale scratch key label protocol globalShares credits s r)
      (write t index expression)
      (fun s r => Unchanged ["bits", "byte"] entry s ∧
        Held scale scratch key label protocol globalShares credits s r) R := by
  apply Derives.pointwise
  rintro s r ⟨rfl, held⟩
  have store := write_float (table := table scale scratch) (thread := key) (R := R)
    held.valid evaluates (fun i hi => held.writable (writable i hi))
    (fun s' keep => locations s' (by
      intro x outside
      simp only [List.mem_cons, List.not_mem_nil, or_false, not_or] at outside
      exact keep x outside.1 outside.2))
  refine Derives.consequence (fun _ _ h => h) store ?_ (fun _ _ h => h)
  rintro s' r' ⟨rfl, rfl⟩
  refine ⟨?_, (held.store writable).state⟩
  intro x outside
  simp only [List.mem_cons, List.not_mem_nil, or_false, not_or] at outside
  exact storePrefix_unchanged outside.1 outside.2

theorem sum_word
    (binding : env "shared" = some (.shared, scratch))
    (laneEq : entry "lane" = .u64 (BitVec.ofNat 64 lane)) (laneBound : lane < 128)
    (evaluates : expression.eval entry (some ctx) = some (.f32 value)) :
    Derives scale (table scale scratch) ⟨ctx.2.blockId.val, lane⟩ Stdlib.functions env (some ctx)
      (fun s r => s = entry ∧ Held scale scratch ⟨ctx.2.blockId.val, lane⟩ 0 (Reduction.protocol ++ rest) globalShares credits s r)
      (sequence [write (tensor "shared") (v "lane") expression,
        reduceSum, read out (tensor "shared") (lit 0)])
      (fun s r => (∃ value, s out = .f32 value) ∧
        Held scale scratch ⟨ctx.2.blockId.val, lane⟩ 2 rest globalShares credits s r ∧
        Unchanged (out :: Reduction.locals) entry s) R := by
  apply Derives.pointwise
  rintro s r ⟨rfl, matrices, shape, held⟩
  refine Derives.consequence ?_ (Reduction.sum_word (rest := rest) (matrices := matrices)
    (credits := credits) binding laneEq laneBound evaluates) ?_ (fun _ _ h => h)
  · rintro s' r' ⟨rfl, rfl⟩; exact ⟨rfl, held⟩
  · rintro s' r' ⟨typed, own, keep⟩; exact ⟨typed, ⟨matrices, shape, own⟩, keep⟩

theorem sum_word_then
    (binding : env "shared" = some (.shared, scratch))
    (laneEq : entry "lane" = .u64 (BitVec.ofNat 64 lane)) (laneBound : lane < 128)
    (evaluates : expression.eval entry (some ctx) = some (.f32 value))
    (continuation : Derives scale (table scale scratch) ⟨ctx.2.blockId.val, lane⟩ Stdlib.functions env (some ctx)
      (fun s r => (∃ value, s out = .f32 value) ∧
        Held scale scratch ⟨ctx.2.blockId.val, lane⟩ 2 rest globalShares credits s r ∧
        Unchanged (out :: Reduction.locals) entry s) tail Q R) :
    Derives scale (table scale scratch) ⟨ctx.2.blockId.val, lane⟩ Stdlib.functions env (some ctx)
      (fun s r => s = entry ∧ Held scale scratch ⟨ctx.2.blockId.val, lane⟩ 0 (Reduction.protocol ++ rest) globalShares credits s r)
      (.seq (write (tensor "shared") (v "lane") expression)
        (.seq reduceSum (.seq (read out (tensor "shared") (lit 0)) tail))) Q R := by
  apply Derives.pointwise
  rintro s r ⟨rfl, matrices, shape, held⟩
  apply (Reduction.sum_word_then (rest := rest) (matrices := matrices)
    (credits := credits) binding laneEq laneBound evaluates (continuation.pre (by
      rintro s' r' ⟨typed, own, keep⟩
      exact ⟨typed, ⟨matrices, shape, own⟩, keep⟩))).pre
  rintro s' r' ⟨rfl, rfl⟩
  exact ⟨rfl, held⟩

end Cooperative
end CatenaLean.Models.Qwen3.Proofs
