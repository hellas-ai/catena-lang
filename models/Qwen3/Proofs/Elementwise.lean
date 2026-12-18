import Qwen3.Proofs.Parallel
import Qwen3.Proofs.HostLaunch

namespace CatenaLean.Models.Qwen3.Proofs
namespace Elementwise

/-- The common elementwise launch shell: initialize a global index and suppress
padded lanes. The active branch remains the exact model statement. -/
def body (count : AExpr) (active : Stmt) : Stmt :=
  .seq (.assign "item" (.thread .threadId)) (.ifThenElse (lt (v "item") count) active .skip)

theorem thread_body (scratch : List Var) (itemLocal : ("item" : Var) ∈ scratch)
    (valid : owned.Valid scale) (shape : OwnedMemory.HasShares shares owned.memory)
    (itemEval : (AExpr.thread .threadId).eval caller ctx = some (.u64 (BitVec.ofNat 64 item)))
    (itemBound : item < 2^64) (countBound : count < 2^64)
    (countEval : ∀ s, Unchanged scratch caller s → countExpr.eval s ctx = some (.u64 (BitVec.ofNat 64 count)))
    (activeProof : item < count → Derives scale table key Stdlib.functions env ctx
      (fun s r => s = caller.update "item" (.u64 (BitVec.ofNat 64 item)) ∧ r = owned) active
      (fun s r => Unchanged scratch (caller.update "item" (.u64 (BitVec.ofNat 64 item))) s ∧
        Preserved scale shares owned r) R) :
    Derives scale table key Stdlib.functions env ctx
      (fun s r => s = caller ∧ r = owned) (body countExpr active)
      (fun s r => Unchanged scratch caller s ∧ Preserved scale shares owned r) R := by
  let initialized := caller.update "item" (.u64 (BitVec.ofNat 64 item))
  have kept : Unchanged scratch caller initialized := Unchanged.update Unchanged.refl itemLocal
  have guard : (lt (v "item") countExpr).eval initialized ctx = some (decide (item < count)) := by
    simp only [lt, BExpr.eval, countEval initialized kept]
    simp [v, AExpr.eval, initialized, Value.localValue, Value.le,
      Nat.mod_eq_of_lt itemBound, Nat.mod_eq_of_lt countBound, ← Nat.not_le]
  apply Derives.seq (Q := fun s r => s = initialized ∧ r = owned)
  · apply Derives.pre Derives.assign
    rintro s r ⟨rfl, rfl⟩; exact ⟨_, itemEval, rfl, rfl⟩
  · apply Derives.branch
    · rintro s r ⟨rfl, rfl⟩; exact ⟨_, guard⟩
    · apply Derives.pointwise
      rintro s r ⟨⟨rfl, rfl⟩, accepted⟩
      change (lt (v "item") countExpr).eval initialized ctx = some true at accepted
      rw [guard] at accepted
      have inside := of_decide_eq_true (Option.some.inj accepted)
      refine Derives.consequence (fun _ _ h => h) (activeProof inside) ?_ (fun _ _ h => h)
      rintro s r ⟨keep, preserved⟩
      exact ⟨kept.trans keep (fun _ h => h) (fun _ h => h), preserved⟩
    · apply Derives.pre Derives.skip
      rintro s r ⟨⟨rfl, rfl⟩, _⟩; exact ⟨kept, Preserved.refl valid shape⟩

def grid (count : Nat) : Grid := ⟨(count+127)/128, 128⟩

theorem grid_bounded (positive : 0 < count) (bounded : count+127 < 2^64) : (grid count).Bounded := by
  have size := Nat.div_mul_le_self (count+127) 128
  change ((decide (0 < (count+127)/128) && true) && decide ((count+127)/128*128 < 2^64)) = true
  simp only [Bool.and_eq_true, decide_eq_true_eq, and_true]
  omega

/-- Host composition for a padded elementwise launch. No loop credits are used
by its threads, so all host credits remain available to subsequent commands. -/
theorem host (valid : owned.Valid Stdlib.TiledMatmul.scale) (free : owned.TokenFree)
    (positive : 0 < count) (bounded : count+127 < 2^64)
    (countEval : countExpr.eval caller none = some (.u64 (BitVec.ofNat 64 count)))
    (checked : Nonempty (KernelCertificate Stdlib.TiledMatmul.scale Stdlib.functions env (grid count)
      (body countExpr active) (caller.update "g" (.grid (grid count)))
      ⟨owned.memory, 0, TokenMap.empty, TokenMap.empty⟩
      (fun s r => s = caller.update "g" (.grid (grid count)) ∧ r.TokenFree ∧
        OwnedMemory.HasShares (fun a => OwnedCell.amount (owned.memory a)) r.memory))) :
    CommandDerives Stdlib.TiledMatmul.scale Stdlib.functions env none (fun s r => s = caller ∧ r = owned)
      (sequence [.call ["g"] "grid.make" [.div (.add countExpr (lit 127)) (lit 128), lit 128],
        .parallelFor "g" (body countExpr active)])
      (fun s r => s = caller.update "g" (.grid (grid count)) ∧ r.Valid Stdlib.TiledMatmul.scale ∧ r.TokenFree ∧
        OwnedMemory.HasShares (fun a => OwnedCell.amount (owned.memory a)) r.memory ∧ owned.credits ≤ r.credits) R := by
  have gridBound := grid_bounded positive bounded
  have blockEval : (AExpr.div (.add countExpr (lit 127)) (lit 128)).eval caller none =
      some (.u64 (BitVec.ofNat 64 (grid count).blockCount)) := by
    simp only [AExpr.eval, countEval]
    simp [grid, lit, AExpr.eval, Value.arithmetic, ArithmeticOp.evalUInt,
      ← BitVec.ofNat_add, BitVec.udiv_def, Nat.mod_eq_of_lt bounded]
  apply retain_credits (budget := 0) valid (Nat.zero_le _)
  apply CommandDerives.seq (Q := fun s r => s = caller.update "g" (.grid (grid count)) ∧ r = {owned with credits := 0})
  · exact .sequential (c := .call ["g"] "grid.make" [.div (.add countExpr (lit 127)) (lit 128), lit 128]) trivial
      (make_grid (Resource.valid_credits valid _) gridBound blockEval rfl)
  · apply CommandDerives.seq (Q := fun s r => s = caller.update "g" (.grid (grid count)) ∧ r.TokenFree ∧
      OwnedMemory.HasShares (fun a => OwnedCell.amount (owned.memory a)) r.memory)
    · apply CommandDerives.parallelFor
      rintro s r ⟨rfl, rfl⟩
      refine ⟨grid count, by simp, gridBound, ?_⟩
      have eq : {owned with credits := 0} = (Resource.mk owned.memory 0 TokenMap.empty TokenMap.empty) := by
        cases owned
        simp_all [Resource.TokenFree]
      rw [eq]
      exact checked
    · exact .sequential trivial .skip

end Elementwise
end CatenaLean.Models.Qwen3.Proofs
