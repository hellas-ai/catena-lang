import Qwen3.Proofs.Decoder

namespace CatenaLean.Models.Qwen3.Proofs
namespace Forward
open Stdlib.TiledMatmul
set_option maxRecDepth 65536
set_option maxHeartbeats 1000000

def layerBudget : Nat := 17*launchBudget+1

private theorem step_budget (hk : k < 28)
    (enough : (28-k)*layerBudget+reserve-1 ≤ credits) :
    ((28-(k+1))*layerBudget+reserve)+17*launchBudget ≤ credits := by
  have remaining : 28-k = (28-(k+1))+1 := by omega
  rw [remaining, Nat.add_mul] at enough
  simp only [Nat.one_mul, layerBudget] at enough ⊢
  omega

def AfterLayers (initial : OwnedMemory) (entry : State) (budget : Nat) : Assertion :=
  fun s r => Unchanged ["g", "layer"] entry s ∧ Own initial r ∧ budget ≤ r.credits

theorem decoder_loop (b : Buffers env rows initial)
    (lengthEq : entry "n" = .u64 (BitVec.ofNat 64 rows)) :
    CommandDerives scale Stdlib.functions env none
      (fun s r => s = entry ∧ Own initial r ∧ 28*layerBudget+reserve ≤ r.credits)
      (forLoop "layer" (lit layerCount) (decoderLayer (v "n") (runtimeLayout (v "n"))))
      (AfterLayers initial entry reserve) R := by
  let I (k : Nat) : Assertion := fun s r =>
    s "layer" = .u64 (BitVec.ofNat 64 k) ∧ Unchanged ["g", "layer"] entry s ∧
    Own initial r ∧ (28-k)*layerBudget+reserve ≤ r.credits
  let P (k : Nat) : Assertion := fun s r =>
    s "layer" = .u64 (BitVec.ofNat 64 k) ∧ Unchanged ["g", "layer"] entry s ∧
    Own initial r ∧ (28-k)*layerBudget+reserve-1 ≤ r.credits
  have loop := host_counted_loop (x := "layer") (bound := lit layerCount)
    (body := decoderLayer (v "n") (runtimeLayout (v "n"))) (scale := scale)
    (env := env) (ctx := none) (R := R) (by decide : 28 < 2^64) I P
    (fun _ _ _ _ h => h.1) (fun _ _ _ _ _ => rfl)
    (fun _ _ _ _ h => h.2.2.1.1)
    (fun k s r hk h => by have enough := h.2.2.2; simp [layerBudget, launchBudget] at enough; omega)
    (fun k s r hk h => ⟨h.1, h.2.1,
      ⟨Resource.valid_credits h.2.2.1.1 _, h.2.2.1.2.1, h.2.2.1.2.2⟩,
      Nat.sub_le_sub_right h.2.2.2 1⟩)
    (fun k hk => by
      apply CommandDerives.pointwise
      rintro s r ⟨counter, keep, own, enough⟩
      have nEq := (keep "n" (by decide)).trans lengthEq
      have budgetEnough := step_budget hk enough
      have checked := decoder_layer (reserve := (28-(k+1))*layerBudget+reserve) (R := R) b nEq counter hk
      refine CommandDerives.consequence ?_ checked ?_ (fun _ _ h => h)
      · rintro s' r' ⟨rfl, rfl⟩
        exact ⟨Unchanged.refl, own, budgetEnough⟩
      · rintro s' r' ⟨kept, own', enough'⟩
        refine ⟨(kept "layer" (by decide)).trans counter, by simp,
          Unchanged.update (keep.trans kept (fun _ h => h) (by simp)) (by simp), own', enough'⟩)
  refine CommandDerives.consequence ?_ loop ?_ (fun _ _ h => h)
  · rintro s r ⟨rfl, own, enough⟩
    exact ⟨by simp, Unchanged.update Unchanged.refl (by simp), own, by simpa using enough⟩
  · rintro s r ⟨_, keep, own, enough⟩
    exact ⟨keep, own, by simpa using enough⟩

end Forward
end CatenaLean.Models.Qwen3.Proofs
