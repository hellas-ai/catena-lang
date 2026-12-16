import CatenaLean.Logic.Threads

namespace CatenaLean

/-- Remaining structural work, excluding loop bodies that have not been entered. -/
def Stmt.work : Stmt → Nat
  | .seq a b => a.work + b.work + 2
  | .ifThenElse _ a b => max a.work b.work + 1
  | .call .. => 3
  | _ => 1

/-- Maximum structural work introduced by a single While-True step. -/
def Stmt.loopBound : Stmt → Nat
  | .seq a b | .ifThenElse _ a b => max a.loopBound b.loopBound
  | .whileDo _ body => max body.loopBound (body.work + 2)
  | _ => 0

def ThreadState.work : ThreadState → Nat
  | .run _ c _ _ _ => c.work
  | .sequence active _ c _ _ => active.work + c.work + 1
  | .invoke .. => 1
  | .callFrame active _ _ _ => active.work + 1
  | _ => 0

def ThreadState.loopBound : ThreadState → Nat
  | .run _ c _ _ _ => c.loopBound
  | .sequence active _ c _ _ => max active.loopBound c.loopBound
  | .callFrame active _ _ _ => active.loopBound
  | _ => 0

theorem LocalStep.loopBound (step : LocalStep state heap next final)
    (kernel : state.Kernel) : next.loopBound ≤ state.loopBound := by
  induction step with
  | callStep inner ih => exact ih kernel
  | sequenceStep inner ih =>
    have h := ih kernel.1
    dsimp only [ThreadState.loopBound]
    omega
  | _ =>
    simp_all [ThreadState.Kernel, KernelFragment, ThreadState.loopBound, Stmt.loopBound,
      Nat.max_le, Nat.le_max_left, Nat.le_max_right]

/-- Between loop entries, each ordinary transition strictly reduces structural work. -/
theorem LocalStep.work (step : LocalStep state heap next final)
    (kernel : state.Kernel) (bounded : state.loopBound ≤ bound) :
    next.work + 1 ≤ state.work + bound * state.loopCost := by
  induction step with
  | callStep inner ih =>
    have h := ih kernel bounded
    simp only [ThreadState.work, ThreadState.loopCost]
    omega
  | sequenceStep inner ih =>
    have h := ih kernel.1 (Nat.le_trans (Nat.le_max_left _ _) bounded)
    dsimp only [ThreadState.work, ThreadState.loopCost] at *
    omega
  | whileTrue eval =>
    simp only [ThreadState.work, ThreadState.loopCost, Stmt.work, eval, ↓reduceIte,
      Nat.mul_one]
    have h := Nat.le_trans (Nat.le_max_right _ _) bounded
    omega
  | _ =>
    simp_all [ThreadState.Kernel, KernelFragment, ThreadState.work, Stmt.work,
      ThreadState.loopCost]
    all_goals omega

theorem Offers.loopBound (offer : Offers state label resumed)
    (kernel : state.Kernel) : resumed.loopBound ≤ state.loopBound := by
  induction offer with
  | barrier => exact Nat.le_refl _
  | sequence offer ih =>
    have h := ih kernel.1
    dsimp only [ThreadState.loopBound]
    omega
  | call inner ih => exact ih kernel

/-- A release consumes structural work even though it spends no loop credit. -/
theorem Offers.work (offer : Offers state label resumed)
    (kernel : state.Kernel) : resumed.work + 1 ≤ state.work := by
  induction offer with
  | barrier => exact Nat.le_refl _
  | sequence offer ih =>
    have h := ih kernel.1
    dsimp only [ThreadState.work]
    omega
  | call inner ih =>
    have h := ih kernel
    simp only [ThreadState.work]
    omega

/-- F.5's well-founded measure: credits pay for all future loop expansion. -/
def ThreadState.measure (bound : Nat) (owned : Resource) (state : ThreadState) : Nat :=
  owned.credits * bound + state.work

theorem LocalStep.measure (step : LocalStep state heap next final)
    (kernel : state.Kernel) (bounded : state.loopBound ≤ bound)
    (credits : owned'.credits + state.loopCost = owned.credits) :
    next.measure bound owned' < state.measure bound owned := by
  have work := step.work kernel bounded
  unfold ThreadState.measure
  rw [← credits, Nat.add_mul, Nat.mul_comm state.loopCost bound]
  omega

theorem Offers.measure (offer : Offers state label resumed)
    (kernel : state.Kernel) (credits : owned'.credits = owned.credits) :
    resumed.measure bound owned' < state.measure bound owned := by
  have work := offer.work kernel
  simp only [ThreadState.measure, credits]
  omega

end CatenaLean
