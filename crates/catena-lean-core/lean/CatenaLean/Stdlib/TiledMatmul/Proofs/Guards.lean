import CatenaLean.Stdlib.TiledMatmul.Proofs.Initialization

namespace CatenaLean.Stdlib.TiledMatmul

/-- Unsigned machine comparison agrees with natural-number comparison below 2^64. -/
theorem less_eval (left : a.eval s ctx = some (.u64 (BitVec.ofNat 64 x)))
    (right : b.eval s ctx = some (.u64 (BitVec.ofNat 64 y)))
    (xb : x < 2^64) (yb : y < 2^64) :
    (BExpr.not (.le b a)).eval s ctx = some (decide (x < y)) := by
  simp only [BExpr.eval, left, right, bind, pure, Option.bind_some]
  by_cases h : x < y
  · have h' : ¬ y ≤ x := by omega
    simp [Value.le, Nat.mod_eq_of_lt xb, Nat.mod_eq_of_lt yb, h, h']
  · have h' : y ≤ x := by omega
    simp [Value.le, Nat.mod_eq_of_lt xb, Nat.mod_eq_of_lt yb, h, h']

theorem and_eval {P Q : Prop} [Decidable P] [Decidable Q] (left : a.eval s ctx = some (decide P))
    (right : b.eval s ctx = some (decide Q)) :
    (BExpr.and a b).eval s ctx = some (decide (P ∧ Q)) := by
  simp [BExpr.eval, left, right]

end CatenaLean.Stdlib.TiledMatmul
