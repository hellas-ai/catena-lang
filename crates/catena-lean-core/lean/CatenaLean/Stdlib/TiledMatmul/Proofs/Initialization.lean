import CatenaLean.Stdlib.TiledMatmul.Proofs.Geometry

namespace CatenaLean.Stdlib.TiledMatmul

theorem div_nat (left : a < 2^64) (right : b < 2^64) (positive : 0 < b) :
    Value.arithmetic .div (.u64 (BitVec.ofNat 64 a)) (.u64 (BitVec.ofNat 64 b)) =
      some (.u64 (BitVec.ofNat 64 (a / b))) := by
  simp only [Value.arithmetic, ArithmeticOp.evalUInt]
  split
  · rename_i zero
    have h := congrArg BitVec.toNat zero
    simp [Nat.mod_eq_of_lt right] at h
    omega
  · simp only [Option.map_some, Option.some.injEq, Value.u64.injEq]
    apply BitVec.eq_of_toNat_eq
    have bounded := Nat.lt_of_le_of_lt (Nat.div_le_self a b) left
    simp [BitVec.toNat_udiv, Nat.mod_eq_of_lt left, Nat.mod_eq_of_lt right, Nat.mod_eq_of_lt bounded]

private theorem mod_nat (left : a < 2^64) (right : b < 2^64) (positive : 0 < b) :
    Value.arithmetic .mod (.u64 (BitVec.ofNat 64 a)) (.u64 (BitVec.ofNat 64 b)) =
      some (.u64 (BitVec.ofNat 64 (a % b))) := by
  simp only [Value.arithmetic, ArithmeticOp.evalUInt]
  split
  · rename_i zero
    have h := congrArg BitVec.toNat zero
    simp [Nat.mod_eq_of_lt right] at h
    omega
  · simp only [Option.map_some, Option.some.injEq, Value.u64.injEq]
    apply BitVec.eq_of_toNat_eq
    have bounded := Nat.lt_trans (Nat.mod_lt a positive) right
    simp [BitVec.toNat_umod, Nat.mod_eq_of_lt left, Nat.mod_eq_of_lt right, Nat.mod_eq_of_lt bounded]

/-- Rounded-up division is exact under the arithmetic bounds checked by the host. -/
theorem ceil_eval (positive : 0 < tile) (tileBound : tile < 2^64)
    (roundBound : size + (tile - 1) < 2^64)
    (sizeEq : expression.eval state ctx = some (.u64 (BitVec.ofNat 64 size)))
    (tileEq : state "tile" = .u64 (BitVec.ofNat 64 tile)) :
    (ceilExpression expression).eval state ctx = some (.u64 (BitVec.ofNat 64 (tileCount size tile))) := by
  have sub : BitVec.ofNat 64 tile - BitVec.ofNat 64 1 = BitVec.ofNat 64 (tile - 1) := by
    calc
      _ = (BitVec.ofNat 64 (tile - 1) + BitVec.ofNat 64 1) - BitVec.ofNat 64 1 := by
        rw [← BitVec.ofNat_add]
        congr 2
        omega
      _ = _ := BitVec.add_sub_cancel _ _
  have subtract : Value.arithmetic .sub (.u64 (BitVec.ofNat 64 tile)) (.u64 (BitVec.ofNat 64 1)) =
      some (.u64 (BitVec.ofNat 64 (tile - 1))) := by simpa [Value.arithmetic, ArithmeticOp.evalUInt] using congrArg (fun x => some (Value.u64 x)) sub
  have add : Value.arithmetic .add (.u64 (BitVec.ofNat 64 size)) (.u64 (BitVec.ofNat 64 (tile - 1))) =
      some (.u64 (BitVec.ofNat 64 (size + (tile - 1)))) := by simp [Value.arithmetic, ArithmeticOp.evalUInt, BitVec.ofNat_add]
  simp only [ceilExpression, AExpr.eval, sizeEq, tileEq, Value.localValue, Value.numeral, bind, pure, Option.bind_some, subtract, add]
  exact div_nat roundBound tileBound positive

def initialized (s : State) (n tile block tid : Nat) : State :=
  let s := s.update "localRow" (.u64 (BitVec.ofNat 64 (tid / tile)))
  let s := s.update "localCol" (.u64 (BitVec.ofNat 64 (tid % tile)))
  let s := s.update "row" (.u64 (BitVec.ofNat 64 (outputRow n tile block tid)))
  let s := s.update "col" (.u64 (BitVec.ofNat 64 (outputCol n tile block tid)))
  let s := s.update "tileArea" (.u64 (BitVec.ofNat 64 (tile * tile)))
  let s := s.update "acc" (.u8 0)
  s.update "q" (.u64 0)

private theorem assign_exact (evaluates : expression.eval state ctx = some value) :
    Derives scale table key fs env ctx (fun s r => s = state ∧ r = owned)
      (.assign name expression) (fun s r => s = state.update name value ∧ r = owned) R := by
  apply Derives.pre Derives.assign
  rintro _ _ ⟨rfl, rfl⟩
  exact ⟨value, evaluates, rfl, rfl⟩

/-- Register setup is certified using the same wrapping arithmetic as the language. -/
theorem initialize_derivation
    (dimensions : ValidDimensions m n k tile)
    (block : Fin (launchGrid m n tile).blockCount) (tid : Fin (tile * tile))
    (tileEq : state "tile" = .u64 (BitVec.ofNat 64 tile))
    (nEq : state "n" = .u64 (BitVec.ofNat 64 n)) :
    Derives scale table ⟨block.val, tid.val⟩ fs env
      (some ⟨launchGrid m n tile, ⟨block, tid⟩⟩)
      (fun s r => s = state ∧ r = owned) setupRegisters
      (fun s r => s = initialized state n tile block.val tid.val ∧ r = owned) R := by
  have positive := dimensions.tilePositive
  have areaBound := dimensions.sharedBound
  have tileBound : tile < 2^64 := by
    have h : tile ≤ tile * tile := by simpa using Nat.mul_le_mul_left tile positive
    rw [Nat.mul_assoc] at areaBound
    omega
  have nBound : n < 2^64 := by
    have h : n ≤ k * n := by simpa using Nat.mul_le_mul_right n dimensions.reductionPositive
    exact Nat.lt_of_le_of_lt h dimensions.inputBBound
  have columnsPositive := tileCount_positive dimensions.colsPositive positive
  have columnsBound : tileCount n tile < 2^64 :=
    Nat.lt_of_le_of_lt (Nat.div_le_self _ _) dimensions.colsRoundBound
  have tidBound : tid.val < 2^64 := by
    have h := tid.isLt
    rw [Nat.mul_assoc] at areaBound
    omega
  have blockBound : block.val < 2^64 := by
    have gridBound := launchGrid_bounded dimensions
    simp only [Grid.Bounded, Grid.valid, Bool.and_eq_true, decide_eq_true_eq] at gridBound
    have areaPos : 0 < (launchGrid m n tile).threadsPerBlock := gridBound.1.2
    have h := Nat.mul_le_mul_left (launchGrid m n tile).blockCount areaPos
    simp only [Nat.mul_one] at h
    exact Nat.lt_trans block.isLt (Nat.lt_of_le_of_lt h gridBound.2)
  let s1 := state.update "localRow" (.u64 (BitVec.ofNat 64 (tid.val / tile)))
  let s2 := s1.update "localCol" (.u64 (BitVec.ofNat 64 (tid.val % tile)))
  let s3 := s2.update "row" (.u64 (BitVec.ofNat 64 (outputRow n tile block.val tid.val)))
  let s4 := s3.update "col" (.u64 (BitVec.ofNat 64 (outputCol n tile block.val tid.val)))
  let s5 := s4.update "tileArea" (.u64 (BitVec.ofNat 64 (tile * tile)))
  let s6 := s5.update "acc" (.u8 0)
  change Derives _ _ _ _ _ _ _ (.seq (.assign "localRow" _) (.seq (.assign "localCol" _)
    (.seq (.assign "row" _) (.seq (.assign "col" _) (.seq (.assign "tileArea" _)
      (.seq (.assign "acc" _) (.assign "q" _))))))) _ _
  apply Derives.seq (Q := fun s r => s = s1 ∧ r = owned)
  · apply assign_exact
    change AExpr.eval state (.div (.thread .inBlockThreadId) (.var "tile")) _ = _
    simpa [AExpr.eval, ThreadContext.get, tileEq, Value.localValue] using div_nat tidBound tileBound positive
  apply Derives.seq (Q := fun s r => s = s2 ∧ r = owned)
  · apply assign_exact
    change AExpr.eval s1 (.mod (.thread .inBlockThreadId) (.var "tile")) _ = _
    simpa [AExpr.eval, ThreadContext.get, s1, tileEq, Value.localValue] using mod_nat tidBound tileBound positive
  apply Derives.seq (Q := fun s r => s = s3 ∧ r = owned)
  · apply assign_exact
    change AExpr.eval s2 (.add (.mul (.div (.thread .blockId) (ceilExpression (.var "n")))
      (.var "tile")) (.var "localRow")) _ = _
    have count := ceil_eval (ctx := some ⟨launchGrid m n tile, ⟨block, tid⟩⟩) positive tileBound dimensions.colsRoundBound
      (expression := .var "n") (state := s2) (by simp [AExpr.eval, s2, s1, nEq]) (by simpa [s2, s1] using tileEq)
    simp only [AExpr.eval, bind, pure, Option.bind_some] at count ⊢
    rw [count]
    simp [ThreadContext.get, s2, s1, tileEq, Value.localValue]
    rw [div_nat blockBound columnsBound columnsPositive]
    simp [Value.arithmetic, ArithmeticOp.evalUInt, ← BitVec.ofNat_add, ← BitVec.ofNat_mul, outputRow]
  apply Derives.seq (Q := fun s r => s = s4 ∧ r = owned)
  · apply assign_exact
    change AExpr.eval s3 (.add (.mul (.mod (.thread .blockId) (ceilExpression (.var "n")))
      (.var "tile")) (.var "localCol")) _ = _
    have count := ceil_eval (ctx := some ⟨launchGrid m n tile, ⟨block, tid⟩⟩) positive tileBound dimensions.colsRoundBound
      (expression := .var "n") (state := s3) (by simp [AExpr.eval, s3, s2, s1, nEq]) (by simpa [s3, s2, s1] using tileEq)
    simp only [AExpr.eval, bind, pure, Option.bind_some] at count ⊢
    rw [count]
    simp [ThreadContext.get, s3, s2, s1, tileEq, Value.localValue]
    rw [mod_nat blockBound columnsBound columnsPositive]
    simp [Value.arithmetic, ArithmeticOp.evalUInt, ← BitVec.ofNat_add, ← BitVec.ofNat_mul, outputCol]
  apply Derives.seq (Q := fun s r => s = s5 ∧ r = owned)
  · apply assign_exact
    change AExpr.eval s4 (.mul (.var "tile") (.var "tile")) _ = _
    simp [AExpr.eval, s4, s3, s2, s1, tileEq, Value.localValue, Value.arithmetic, ArithmeticOp.evalUInt, BitVec.ofNat_mul]
  apply Derives.seq (Q := fun s r => s = s6 ∧ r = owned)
  · exact assign_exact rfl
  · exact assign_exact rfl

end CatenaLean.Stdlib.TiledMatmul
