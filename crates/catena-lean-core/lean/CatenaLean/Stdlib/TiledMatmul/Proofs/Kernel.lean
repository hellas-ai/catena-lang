import CatenaLean.Stdlib.TiledMatmul.Proofs.OuterLoop
import CatenaLean.Stdlib.TiledMatmul.Proofs.Initialization

namespace CatenaLean.Stdlib.TiledMatmul

/-- The kernel returns the same permissions with an arbitrary new output byte. -/
def KernelFinished (scratch : MemRef) (width : Nat) (key : ThreadKey)
    (shares : Address → Nat) : ReturnAssertion := fun values r =>
  values = [] ∧ ∃ matrices, OwnedMemory.HasShares shares matrices ∧
    WriterPhase scratch width key [] matrices 0 (fun _ => 0) r

theorem KernelFinished.finished (post : KernelFinished scratch width key shares values r) :
    r.sync key = some [] := by
  obtain ⟨_, _, _, held⟩ := post
  exact held.finished_protocol

theorem finish_derivation
    (rowBound : row < 2^64) (colBound : col < 2^64) (mBound : m < 2^64) (nBound : n < 2^64)
    (mEq : entry "m" = .u64 (BitVec.ofNat 64 m))
    (rowEq : entry "row" = .u64 (BitVec.ofNat 64 row))
    (colEq : entry "col" = .u64 (BitVec.ofNat 64 col))
    (nEq : entry "n" = .u64 (BitVec.ofNat 64 n))
    (binding : env "c" = some (.global, c))
    (shape : OwnedMemory.HasShares shares matrices)
    (full : row < m → col < n → shares ⟨.global, c, BitVec.ofNat 64 (row * n + col), 0⟩ = scale.denominator) :
    Derives scale (barrierTable scratch width) key fs env ctx
      (and (WriterPhase scratch width key [] matrices 0) (pure (OuterState entry q)))
      finish (fun _ _ => False) (KernelFinished scratch width key shares) := by
  let address : Address := ⟨.global, c, BitVec.ofNat 64 (row * n + col), 0⟩
  change Derives _ _ _ _ _ _ _ (.seq (.ifThenElse storeGuard (.write output (.var "acc")) .skip) (.ret [])) _ _
  have guardValue (s : State) (state : OuterState entry q s) : storeGuard.eval s ctx =
      some (decide (row < m ∧ col < n)) := by
    apply and_eval
    · apply less_eval _ _ rowBound mBound
      · exact congrArg Value.localValue ((state.2.2 "row" (by decide)).trans rowEq)
      · exact congrArg Value.localValue ((state.2.2 "m" (by decide)).trans mEq)
    · apply less_eval _ _ colBound nBound
      · exact congrArg Value.localValue ((state.2.2 "col" (by decide)).trans colEq)
      · exact congrArg Value.localValue ((state.2.2 "n" (by decide)).trans nEq)
  apply Derives.seq (Q := fun _ r => ∃ matrices', OwnedMemory.HasShares shares matrices' ∧
    WriterPhase scratch width key [] matrices' 0 (fun _ => 0) r)
  · apply Derives.branch (fun s _ pre => ⟨_, guardValue s pre.2⟩)
    · apply Derives.write_preserving
      rintro s r ⟨⟨held, state⟩, guard⟩
      change storeGuard.eval s ctx = some true at guard
      rw [guardValue s state] at guard
      have inside := of_decide_eq_true (Option.some.inj guard)
      have full := full inside.1 inside.2
      obtain ⟨acc, accEq⟩ := state.2.1
      obtain ⟨old, found⟩ := shape.writable full
      refine ⟨held.valid, address, old, acc, ?_, ?_, held.matrix_writable found,
        matrices.update address ⟨acc, scale.denominator⟩, shape.write full,
        (held.matrix_write found).state⟩
      · have rowValue := (state.2.2 "row" (by decide)).trans rowEq
        have colValue := (state.2.2 "col" (by decide)).trans colEq
        have nValue := (state.2.2 "n" (by decide)).trans nEq
        change Location.eval ⟨"c", .add (.mul (.var "row") (.var "n")) (.var "col")⟩ env s ctx = _
        simp [Location.eval, binding, AExpr.eval, rowValue, colValue, nValue,
          Value.localValue, Value.arithmetic, ArithmeticOp.evalUInt, ← BitVec.ofNat_add, ← BitVec.ofNat_mul, address]
      · simp [AExpr.eval, accEq, Value.localValue]
    · apply Derives.pre Derives.skip
      rintro s r ⟨⟨held, _⟩, _⟩
      exact ⟨matrices, shape, held.state⟩
  · apply Derives.pre Derives.ret
    rintro s r ⟨matrices', shape', held⟩
    exact ⟨[], rfl, rfl, matrices', shape', held⟩

/-- A local certificate for the complete kernel, including setup, loops, and output. -/
theorem kernel_derivation
    (dimensions : ValidDimensions m n k tile)
    (block : Fin (launchGrid m n tile).blockCount) (tid : Fin (tile * tile))
    (bindA : env "a" = some (.global, a)) (bindB : env "b" = some (.global, b))
    (bindC : env "c" = some (.global, c)) (bindShared : env "shared" = some (.shared, scratch))
    (mEq : state "m" = .u64 (BitVec.ofNat 64 m))
    (tileEq : state "tile" = .u64 (BitVec.ofNat 64 tile))
    (nEq : state "n" = .u64 (BitVec.ofNat 64 n))
    (kEq : state "k" = .u64 (BitVec.ofNat 64 k))
    (shape : OwnedMemory.HasShares shares matrices)
    (readA : ∀ index, index < m * k → ∃ cell,
      matrices ⟨.global, a, BitVec.ofNat 64 index, 0⟩ = some cell)
    (readB : ∀ index, index < k * n → ∃ cell,
      matrices ⟨.global, b, BitVec.ofNat 64 index, 0⟩ = some cell)
    (writeC : outputRow n tile block.val tid.val < m → outputCol n tile block.val tid.val < n → shares ⟨.global, c, BitVec.ofNat 64
      (outputRow n tile block.val tid.val * n + outputCol n tile block.val tid.val), 0⟩ = scale.denominator) :
    Derives scale (barrierTable scratch (tile * tile)) ⟨block.val, tid.val⟩ fs env
      (some ⟨launchGrid m n tile, ⟨block, tid⟩⟩)
      (fun s r => s = state ∧ WriterPhase scratch (tile * tile) ⟨block.val, tid.val⟩
        (tileProtocol (tileCount k tile)) matrices ((tileCount k tile) * (tile + 1)) s r)
      kernelBody (fun _ _ => False) (KernelFinished scratch (tile * tile) ⟨block.val, tid.val⟩ shares) := by
  let entry := initialized state n tile block.val tid.val
  have em : entry "m" = .u64 (BitVec.ofNat 64 m) := by simpa [entry, initialized] using mEq
  have et : entry "tile" = .u64 (BitVec.ofNat 64 tile) := by simpa [entry, initialized] using tileEq
  have en : entry "n" = .u64 (BitVec.ofNat 64 n) := by simpa [entry, initialized] using nEq
  have ek : entry "k" = .u64 (BitVec.ofNat 64 k) := by simpa [entry, initialized] using kEq
  have elr : entry "localRow" = .u64 (BitVec.ofNat 64 (tid.val / tile)) := by simp [entry, initialized]
  have elc : entry "localCol" = .u64 (BitVec.ofNat 64 (tid.val % tile)) := by simp [entry, initialized]
  have ea : entry "tileArea" = .u64 (BitVec.ofNat 64 (tile * tile)) := by simp [entry, initialized]
  have er : entry "row" = .u64 (BitVec.ofNat 64 (outputRow n tile block.val tid.val)) := by simp [entry, initialized]
  have ec : entry "col" = .u64 (BitVec.ofNat 64 (outputCol n tile block.val tid.val)) := by simp [entry, initialized]
  have mBound : m < 2^64 := Nat.lt_of_le_of_lt (Nat.le_add_right _ _) dimensions.rowsRoundBound
  have nBound : n < 2^64 := Nat.lt_of_le_of_lt (Nat.le_add_right _ _) dimensions.colsRoundBound
  have coordinates := output_bounds dimensions block tid
  have rowBound := Nat.lt_trans coordinates.1 dimensions.rowsPaddedBound
  have colBound := Nat.lt_trans coordinates.2 dimensions.colsPaddedBound
  have reduce := reduction_derivation (fs := fs)
    (R := KernelFinished scratch (tile * tile) ⟨block.val, tid.val⟩ shares)
    dimensions.tilePositive dimensions.sharedBound dimensions.reductionRoundBound block tid bindShared
    et ek elr elc ea (fun q bound => tileAccess_of_matrices dimensions block tid bound
      bindA bindB bindShared et em en ek er ec elr elc ea readA readB)
  have finishProof := finish_derivation (fs := fs)
    (scratch := scratch) (width := tile * tile) (key := ⟨block.val, tid.val⟩)
    (ctx := some ⟨launchGrid m n tile, ⟨block, tid⟩⟩) (q := tileCount k tile)
    rowBound colBound mBound nBound em er ec en bindC shape writeC
  have tail := Derives.seq reduce finishProof
  apply Derives.pointwise
  rintro s owned ⟨rfl, held⟩
  change Derives _ _ _ _ _ _ _ (.seq setupRegisters (.seq reduction finish)) _ _
  apply Derives.seq (initialize_derivation dimensions block tid tileEq nEq)
  apply Derives.pre tail
  rintro s r ⟨rfl, rfl⟩
  refine ⟨held.state, ?_, ?_, fun _ _ => rfl⟩
  · simp [entry, initialized]
  · exact ⟨0, by simp [entry, initialized]⟩


end CatenaLean.Stdlib.TiledMatmul
