import CatenaLean.Stdlib.TiledMatmul.Proofs.InnerLoop
import CatenaLean.Stdlib.TiledMatmul.Proofs.Guards

namespace CatenaLean.Stdlib.TiledMatmul

/-- Coordinates and ABI values stay fixed across reduction tiles. -/
def OuterState (entry : State) (q : Nat) (s : State) : Prop :=
  s "q" = .u64 (BitVec.ofNat 64 q) ∧ (∃ acc, s "acc" = .u8 acc) ∧
  ∀ name, name ∉ ["q", "i", "acc", "av", "bv"] → s name = entry name

/-- Before loading tile q: writable shared cells, matrix permissions, and fixed coordinates. -/
abbrev BeforeLoad (entry : State) (q : Nat) (scratch : MemRef) (width : Nat) (key : ThreadKey)
    (protocol : Protocol) (matrices : OwnedMemory) (credits : Nat) : Assertion :=
  and (WriterPhase scratch width key protocol matrices credits) (pure (OuterState entry q))

theorem OuterState.inner (before : OuterState entry q s) (after : InnerState s i s') :
    OuterState entry q s' := by
  refine ⟨(after.2.2 "q" (by decide)).trans before.1, after.2.1, ?_⟩
  intro name outside
  exact (after.2.2 name (by simp_all)).trans (before.2.2 name outside)

theorem OuterState.counter (held : OuterState entry q s) :
    OuterState entry (q + 1) (s.update "q" (.u64 (BitVec.ofNat 64 (q + 1)))) := by
  refine ⟨by simp, ?_, ?_⟩
  · obtain ⟨acc, h⟩ := held.2.1
    exact ⟨acc, by simpa using h⟩
  · intro name outside
    have different : name ≠ "q" := by simp_all
    simpa [State.update, different] using held.2.2 name outside

theorem OuterState.scratch (held : OuterState entry q s)
    (temporary : name = "av" ∨ name = "bv") : OuterState entry q (s.update name value) := by
  rcases temporary with rfl | rfl <;>
    refine ⟨by simpa using held.1, ?_, ?_⟩
  · obtain ⟨a, h⟩ := held.2.1; exact ⟨a, by simpa using h⟩
  · intro x outside
    have neq : x ≠ "av" := by simp_all
    simpa [State.update, neq] using held.2.2 x outside
  · obtain ⟨a, h⟩ := held.2.1; exact ⟨a, by simpa using h⟩
  · intro x outside
    have neq : x ≠ "bv" := by simp_all
    simpa [State.update, neq] using held.2.2 x outside

/-- The loader reads matrix cells and writes cells assigned to this thread. -/
structure TileAccess (entry : State) (q : Nat) (env : MemoryEnv) (ctx : Option ThreadContext)
    (matrices : OwnedMemory) (scratch : MemRef) (width : Nat) (key : ThreadKey) : Prop where
  leftEvaluates : ∀ s, OuterState entry q s → ∃ result, loadLeftGuard.eval s ctx = some result
  rightEvaluates : ∀ s, OuterState entry q s → ∃ result, loadRightGuard.eval s ctx = some result
  left : ∀ s, OuterState entry q s → loadLeftGuard.eval s ctx = some true → ∃ address cell,
    inputLeft.eval env s ctx = some address ∧ matrices address = some cell
  right : ∀ s, OuterState entry q s → loadRightGuard.eval s ctx = some true → ∃ address cell,
    inputRight.eval env s ctx = some address ∧ matrices address = some cell
  writeLeft : ∀ s, OuterState entry q s → ∃ address,
    sharedWriteLeft.eval env s ctx = some address ∧
    writerShares scratch width key address = scale.denominator
  writeRight : ∀ s, OuterState entry q s → ∃ address,
    sharedWriteRight.eval env s ctx = some address ∧
    writerShares scratch width key address = scale.denominator

theorem loadTile_derivation
    (access : TileAccess entry q env ctx matrices scratch width key) :
    Derives scale (barrierTable scratch width) key fs env ctx
      (BeforeLoad entry q scratch width key protocol matrices credits)
      loadTile
      (BeforeLoad entry q scratch width key protocol matrices credits) R := by
  let O := WriterPhase scratch width key protocol matrices credits
  let S := OuterState entry q
  change Derives _ _ _ _ _ _ _ (.seq (.ifThenElse loadLeftGuard (.read "av" inputLeft) (.assign "av" (.lit (.u8 0))))
    (.seq (.ifThenElse loadRightGuard (.read "bv" inputRight) (.assign "bv" (.lit (.u8 0)))) (.seq (.write sharedWriteLeft (.var "av"))
      (.write sharedWriteRight (.var "bv"))))) _ _
  apply Derives.seq (Q := and O (pure (fun s => S s ∧ ∃ av, s "av" = .u8 av)))
  · apply Derives.branch (fun s _ pre => access.leftEvaluates s pre.2)
    · apply Derives.read_preserving
      rintro s r ⟨⟨held, state⟩, guard⟩
      obtain ⟨address, cell, evaluates, found⟩ := access.left s state guard
      obtain ⟨actual, cellEq⟩ := held.matrix_readable found
      exact ⟨held.valid, address, actual, evaluates, cellEq, held.state,
        state.scratch (.inl rfl), actual.value, by simp⟩
    · apply Derives.pre Derives.assign
      rintro s r ⟨⟨held, state⟩, _⟩
      exact ⟨.u8 0, rfl, held.state, state.scratch (.inl rfl), 0, by simp⟩
  · apply Derives.seq (Q := and O (pure (fun s => S s ∧
        (∃ av, s "av" = .u8 av) ∧ ∃ bv, s "bv" = .u8 bv)))
    · apply Derives.branch (fun s _ pre => access.rightEvaluates s pre.2.1)
      · apply Derives.read_preserving
        rintro s r ⟨⟨held, state, av, avEq⟩, guard⟩
        obtain ⟨address, cell, evaluates, found⟩ := access.right s state guard
        obtain ⟨actual, cellEq⟩ := held.matrix_readable found
        exact ⟨held.valid, address, actual, evaluates, cellEq, held.state,
          state.scratch (.inr rfl), ⟨av, by simpa using avEq⟩, actual.value, by simp⟩
      · apply Derives.pre Derives.assign
        rintro s r ⟨⟨held, state, av, avEq⟩, _⟩
        exact ⟨.u8 0, rfl, held.state, state.scratch (.inr rfl),
          ⟨av, by simpa using avEq⟩, 0, by simp⟩
    · apply Derives.seq (Q := and O (pure (fun s => S s ∧ ∃ bv, s "bv" = .u8 bv)))
      · apply Derives.write_preserving
        rintro s r ⟨held, state, ⟨av, avEq⟩, bv⟩
        obtain ⟨address, evaluates, full⟩ := access.writeLeft s state
        obtain ⟨old, found⟩ := held.shared_writable full
        refine ⟨held.valid, address, old, av, evaluates, ?_, found,
          held.shared_write full, state, bv⟩
        simp [AExpr.eval, avEq, Value.localValue]
      · apply Derives.write_preserving
        rintro s r ⟨held, state, bv, bvEq⟩
        obtain ⟨address, evaluates, full⟩ := access.writeRight s state
        obtain ⟨old, found⟩ := held.shared_writable full
        refine ⟨held.valid, address, old, bv, evaluates, ?_, found,
          held.shared_write full, state⟩
        simp [AExpr.eval, bvEq, Value.localValue]

/-- Both barriers surround the inner loop; the next tile regains writer ownership. -/
theorem computeTile_derivation
    (positive : 0 < tile) (sizeBound : 2 * tile * tile < 2^64)
    (block : Fin (launchGrid m n tile).blockCount) (tid : Fin (tile * tile))
    (binding : env "shared" = some (.shared, scratch))
    (tileEq : entry "tile" = .u64 (BitVec.ofNat 64 tile))
    (rowEq : entry "localRow" = .u64 (BitVec.ofNat 64 (tid.val / tile)))
    (colEq : entry "localCol" = .u64 (BitVec.ofNat 64 (tid.val % tile)))
    (areaEq : entry "tileArea" = .u64 (BitVec.ofNat 64 (tile * tile))) :
    Derives scale (barrierTable scratch (tile * tile)) ⟨block.val, tid.val⟩ fs env
      (some ⟨launchGrid m n tile, ⟨block, tid⟩⟩)
      (and (WriterPhase scratch (tile * tile) ⟨block.val, tid.val⟩ (0 :: 1 :: protocol) matrices (credits + tile))
        (pure (OuterState entry q))) computeTile
      (and (WriterPhase scratch (tile * tile) ⟨block.val, tid.val⟩ protocol matrices credits)
        (pure (OuterState entry (q + 1)))) R := by
  change Derives _ _ _ _ _ _ _ (.seq (.barrier 0) (.seq (.assign "i" (.lit 0))
    (.seq accumulate (.seq (.barrier 1) (.assign "q" (.add (.var "q") (.lit 1))))))) _ _
  apply Derives.seq (thread_barrier (label := 0) (B := OuterState entry q))
  apply Derives.seq (Q := and
    (ReaderPhase scratch (tile * tile) ⟨block.val, tid.val⟩ (1 :: protocol) matrices (credits + tile))
    (pure (fun s => OuterState entry q s ∧ s "i" = .u64 0)))
  · apply Derives.pre Derives.assign
    rintro s r ⟨held, state⟩
    refine ⟨.u64 0, rfl, held.state, ?_, by simp⟩
    refine ⟨by simpa using state.1, ?_, ?_⟩
    · obtain ⟨acc, h⟩ := state.2.1; exact ⟨acc, by simpa using h⟩
    · intro name outside
      have different : name ≠ "i" := by simp_all
      simpa [State.update, different] using state.2.2 name outside
  · apply Derives.seq (Q := and
      (ReaderPhase scratch (tile * tile) ⟨block.val, tid.val⟩ (1 :: protocol) matrices credits)
      (pure (OuterState entry q)))
    · apply Derives.pointwise
      rintro s r ⟨held, state, counter⟩
      have step := accumulate_thread_derivation (fs := fs) (R := R) (credits := credits)
        (protocol := 1 :: protocol) (matrices := matrices) positive sizeBound block tid binding
        ((state.2.2 "tile" (by decide)).trans tileEq)
        ((state.2.2 "localRow" (by decide)).trans rowEq)
        ((state.2.2 "localCol" (by decide)).trans colEq)
        ((state.2.2 "tileArea" (by decide)).trans areaEq)
      refine Derives.consequence ?_ step ?_ (fun _ _ h => h)
      · rintro _ _ ⟨rfl, rfl⟩
        exact ⟨held, counter, state.2.1, fun _ _ => rfl⟩
      · rintro s' r' ⟨held', state'⟩
        exact ⟨held', state.inner state'⟩
    · apply Derives.seq (thread_barrier (label := 1) (B := OuterState entry q))
      apply Derives.pre Derives.assign
      rintro s r ⟨held, state⟩
      refine ⟨.u64 (BitVec.ofNat 64 (q + 1)), ?_, held.state, state.counter⟩
      simp [AExpr.eval, state.1, Value.localValue, Value.arithmetic, ArithmeticOp.evalUInt,
        BitVec.ofNat_add]

def tileProtocol : Nat → Protocol
  | 0 => []
  | count + 1 => 0 :: 1 :: tileProtocol count

theorem tileAccess_of_matrices
    (dimensions : ValidDimensions m n k tile)
    (block : Fin (launchGrid m n tile).blockCount) (tid : Fin (tile * tile))
    (iteration : q < tileCount k tile)
    (bindA : env "a" = some (.global, a)) (bindB : env "b" = some (.global, b))
    (bindShared : env "shared" = some (.shared, scratch))
    (tileEq : entry "tile" = .u64 (BitVec.ofNat 64 tile))
    (mEq : entry "m" = .u64 (BitVec.ofNat 64 m))
    (nEq : entry "n" = .u64 (BitVec.ofNat 64 n))
    (kEq : entry "k" = .u64 (BitVec.ofNat 64 k))
    (rowEq : entry "row" = .u64 (BitVec.ofNat 64 (outputRow n tile block.val tid.val)))
    (colEq : entry "col" = .u64 (BitVec.ofNat 64 (outputCol n tile block.val tid.val)))
    (localRowEq : entry "localRow" = .u64 (BitVec.ofNat 64 (tid.val / tile)))
    (localColEq : entry "localCol" = .u64 (BitVec.ofNat 64 (tid.val % tile)))
    (areaEq : entry "tileArea" = .u64 (BitVec.ofNat 64 (tile * tile)))
    (readA : ∀ index, index < m * k → ∃ cell,
      matrices ⟨.global, a, BitVec.ofNat 64 index, 0⟩ = some cell)
    (readB : ∀ index, index < k * n → ∃ cell,
      matrices ⟨.global, b, BitVec.ofNat 64 index, 0⟩ = some cell) :
    TileAccess entry q env (some ⟨launchGrid m n tile, ⟨block, tid⟩⟩)
      matrices scratch (tile * tile) ⟨block.val, tid.val⟩ := by
  have positive := dimensions.tilePositive
  have sizeBound := dimensions.sharedBound
  have coords := output_bounds dimensions block tid
  have rowBound := Nat.lt_trans coords.1 dimensions.rowsPaddedBound
  have colBound := Nat.lt_trans coords.2 dimensions.colsPaddedBound
  have mBound : m < 2^64 := Nat.lt_of_le_of_lt (Nat.le_add_right _ _) dimensions.rowsRoundBound
  have nBound : n < 2^64 := Nat.lt_of_le_of_lt (Nat.le_add_right _ _) dimensions.colsRoundBound
  have kBound : k < 2^64 := Nat.lt_of_le_of_lt (Nat.le_add_right _ _) dimensions.reductionRoundBound
  have lcBound := Nat.mod_lt tid.val positive
  have lrBound : tid.val / tile < tile := (Nat.div_lt_iff_lt_mul positive).mpr tid.isLt
  have leftK := Nat.lt_trans (flatten_bound iteration lcBound) dimensions.reductionPaddedBound
  have rightK := Nat.lt_trans (flatten_bound iteration lrBound) dimensions.reductionPaddedBound
  have widthPositive : 0 < tile * tile := Nat.mul_pos positive positive
  have size : 2 * (tile * tile) < 2^64 := by simpa [Nat.mul_assoc] using sizeBound
  have tidBound : tid.val < 2^64 := by have h := tid.isLt; omega
  have rightBound : tile * tile + tid.val < 2^64 := by have h := tid.isLt; omega
  have leftGuard (s : State) (state : OuterState entry q s) :
      loadLeftGuard.eval s (some ⟨launchGrid m n tile, ⟨block, tid⟩⟩) = some
        (decide (outputRow n tile block.val tid.val < m ∧ q * tile + tid.val % tile < k)) := by
    apply and_eval
    · apply less_eval (x := outputRow n tile block.val tid.val) (y := m) _ _ rowBound mBound
      · exact congrArg Value.localValue ((state.2.2 "row" (by decide)).trans rowEq)
      · exact congrArg Value.localValue ((state.2.2 "m" (by decide)).trans mEq)
    · apply less_eval (x := q * tile + tid.val % tile) (y := k) _ _ leftK kBound
      · have t := (state.2.2 "tile" (by decide)).trans tileEq
        have lc := (state.2.2 "localCol" (by decide)).trans localColEq
        change AExpr.eval s (.add (.mul (.var "q") (.var "tile")) (.var "localCol")) _ = _
        simp [AExpr.eval, state.1, t, lc, Value.arithmetic, ArithmeticOp.evalUInt, ← BitVec.ofNat_add, ← BitVec.ofNat_mul]
      · exact congrArg Value.localValue ((state.2.2 "k" (by decide)).trans kEq)
  have rightGuard (s : State) (state : OuterState entry q s) :
      loadRightGuard.eval s (some ⟨launchGrid m n tile, ⟨block, tid⟩⟩) = some
        (decide (q * tile + tid.val / tile < k ∧ outputCol n tile block.val tid.val < n)) := by
    apply and_eval
    · apply less_eval (x := q * tile + tid.val / tile) (y := k) _ _ rightK kBound
      · have t := (state.2.2 "tile" (by decide)).trans tileEq
        have lr := (state.2.2 "localRow" (by decide)).trans localRowEq
        change AExpr.eval s (.add (.mul (.var "q") (.var "tile")) (.var "localRow")) _ = _
        simp [AExpr.eval, state.1, t, lr, Value.arithmetic, ArithmeticOp.evalUInt, ← BitVec.ofNat_add, ← BitVec.ofNat_mul]
      · exact congrArg Value.localValue ((state.2.2 "k" (by decide)).trans kEq)
    · apply less_eval (x := outputCol n tile block.val tid.val) (y := n) _ _ colBound nBound
      · exact congrArg Value.localValue ((state.2.2 "col" (by decide)).trans colEq)
      · exact congrArg Value.localValue ((state.2.2 "n" (by decide)).trans nEq)
  constructor
  · intro s state; exact ⟨_, leftGuard s state⟩
  · intro s state; exact ⟨_, rightGuard s state⟩
  · intro s state guard
    rw [leftGuard s state] at guard
    have bounds := of_decide_eq_true (Option.some.inj guard)
    obtain ⟨cell, found⟩ := readA _ (flatten_bound bounds.1 bounds.2)
    refine ⟨_, cell, ?_, found⟩
    have row := (state.2.2 "row" (by decide)).trans rowEq
    have kval := (state.2.2 "k" (by decide)).trans kEq
    have tval := (state.2.2 "tile" (by decide)).trans tileEq
    have lc := (state.2.2 "localCol" (by decide)).trans localColEq
    change Location.eval ⟨"a", .add (.mul (.var "row") (.var "k"))
      (.add (.mul (.var "q") (.var "tile")) (.var "localCol"))⟩ env s _ = _
    simp [Location.eval, bindA, AExpr.eval, row, kval, tval, lc, state.1,
      Value.localValue, Value.arithmetic, ArithmeticOp.evalUInt, ← BitVec.ofNat_mul, ← BitVec.ofNat_add]
  · intro s state guard
    rw [rightGuard s state] at guard
    have bounds := of_decide_eq_true (Option.some.inj guard)
    obtain ⟨cell, found⟩ := readB _ (flatten_bound bounds.1 bounds.2)
    refine ⟨_, cell, ?_, found⟩
    have col := (state.2.2 "col" (by decide)).trans colEq
    have nval := (state.2.2 "n" (by decide)).trans nEq
    have tval := (state.2.2 "tile" (by decide)).trans tileEq
    have lr := (state.2.2 "localRow" (by decide)).trans localRowEq
    change Location.eval ⟨"b", .add (.mul (.add (.mul (.var "q") (.var "tile"))
      (.var "localRow")) (.var "n")) (.var "col")⟩ env s _ = _
    simp [Location.eval, bindB, AExpr.eval, col, nval, tval, lr, state.1,
      Value.localValue, Value.arithmetic, ArithmeticOp.evalUInt, ← BitVec.ofNat_mul, ← BitVec.ofNat_add]
  · intro s _
    refine ⟨⟨.shared, scratch, BitVec.ofNat 64 tid.val, block.val⟩, ?_, ?_⟩
    · change Location.eval ⟨"shared", .thread .inBlockThreadId⟩ env s _ = _
      simp [Location.eval, bindShared, AExpr.eval, ThreadContext.get]
    · apply shared_writable
      · refine ⟨rfl, rfl, rfl, ?_⟩
        simp only [BitVec.toNat_ofNat, Nat.mod_eq_of_lt tidBound]
        have h := tid.isLt; omega
      · simp [Nat.mod_eq_of_lt tidBound, Nat.mod_eq_of_lt tid.isLt]
  · intro s state
    refine ⟨⟨.shared, scratch, BitVec.ofNat 64 (tile * tile + tid.val), block.val⟩, ?_, ?_⟩
    · have area := (state.2.2 "tileArea" (by decide)).trans areaEq
      change Location.eval ⟨"shared", .add (.var "tileArea") (.thread .inBlockThreadId)⟩ env s _ = _
      simp [Location.eval, bindShared, AExpr.eval, area, ThreadContext.get,
        Value.localValue, Value.arithmetic, ArithmeticOp.evalUInt, ← BitVec.ofNat_add]
    · apply shared_writable
      · refine ⟨rfl, rfl, rfl, ?_⟩
        simp only [BitVec.toNat_ofNat, Nat.mod_eq_of_lt rightBound]
        have h := tid.isLt; omega
      · simp [Nat.mod_eq_of_lt rightBound, Nat.add_mod, Nat.mod_eq_of_lt tid.isLt]

private theorem reduction_guard (held : OuterState entry q s) (qBound : q ≤ tileCount k tile)
    (tileEq : entry "tile" = .u64 (BitVec.ofNat 64 tile))
    (kEq : entry "k" = .u64 (BitVec.ofNat 64 k))
    (positive : 0 < tile) (tileBound : tile < 2^64) (kBound : k + (tile - 1) < 2^64) :
    BExpr.eval s (.not (.le (ceilExpression (.var "k")) (.var "q"))) ctx =
      some (decide (q < tileCount k tile)) := by
  have countBound : tileCount k tile < 2^64 := Nat.lt_of_le_of_lt (Nat.div_le_self _ _) kBound
  have counterBound : q < 2^64 := Nat.lt_of_le_of_lt qBound countBound
  apply less_eval _ _ counterBound countBound
  · exact congrArg Value.localValue held.1
  · apply ceil_eval positive tileBound kBound
    · exact congrArg Value.localValue ((held.2.2 "k" (by decide)).trans kEq)
    · exact (held.2.2 "tile" (by decide)).trans tileEq

/-- The reduction loop consumes its finite protocol and exactly its loop credits. -/
theorem reduction_derivation
    (positive : 0 < tile) (sizeBound : 2 * tile * tile < 2^64) (kBound : k + (tile - 1) < 2^64)
    (block : Fin (launchGrid m n tile).blockCount) (tid : Fin (tile * tile))
    (binding : env "shared" = some (.shared, scratch))
    (tileEq : entry "tile" = .u64 (BitVec.ofNat 64 tile))
    (kEq : entry "k" = .u64 (BitVec.ofNat 64 k))
    (rowEq : entry "localRow" = .u64 (BitVec.ofNat 64 (tid.val / tile)))
    (colEq : entry "localCol" = .u64 (BitVec.ofNat 64 (tid.val % tile)))
    (areaEq : entry "tileArea" = .u64 (BitVec.ofNat 64 (tile * tile)))
    (access : ∀ q, q < tileCount k tile → TileAccess entry q env
      (some ⟨launchGrid m n tile, ⟨block, tid⟩⟩) matrices scratch (tile * tile) ⟨block.val, tid.val⟩) :
    Derives scale (barrierTable scratch (tile * tile)) ⟨block.val, tid.val⟩ fs env
      (some ⟨launchGrid m n tile, ⟨block, tid⟩⟩)
      (and (WriterPhase scratch (tile * tile) ⟨block.val, tid.val⟩
        (tileProtocol (tileCount k tile)) matrices ((tileCount k tile) * (tile + 1))) (pure (OuterState entry 0)))
      reduction
      (and (WriterPhase scratch (tile * tile) ⟨block.val, tid.val⟩ [] matrices 0)
        (pure (OuterState entry (tileCount k tile)))) R := by
  let count := tileCount k tile
  let O := fun q => WriterPhase scratch (tile * tile) ⟨block.val, tid.val⟩
    (tileProtocol (count - q)) matrices ((count - q) * (tile + 1))
  let J : Assertion := fun s r => ∃ q, q ≤ count ∧ O q s r ∧ OuterState entry q s
  let P : Assertion := fun s r => ∃ q, q < count ∧
    WriterPhase scratch (tile * tile) ⟨block.val, tid.val⟩
      (0 :: 1 :: tileProtocol (count - (q + 1))) matrices
      ((count - (q + 1)) * (tile + 1) + tile) s r ∧ OuterState entry q s
  have tileBound : tile < 2^64 := by
    have area : tile ≤ tile * tile := by simpa using Nat.mul_le_mul_left tile positive
    have twice : tile * tile ≤ 2 * tile * tile := by rw [Nat.mul_assoc]; omega
    omega
  have evals : ∀ s r, J s r → ∃ result,
      BExpr.eval s (.not (.le (ceilExpression (.var "k")) (.var "q")))
        (some ⟨launchGrid m n tile, ⟨block, tid⟩⟩) = some result := by
    rintro s r ⟨q, bound, _, state⟩
    exact ⟨_, reduction_guard state bound tileEq kEq positive tileBound kBound⟩
  have budget : Entails (and J (pure (fun s =>
      BExpr.eval s (.not (.le (ceilExpression (.var "k")) (.var "q")))
        (some ⟨launchGrid m n tile, ⟨block, tid⟩⟩) = some true)))
      (star scale (Assertion.owns (credit 1)) P) := by
    rintro s r ⟨⟨q, bound, held, state⟩, active⟩
    dsimp only [pure] at active
    rw [reduction_guard state bound tileEq kEq positive tileBound kBound] at active
    have iteration : q < count := of_decide_eq_true (Option.some.inj active)
    have remaining : count - q = (count - (q + 1)) + 1 := by omega
    have creditEq := held.credit_count
    change r.credits = (count - q) * (tile + 1) at creditEq
    rw [remaining, Nat.succ_mul] at creditEq
    apply supply_credit held.valid (by omega)
    refine ⟨q, iteration, ?_, state⟩
    have transferred := held.withCredits (r.credits - 1)
    change ThreadOwn _ _ _ _ _ _ _ _ _ at transferred
    rw [remaining, tileProtocol] at transferred
    have amount : r.credits - 1 = (count - (q + 1)) * (tile + 1) + tile := by omega
    simpa only [amount] using transferred
  have body : Derives scale (barrierTable scratch (tile * tile)) ⟨block.val, tid.val⟩ fs env
      (some ⟨launchGrid m n tile, ⟨block, tid⟩⟩) P (.seq loadTile computeTile) J R := by
    apply Derives.pointwise
    rintro s r ⟨q, iteration, held, state⟩
    have step := Derives.seq (loadTile_derivation (fs := fs) (R := R) (access q iteration))
      (computeTile_derivation (fs := fs) (R := R)
        (protocol := tileProtocol (count - (q + 1)))
        (credits := (count - (q + 1)) * (tile + 1))
        positive sizeBound block tid binding tileEq rowEq colEq areaEq)
    refine Derives.consequence ?_ step ?_ (fun _ _ h => h)
    · rintro _ _ ⟨rfl, rfl⟩; exact ⟨held, state⟩
    · rintro s' r' ⟨held', state'⟩
      exact ⟨q + 1, by omega, held', state'⟩
  change Derives _ _ _ _ _ _ _ (.whileDo (.not (.le (ceilExpression (.var "k"))
    (.var "q"))) (.seq loadTile computeTile)) _ _
  refine Derives.consequence ?_ (Derives.loop evals budget body) ?_ (fun _ _ h => h)
  · rintro s r ⟨held, state⟩; exact ⟨0, Nat.zero_le _, held, state⟩
  · rintro s r ⟨⟨q, bound, held, state⟩, inactive⟩
    dsimp only [pure] at inactive
    rw [reduction_guard state bound tileEq kEq positive tileBound kBound] at inactive
    have finish : ¬ q < count := of_decide_eq_false (Option.some.inj inactive)
    have equal : q = count := by omega
    subst q
    exact ⟨by simpa [O, tileProtocol] using held, state⟩


end CatenaLean.Stdlib.TiledMatmul
