import CatenaLean.Stdlib.TiledMatmul.Program
import CatenaLean.Stdlib.TiledMatmul.Proofs.Geometry
import CatenaLean.Stdlib.TiledMatmul.Proofs.Barriers

namespace CatenaLean.Stdlib.TiledMatmul

/-- The inner loop changes only its counter, accumulator, and two read temporaries. -/
def InnerState (entry : State) (i : Nat) (s : State) : Prop :=
  s "i" = .u64 (BitVec.ofNat 64 i) ∧
  (∃ acc, s "acc" = .u8 acc) ∧
  ∀ name, name ∉ ["i", "acc", "av", "bv"] → s name = entry name

private theorem InnerState.scratch (held : InnerState entry i s)
    (temporary : name = "av" ∨ name = "bv") :
    InnerState entry i (s.update name value) := by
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

/-- Address availability for all inner-loop iterations; byte values are unrestricted. -/
def InnerReads (entry : State) (tile : Nat) (env : MemoryEnv)
    (ctx : Option ThreadContext) (memory : OwnedMemory) : Prop :=
  ∀ s i, InnerState entry i s → i < tile →
    (∃ address cell, sharedLeft.eval env s ctx = some address ∧ memory address = some cell) ∧
    (∃ address cell, sharedRight.eval env s ctx = some address ∧ memory address = some cell)

/-- One iteration reads two shared bytes and preserves all permissions and tokens. -/
theorem accumulateBody_derivation {owned : Resource} {state : State}
    (valid : owned.Valid scale) (held : InnerState entry i state)
    (reads : InnerReads entry tile env ctx owned.memory) (iteration : i < tile) :
    Derives scale table thread fs env ctx
      (fun s r => s = state ∧ r = owned) accumulateBody
      (fun s r => InnerState entry (i + 1) s ∧ r = owned) R := by
  obtain ⟨a, av, leftEval, leftCell⟩ := (reads state i held iteration).1
  let s1 := state.update "av" (.u8 av.value)
  have held1 : InnerState entry i s1 := held.scratch (.inl rfl)
  obtain ⟨b, bv, rightEval, rightCell⟩ := (reads s1 i held1 iteration).2
  let s2 := s1.update "bv" (.u8 bv.value)
  have held2 : InnerState entry i s2 := held1.scratch (.inr rfl)
  obtain ⟨acc, accEq⟩ := held.2.1
  let nextAcc := acc + av.value * bv.value
  let s3 := s2.update "acc" (.u8 nextAcc)
  let s4 := s3.update "i" (.u64 (BitVec.ofNat 64 (i + 1)))
  change Derives _ _ _ _ _ _ _ (.seq (.read "av" sharedLeft)
    (.seq (.read "bv" sharedRight) (.seq (.assign "acc" _) (.assign "i" _)))) _ _
  apply Derives.seq (Q := fun s r => s = s1 ∧ r = owned)
    (Derives.read_owned valid leftCell leftEval)
  apply Derives.seq (Q := fun s r => s = s2 ∧ r = owned)
    (Derives.read_owned valid rightCell rightEval)
  apply Derives.seq (Q := fun s r => s = s3 ∧ r = owned)
  · apply Derives.pre Derives.assign
    rintro s r ⟨rfl, rfl⟩
    refine ⟨.u8 nextAcc, ?_, rfl, rfl⟩
    change AExpr.eval s2 (.add (.var "acc") (.mul (.var "av") (.var "bv"))) ctx = _
    simp [AExpr.eval, s2, s1, State.update, accEq, Value.localValue,
      Value.arithmetic, ArithmeticOp.evalUInt, nextAcc]
  · apply Derives.pre Derives.assign
    rintro s r ⟨rfl, rfl⟩
    refine ⟨.u64 (BitVec.ofNat 64 (i + 1)), ?_, ?_, rfl⟩
    · change AExpr.eval s3 (.add (.var "i") (.lit 1)) ctx = _
      simp [AExpr.eval, s3, s2, s1, State.update, held.1, Value.localValue,
        Value.arithmetic, ArithmeticOp.evalUInt, BitVec.ofNat_add]
    · refine ⟨by simp, ⟨nextAcc, by simp [s3]⟩, ?_⟩
      intro x outside
      have ni : x ≠ "i" := by simp_all
      have na : x ≠ "acc" := by simp_all
      simpa [s3, State.update, ni, na] using held2.2.2 x outside

private theorem inner_guard (held : InnerState entry i s) (bound : i ≤ tile)
    (tileEq : entry "tile" = .u64 (BitVec.ofNat 64 tile)) (tileBound : tile < 2^64) :
    BExpr.eval s (.not (.le (.var "tile") (.var "i"))) ctx = some (decide (i < tile)) := by
  have tileState := held.2.2 "tile" (by decide)
  have iBound : i < 2^64 := Nat.lt_of_le_of_lt bound tileBound
  simp [BExpr.eval, AExpr.eval, held.1, tileState, tileEq, Value.localValue,
    Value.le, Nat.mod_eq_of_lt tileBound, Nat.mod_eq_of_lt iBound]
  by_cases h : i < tile
  · have h' : ¬ tile ≤ i := by omega
    simp [h, h']
  · have h' : tile ≤ i := by omega
    simp [h, h']

/-- The complete inner loop terminates and preserves memory and barrier tokens. -/
theorem accumulate_derivation {owned : Resource}
    (valid : owned.Valid scale) (reads : InnerReads entry tile env ctx owned.memory)
    (tileEq : entry "tile" = .u64 (BitVec.ofNat 64 tile)) (tileBound : tile < 2^64) :
    Derives scale table thread fs env ctx
      (fun s r => InnerState entry 0 s ∧ r = {owned with credits := owned.credits + tile})
      accumulate (fun s r => InnerState entry tile s ∧ r = owned) R := by
  let J : Assertion := fun s r => ∃ i, i ≤ tile ∧ InnerState entry i s ∧
    r = {owned with credits := owned.credits + (tile - i)}
  let P : Assertion := fun s r => ∃ i, i < tile ∧ InnerState entry i s ∧
    r = {owned with credits := owned.credits + (tile - (i + 1))}
  have evaluates : ∀ s r, J s r → ∃ result,
      BExpr.eval s (.not (.le (.var "tile") (.var "i"))) ctx = some result := by
    rintro s r ⟨i, bound, held, _⟩
    exact ⟨_, inner_guard held bound tileEq tileBound⟩
  have budget : Entails (and J (pure (fun s =>
      BExpr.eval s (.not (.le (.var "tile") (.var "i"))) ctx = some true)))
      (star scale (Assertion.owns (credit 1)) P) := by
    rintro s r ⟨⟨i, bound, held, rfl⟩, active⟩
    have guard := inner_guard (ctx := ctx) held bound tileEq tileBound
    dsimp only [pure] at active
    rw [guard] at active
    have iteration : i < tile := of_decide_eq_true (Option.some.inj active)
    apply supply_credit (Resource.valid_credits valid _) (by dsimp; omega)
    refine ⟨i, iteration, held, ?_⟩
    congr 1
    dsimp
    omega
  have body : Derives scale table thread fs env ctx P accumulateBody J R := by
    apply Derives.pointwise
    rintro s r ⟨i, iteration, held, rfl⟩
    have step := accumulateBody_derivation (table := table) (thread := thread) (fs := fs)
      (R := R) (Resource.valid_credits valid (owned.credits + (tile - (i + 1)))) held reads iteration
    refine Derives.consequence (fun _ _ h => h) step ?_ (fun _ _ h => h)
    rintro s r ⟨next, rfl⟩
    exact ⟨i + 1, by omega, next, rfl⟩
  change Derives _ _ _ _ _ _ _ (.whileDo (.not (.le (.var "tile") (.var "i"))) accumulateBody) _ _
  refine Derives.consequence ?_ (Derives.loop evaluates budget body) ?_ (fun _ _ h => h)
  · rintro s r ⟨held, rfl⟩
    exact ⟨0, Nat.zero_le _, held, rfl⟩
  · rintro s r ⟨⟨i, bound, held, rfl⟩, inactive⟩
    have guard := inner_guard (ctx := ctx) held bound tileEq tileBound
    dsimp only [pure] at inactive
    rw [guard] at inactive
    have finish : ¬ i < tile := of_decide_eq_false (Option.some.inj inactive)
    have equal : i = tile := by omega
    subst i
    exact ⟨held, by simp⟩

/-- Read-phase ownership supplies every address used by the inner loop. -/
theorem innerReads_of_shared {memory : OwnedMemory} (positive : 0 < tile) (sizeBound : 2 * tile * tile < 2^64)
    (block : Fin (launchGrid m n tile).blockCount) (tid : Fin (tile * tile))
    (binding : env "shared" = some (.shared, scratch))
    (tileEq : entry "tile" = .u64 (BitVec.ofNat 64 tile))
    (rowEq : entry "localRow" = .u64 (BitVec.ofNat 64 (tid.val / tile)))
    (colEq : entry "localCol" = .u64 (BitVec.ofNat 64 (tid.val % tile)))
    (areaEq : entry "tileArea" = .u64 (BitVec.ofNat 64 (tile * tile)))
    (available : ∀ address, InShared scratch (tile * tile) ⟨block.val, tid.val⟩ address →
      ∃ cell, memory address = some cell) :
    InnerReads entry tile env (some ⟨launchGrid m n tile, ⟨block, tid⟩⟩) memory := by
  intro s i held iteration
  have bounds := shared_access_bounds positive tid i iteration
  have hsTile := (held.2.2 "tile" (by decide)).trans tileEq
  have hsRow := (held.2.2 "localRow" (by decide)).trans rowEq
  have hsCol := (held.2.2 "localCol" (by decide)).trans colEq
  have hsArea := (held.2.2 "tileArea" (by decide)).trans areaEq
  let left : Address := ⟨.shared, scratch, BitVec.ofNat 64 (tid.val / tile * tile + i), block.val⟩
  let right : Address := ⟨.shared, scratch,
    BitVec.ofNat 64 (tile * tile + (i * tile + tid.val % tile)), block.val⟩
  have areaBound : tile * tile ≤ 2 * tile * tile := by rw [Nat.mul_assoc]; omega
  have leftBound : tid.val / tile * tile + i < 2^64 := by omega
  have rightBound : tile * tile + (i * tile + tid.val % tile) < 2^64 := by omega
  have leftInside : InShared scratch (tile * tile) ⟨block.val, tid.val⟩ left := by
    refine ⟨rfl, rfl, rfl, ?_⟩
    dsimp [left]
    rw [BitVec.toNat_ofNat, Nat.mod_eq_of_lt leftBound]
    omega
  have rightInside : InShared scratch (tile * tile) ⟨block.val, tid.val⟩ right := by
    refine ⟨rfl, rfl, rfl, ?_⟩
    dsimp [right]
    rw [BitVec.toNat_ofNat, Nat.mod_eq_of_lt rightBound]
    simpa [Nat.mul_assoc] using bounds.2.2.2
  obtain ⟨av, ha⟩ := available left leftInside
  obtain ⟨bv, hb⟩ := available right rightInside
  constructor
  · refine ⟨left, av, ?_, ha⟩
    change Location.eval ⟨"shared", .add (.mul (.var "localRow") (.var "tile")) (.var "i")⟩ env s _ = _
    simp [Location.eval, binding, AExpr.eval, hsRow, hsTile, held.1, Value.localValue,
      Value.arithmetic, ArithmeticOp.evalUInt, ← BitVec.ofNat_mul, ← BitVec.ofNat_add, left]
  · refine ⟨right, bv, ?_, hb⟩
    change Location.eval ⟨"shared", .add (.var "tileArea")
      (.add (.mul (.var "i") (.var "tile")) (.var "localCol"))⟩ env s _ = _
    simp [Location.eval, binding, AExpr.eval, hsArea, hsTile, hsCol, held.1, Value.localValue,
      Value.arithmetic, ArithmeticOp.evalUInt, ← BitVec.ofNat_mul, ← BitVec.ofNat_add, right]

/-- The inner-loop certificate follows from the barrier's reader permissions,
even when the thread also retains unrelated matrix permissions. -/
theorem accumulate_shared_derivation {owned : Resource}
    (positive : 0 < tile) (sizeBound : 2 * tile * tile < 2^64)
    (block : Fin (launchGrid m n tile).blockCount) (tid : Fin (tile * tile))
    (binding : env "shared" = some (.shared, scratch))
    (tileEq : entry "tile" = .u64 (BitVec.ofNat 64 tile))
    (rowEq : entry "localRow" = .u64 (BitVec.ofNat 64 (tid.val / tile)))
    (colEq : entry "localCol" = .u64 (BitVec.ofNat 64 (tid.val % tile)))
    (areaEq : entry "tileArea" = .u64 (BitVec.ofNat 64 (tile * tile)))
    (valid : owned.Valid scale)
    (shared : OwnedMemory.HasShares (readerShares scratch (tile * tile) ⟨block.val, tid.val⟩) sharedMemory)
    (joined : OwnedMemory.Join scale sharedMemory retained owned.memory) :
    Derives scale (barrierTable scratch (tile * tile)) ⟨block.val, tid.val⟩ fs env
      (some ⟨launchGrid m n tile, ⟨block, tid⟩⟩)
      (fun s r => InnerState entry 0 s ∧ r = {owned with credits := owned.credits + tile})
      accumulate (fun s r => InnerState entry tile s ∧ r = owned) R := by
  apply accumulate_derivation valid
  · apply innerReads_of_shared positive sizeBound block tid binding tileEq rowEq colEq areaEq
    intro address inside
    obtain ⟨cell, found⟩ := shared.readable (shared_readable inside)
    have pair := joined address
    rw [found] at pair
    obtain ⟨combined, found, _⟩ := CellJoin.left_value pair
    exact ⟨combined, found⟩
  · exact tileEq
  · have area : tile ≤ tile * tile := by
      simpa using Nat.mul_le_mul_left tile positive
    have twice : tile * tile ≤ 2 * tile * tile := by rw [Nat.mul_assoc]; omega
    omega

/-- Accumulation step i: readable shared tiles, a typed accumulator, and remaining credits. -/
abbrev Accumulating (entry : State) (i : Nat) (scratch : MemRef) (width : Nat) (key : ThreadKey)
    (protocol : Protocol) (matrices : OwnedMemory) (credits : Nat) : Assertion :=
  and (ReaderPhase scratch width key protocol matrices credits) (pure (InnerState entry i))

/-- The inner loop leaves the thread ready for the second barrier. -/
theorem accumulate_thread_derivation
    (positive : 0 < tile) (sizeBound : 2 * tile * tile < 2^64)
    (block : Fin (launchGrid m n tile).blockCount) (tid : Fin (tile * tile))
    (binding : env "shared" = some (.shared, scratch))
    (tileEq : entry "tile" = .u64 (BitVec.ofNat 64 tile))
    (rowEq : entry "localRow" = .u64 (BitVec.ofNat 64 (tid.val / tile)))
    (colEq : entry "localCol" = .u64 (BitVec.ofNat 64 (tid.val % tile)))
    (areaEq : entry "tileArea" = .u64 (BitVec.ofNat 64 (tile * tile))) :
    Derives scale (barrierTable scratch (tile * tile)) ⟨block.val, tid.val⟩ fs env
      (some ⟨launchGrid m n tile, ⟨block, tid⟩⟩)
      (Accumulating entry 0 scratch (tile * tile) ⟨block.val, tid.val⟩ protocol matrices (credits + tile))
      accumulate
      (Accumulating entry tile scratch (tile * tile) ⟨block.val, tid.val⟩ protocol matrices credits) R := by
  apply Derives.pointwise
  rintro s r ⟨held, state⟩
  let base := {r with credits := credits}
  obtain ⟨shared, shape, joined⟩ := held.memory_parts
  have count := held.credit_count
  have restored : {base with credits := base.credits + tile} = r := by
    dsimp [base]
    rw [← count]
  have proof := accumulate_shared_derivation (fs := fs) (R := R) positive sizeBound block tid
    binding tileEq rowEq colEq areaEq (owned := base)
    (Resource.valid_credits held.valid credits) shape joined
  refine Derives.consequence ?_ proof ?_ (fun _ _ h => h)
  · rintro _ _ ⟨rfl, rfl⟩
    exact ⟨state, restored.symm⟩
  · rintro s' r' ⟨state', rfl⟩
    exact ⟨(held.withCredits credits).state, state'⟩


end CatenaLean.Stdlib.TiledMatmul
