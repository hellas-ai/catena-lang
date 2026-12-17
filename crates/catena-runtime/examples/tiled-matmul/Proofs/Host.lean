import Program

namespace CatenaLean.RuntimeExamples.TiledMatmul
open Certification Stdlib.TiledMatmul
set_option maxRecDepth 4096
set_option maxHeartbeats 1000000
set_option linter.unusedSimpArgs false


/-- Full matrix ownership, no outstanding tokens, and exhausted loop credits.
The contents are unconstrained: this is not a numerical correctness assertion. -/
def matrixPost (a b c : MemRef) (m n k : Nat) : Assertion := fun _ r =>
  MatrixOwnership a b c m n k r ∧ r.TokenFree ∧ r.credits = 0

theorem launch_derivation (dimensions : ValidDimensions m n k tile)
    (separateA : c ≠ a) (separateB : c ≠ b)
    (bindA : env "a" = some (.global, a)) (bindB : env "b" = some (.global, b))
    (bindC : env "c" = some (.global, c))
    (mEq : state "m" = .u64 (BitVec.ofNat 64 m))
    (tileEq : state "tile" = .u64 (BitVec.ofNat 64 tile))
    (nEq : state "n" = .u64 (BitVec.ofNat 64 n))
    (kEq : state "k" = .u64 (BitVec.ofNat 64 k))
    (gridEq : state "g" = .grid (launchGrid m n tile)) (bytes : Address → BitVec 8) :
    HostDerives scale fs env
      (fun s r => s = state ∧ r = initialResource a b c m n k tile bytes)
      (.parallelFor "g" kernelBody [⟨"shared", .mul (.lit 2) (.mul (.var "tile") (.var "tile"))⟩])
      (matrixPost a b c m n k) R := by
  apply HostDerives.allocatedParallelFor
  refine ⟨by decide, ?_⟩
  rintro s owned ⟨rfl, rfl⟩
  have sizeBound : 2 * (tile * tile) < 2^64 := by
    simpa only [Nat.mul_assoc] using dimensions.sharedBound
  refine ⟨launchGrid m n tile, [("shared", 2 * (tile * tile))], gridEq,
    launchGrid_bounded dimensions, ?_, by simp, ?_⟩
  · simp [SharedDecl.evaluate, AExpr.eval, tileEq, Value.localValue, Value.arithmetic, ArithmeticOp.evalUInt,
      ← BitVec.ofNat_mul, Nat.mod_eq_of_lt sizeBound]
  · intro layout matching _ initial
    have count : layout.regions.length = 1 := by
      simpa using congrArg List.length matching.1
    obtain ⟨region, regions⟩ := List.length_eq_one_iff.mp count
    rcases region with ⟨name, scratch, size⟩
    have equal : name = "shared" ∧ size = 2 * (tile * tile) := by
      simpa only [regions, List.map_cons, List.map_nil, List.cons.injEq, Prod.mk.injEq, and_true] using matching.1
    rcases equal with ⟨rfl, rfl⟩
    have cells : layout.cells (launchGrid m n tile) = scratchCells scratch (launchGrid m n tile) := by
      simp [SharedLayout.cells, regions, scratchCells, launchGrid]
    have ba : layout.memories env "a" = some (.global, a) := by
      simpa [SharedLayout.memories, regions, MemoryEnv.bind] using bindA
    have bb : layout.memories env "b" = some (.global, b) := by
      simpa [SharedLayout.memories, regions, MemoryEnv.bind] using bindB
    have bc : layout.memories env "c" = some (.global, c) := by
      simpa [SharedLayout.memories, regions, MemoryEnv.bind] using bindC
    have bs : layout.memories env "shared" = some (.shared, scratch) := by
      simp [SharedLayout.memories, regions, MemoryEnv.bind]
    simpa only [cells, matrixPost] using kernel_certificate (fs := fs) dimensions separateA separateB
      ⟨ba, bb, bc, bs, mEq, tileEq, nEq, kEq⟩ bytes initial


-- Refer to the successful branch without defining a second executable body.
private def successBody : Stmt :=
  match program.body with
  | .ifThenElse _ (.ifThenElse _ yes _) _ => yes
  | _ => .skip

theorem checked_dimensions (m n k tile : Nat)
    (hm : 0 < m ∧ m ≤ 2147483647) (hn : 0 < n ∧ n ≤ 2147483647)
    (hk : 0 < k ∧ k ≤ 2147483647) (ht : 0 < tile ∧ tile ≤ 2147483647) :
    ValidDimensions m n k tile := by
  have rounded (x : Nat) (hx : x ≤ 2147483647) : x + (tile - 1) ≤ 4294967294 := by omega
  have padded (x : Nat) (hx : x ≤ 2147483647) : paddedSize x tile ≤ 4294967294 :=
    Nat.le_trans (Nat.div_mul_le_self _ _) (rounded x hx)
  have grid := Nat.mul_le_mul (padded m hm.2) (padded n hn.2)
  have a := Nat.mul_le_mul hm.2 hk.2
  have b := Nat.mul_le_mul hk.2 hn.2
  have c := Nat.mul_le_mul hm.2 hn.2
  have shared := Nat.mul_le_mul ht.2 ht.2
  constructor
  · exact hm.1
  · exact hn.1
  · exact hk.1
  · exact ht.1
  · have := rounded m hm.2; omega
  · have := rounded n hn.2; omega
  · have := rounded k hk.2; omega
  · unfold threadCount; omega
  · have := padded k hk.2; omega
  · omega
  · omega
  · omega
  · rw [Nat.mul_assoc]; omega

theorem argument_resource (a b c : MemRef) (m n k tile : BitVec 64) (bytes : Address → BitVec 8) :
    (arguments ⟨a, m.toNat*k.toNat⟩ ⟨b, k.toNat*n.toNat⟩ ⟨c, m.toNat*n.toNat⟩ m n k tile).ownedResource
      scale bytes (loopCredits m.toNat n.toNat k.toNat tile.toNat) =
      initialResource a b c m.toNat n.toNat k.toNat tile.toNat bytes := by
  simp [arguments, ABIArguments.ownedResource, ABIArguments.memories, Values.toList,
    Value.ofTyped, Mem.cells, initialResource, globalCells, matrixCells, Resource.allocate, Resource.empty]

-- Frame the caller's store across the launch; kernel locals do not modify it.
theorem launch_preserves_store (command : Stmt) (unchanged : modified command = [])
    (proof : HostDerives Stdlib.TiledMatmul.scale fs env P command Q
    (fun _ _ => False)) (valid : owned.Valid Stdlib.TiledMatmul.scale) (held : P state owned) :
    HostDerives Stdlib.TiledMatmul.scale fs env (fun s r => s = state ∧ r = owned) command
      (fun s r => s = state ∧ Q s r) (fun _ _ => False) := by
  have stable : Stable (modified command) (fun s r => s = state ∧ r = Resource.empty) := by
    intro s s' r same h
    have eq : s = s' := funext (fun x => same x (by simp [unchanged]))
    simpa [← eq] using h
  apply HostDerives.consequence ?_ (HostDerives.frame stable proof) ?_ ?_
  · rintro s r ⟨rfl, rfl⟩
    exact ⟨_, Resource.empty, Resource.join_empty valid, held, rfl, rfl⟩
  · rintro s r ⟨part, frame, joined, post, rfl, rfl⟩
    have eq := Resource.join_unique joined (Resource.join_empty joined.leftValid)
    exact ⟨rfl, eq ▸ post⟩
  · rintro vs r ⟨_, _, _, impossible, _⟩
    exact impossible.elim

/-- The existing grid primitive carries no memory effects; frame all ABI resources. -/
theorem make_grid (grid : Grid) (bounded : grid.Bounded)
    (blocks : blocksExpr.eval state none = some (.u64 (BitVec.ofNat 64 grid.blockCount)))
    (threads : threadsExpr.eval state none = some (.u64 (BitVec.ofNat 64 grid.threadsPerBlock)))
    (valid : owned.Valid scale) :
    HostDerives scale Stdlib.functions env
      (fun s r => s = state ∧ r = owned)
      (.call ["g"] "grid.make" [blocksExpr, threadsExpr])
      (fun s r => s = state.update "g" (.grid grid) ∧ r = owned) R := by
  have bounds : grid.blockCount < 2^64 ∧ grid.threadsPerBlock < 2^64 := by
    have h := bounded
    simp only [Grid.Bounded, Grid.valid, Bool.and_eq_true, decide_eq_true_eq] at h
    have b := Nat.mul_le_mul_left grid.blockCount h.1.2
    have t := Nat.mul_le_mul_right grid.threadsPerBlock h.1.1
    simp only [Nat.mul_one, Nat.one_mul] at b t
    constructor <;> omega
  let inputs : InputValues Stdlib.makeGrid.signature :=
    .cons (BitVec.ofNat 64 grid.blockCount) (.cons (BitVec.ofNat 64 grid.threadsPerBlock) .nil)
  have call : Derives scale (fun _ => False) ⟨0, 0⟩ Stdlib.functions env none
      (fun s r => s = state ∧ r = Resource.empty)
      (.call ["g"] "grid.make" [blocksExpr, threadsExpr])
      (fun s r => s = state.update "g" (.grid grid) ∧ r = Resource.empty)
      (fun _ _ => False) := by
    apply Derives.pre (Derives.call (f := Stdlib.makeGrid) (prior := Stdlib.functions.tail) rfl)
    rintro s r ⟨rfl, rfl⟩
    refine ⟨inputs, ?_, ?_, ?_⟩
    · simp [inputs, evalArgs, blocks, threads, Values.toList, Value.ofTyped]
    · change (Grid.mk (BitVec.ofNat 64 grid.blockCount).toNat
          (BitVec.ofNat 64 grid.threadsPerBlock).toNat).Bounded ∧ _
      simpa [Nat.mod_eq_of_lt bounds.1, Nat.mod_eq_of_lt bounds.2] using And.intro bounded (Eq.refl Resource.empty)
    · intro outputs r post
      cases outputs with | cons g rest =>
        cases rest
        have eq : g = grid := by
          have h := post.1
          change g.blockCount = (BitVec.ofNat 64 grid.blockCount).toNat ∧ g.threadsPerBlock = (BitVec.ofNat 64 grid.threadsPerBlock).toNat ∧ _ at h
          simp only [BitVec.toNat_ofNat, Nat.mod_eq_of_lt bounds.1, Nat.mod_eq_of_lt bounds.2] at h
          cases g; cases grid; simp_all
        subst g
        exact ⟨rfl, post.2⟩
  have framed := Derives.frame (c := .call ["g"] "grid.make" [blocksExpr, threadsExpr])
    (F := fun _ r => r = owned) (fun _ _ _ _ h => h) (Or.inl trivial) call
  apply HostDerives.sequential (c := .call ["g"] "grid.make" [blocksExpr, threadsExpr]) trivial
  apply Derives.consequence ?_ framed ?_ ?_
  · rintro s r ⟨rfl, rfl⟩
    exact ⟨_, _, Resource.join_comm (Resource.join_empty valid), ⟨rfl, rfl⟩, rfl⟩
  · rintro s r ⟨a, b, join, ⟨eq, rfl⟩, rfl⟩
    exact ⟨eq, Resource.join_unique join (Resource.join_comm (Resource.join_empty valid))⟩
  · rintro _ _ ⟨_, _, _, impossible, _⟩; exact impossible.elim

theorem success (a b c : MemRef) (m n k tile : BitVec 64)
    (dimensions : ValidDimensions m.toNat n.toNat k.toNat tile.toNat)
    (range : (0 < m.toNat ∧ m.toNat ≤ 2147483647) ∧
      (0 < n.toNat ∧ n.toNat ≤ 2147483647) ∧ (0 < k.toNat ∧ k.toNat ≤ 2147483647) ∧
      (0 < tile.toNat ∧ tile.toNat ≤ 2147483647))
    (ca : c ≠ a) (cb : c ≠ b) (bytes : Address → BitVec 8) :
    let args := arguments ⟨a, m.toNat*k.toNat⟩ ⟨b, k.toNat*n.toNat⟩ ⟨c, m.toNat*n.toNat⟩ m n k tile
    ProgramValidity Stdlib.functions (MemoryEnv.bindArgs program.parameters args.values.toList) none
      successBody (args.initialState bytes) (post args) := by
  dsimp only
  let args := arguments ⟨a, m.toNat*k.toNat⟩ ⟨b, k.toNat*n.toNat⟩ ⟨c, m.toNat*n.toNat⟩ m n k tile
  let owned := initialResource a b c m.toNat n.toNat k.toNat tile.toNat bytes
  let env := MemoryEnv.bindArgs program.parameters args.values.toList
  let grid := launchGrid m.toNat n.toNat tile.toNat
  let caller := args.store.update "g" (.grid grid)
  have launch : HostDerives scale Stdlib.functions env
      (fun s r => s = caller ∧ r = owned) (.parallelFor "g" kernelBody
        [⟨"shared", .mul (.lit 2) (.mul (.var "tile") (.var "tile"))⟩])
      (fun s r => s = caller ∧ matrixPost a b c m.toNat n.toNat k.toNat s r) (fun _ _ => False) := by
    apply launch_preserves_store _ rfl
      (P := fun s r => s = caller ∧ r = owned)
      (valid := initialResource_valid) (held := ⟨rfl, rfl⟩)
    apply launch_derivation (tile := tile.toNat) (bytes := bytes) dimensions ca cb <;>
      simp [env, args, arguments, program, caller, grid, ABIArguments.store, Values.toList,
        Value.ofTyped, MemoryEnv.bindArgs, MemoryEnv.bind, Value.memoryBinding,
        State.bind, State.update, Value.localValue]
  have proof : HostDerives scale Stdlib.functions env
      (fun s r => s = args.store ∧ r = owned) successBody (fun _ _ => False)
      (fun vs r => vs = [.u64 0, .mem ⟨c, m.toNat*n.toNat⟩] ∧
        matrixPost a b c m.toNat n.toNat k.toNat caller r) := by
    dsimp only [successBody, program]
    apply HostDerives.seq (make_grid grid (launchGrid_bounded dimensions) ?_ ?_ initialResource_valid)
    · apply HostDerives.seq (HostDerives.consequence (fun _ _ h => h) launch
        (fun _ _ h => h) (fun _ _ h => h.elim))
      apply HostDerives.sequential (c := .ret [.lit (.u64 0), .var "c"]) trivial
      apply Derives.pre Derives.ret
      rintro s r ⟨rfl, h⟩
      refine ⟨[.u64 0, .mem ⟨c, m.toNat*n.toNat⟩], ?_, rfl, h⟩
      simp [evalArgs, AExpr.eval, caller, args, arguments, program, ABIArguments.store,
        Values.toList, Value.ofTyped, State.bind, State.update, Value.localValue]
    · have row := ceil_eval (ctx := none) dimensions.tilePositive tile.isLt dimensions.rowsRoundBound
        (expression := .var "m") (state := args.store) (by
          simp [AExpr.eval, args, arguments, program, ABIArguments.store, Values.toList, Value.ofTyped,
            State.bind, State.update, Value.localValue]) (by
          simp [args, arguments, program, ABIArguments.store, Values.toList, Value.ofTyped, State.bind, State.update])
      have col := ceil_eval (ctx := none) dimensions.tilePositive tile.isLt dimensions.colsRoundBound
        (expression := .var "n") (state := args.store) (by
          simp [AExpr.eval, args, arguments, program, ABIArguments.store, Values.toList, Value.ofTyped,
            State.bind, State.update, Value.localValue]) (by
          simp [args, arguments, program, ABIArguments.store, Values.toList, Value.ofTyped, State.bind, State.update])
      change (AExpr.mul (ceilExpression (.var "m")) (ceilExpression (.var "n"))).eval _ _ = _
      change ((ceilExpression (.var "m")).eval args.store none >>= fun x =>
        (ceilExpression (.var "n")).eval args.store none >>= fun y => Value.arithmetic .mul x y) = _
      rw [row, col]
      simp [Value.arithmetic, ArithmeticOp.evalUInt, grid, launchGrid, BitVec.ofNat_mul]
    · simp [AExpr.eval, args, arguments, program, ABIArguments.store, Values.toList, Value.ofTyped,
        State.bind, State.update, Value.localValue, Value.arithmetic, ArithmeticOp.evalUInt,
        grid, launchGrid, BitVec.ofNat_mul]
  have realizes := args.ownedResource_realizes (scale := scale) (bytes := bytes)
    (credits := loopCredits m.toNat n.toNat k.toNat tile.toNat)
  rw [argument_resource] at realizes
  apply ProgramValidity.of_command proof initialResource_valid
    (by simp [owned, initialResource, Resource.TokenFree, Resource.empty, Resource.allocate])
    realizes ⟨rfl, rfl⟩
  intro result resource heap valid concrete outcome
  cases result with
  | normal _ => exact outcome.elim
  | returned vs =>
    obtain ⟨rfl, ⟨values, memory⟩, tokens, _⟩ := outcome
    refine ⟨?_, _, _, _, m, n, k, tile, rfl, ?_⟩
    case refine_2 => simp [accepts, range.1, range.2.1, range.2.2.1, range.2.2.2]
    refine ⟨_, rfl, scale, resource, valid, concrete, tokens, ?_⟩
    intro address member
    have belongs : address ∈ globalCells a b c m.toNat n.toNat k.toNat := by
      simpa [args, arguments, ABIArguments.memories, Values.toList, Value.ofTyped,
        Mem.cells, globalCells, matrixCells] using member
    exact ⟨values address, by simp [memory, Resource.allocate, belongs]⟩


theorem program_derivation (args : ABIArguments program.parameters) (initial : InitialState)
    (pre : ABI.precondition program.parameters args initial) :
    ProgramValidity program.toProgram.functions
      (MemoryEnv.bindArgs program.parameters args.values.toList)
      program.toProgram.context program.toProgram.body initial (post args) := by
  revert args initial
  rintro ⟨values⟩ initial ⟨wellFormed, bytes, rfl⟩
  cases values with | cons a rest =>
   cases rest with | cons b rest =>
    cases rest with | cons c rest =>
     cases rest with | cons m rest =>
      cases rest with | cons n rest =>
       cases rest with | cons k rest =>
        cases rest with | cons tile rest =>
         cases rest
         have bound (mem : Mem) (member : mem ∈ [a, b, c]) : mem.byteLength < 2^64 :=
           wellFormed.2.2.1 mem member
         have ab := bound a (by simp)
         have bb := bound b (by simp)
         have cb := bound c (by simp)
         have reject (bad : accepts a b c m n k tile = false) : ProgramValidity Stdlib.functions
             (MemoryEnv.bindArgs program.parameters (arguments a b c m n k tile).values.toList) none
             (.ret [.lit (.u64 1), .var "c"])
             ((arguments a b c m n k tile).initialState bytes) (post (arguments a b c m n k tile)) := by
           apply ProgramValidity.abi_return (arguments a b c m n k tile) bytes (values := [.u64 1, .mem c])
           · simp [evalArgs, AExpr.eval, arguments, program, ABIArguments.store,
               Values.toList, Value.ofTyped, State.bind, State.update, Value.localValue]
           · intro heap returned
             exact ⟨returned, a, b, c, m, n, k, tile, rfl, by simp [bad]⟩
         change ProgramValidity _ _ _ (.ifThenElse _ _ _) _ _
         apply ProgramValidity.branch
         · simp [program, BExpr.eval, AExpr.eval, ABIArguments.initialState, ABIArguments.store,
             Values.toList, Value.ofTyped, State.bind, State.update, Value.localValue, Value.le]
         · intro passed
           simp [program, BExpr.eval, AExpr.eval, ABIArguments.initialState, ABIArguments.store,
             Values.toList, Value.ofTyped, State.bind, State.update, Value.localValue, Value.le] at passed
           have dimensions := checked_dimensions m.toNat n.toNat k.toNat tile.toNat
             (by omega) (by omega) (by omega) (by omega)
           apply ProgramValidity.branch
           · simp [program, BExpr.eval, AExpr.eval, ABIArguments.initialState, ABIArguments.store,
               Values.toList, Value.ofTyped, State.bind, State.update, Value.localValue, Value.eqBits,
               Value.arithmetic, ArithmeticOp.evalUInt]
           · intro sizes
             simp [program, BExpr.eval, AExpr.eval, ABIArguments.initialState, ABIArguments.store,
               Values.toList, Value.ofTyped, State.bind, State.update, Value.localValue, Value.eqBits,
               Value.arithmetic, ArithmeticOp.evalUInt, BitVec.toNat_mul,
               Nat.mod_eq_of_lt ab, Nat.mod_eq_of_lt bb, Nat.mod_eq_of_lt cb,
               Nat.mod_eq_of_lt dimensions.inputABound, Nat.mod_eq_of_lt dimensions.inputBBound,
               Nat.mod_eq_of_lt dimensions.outputBound] at sizes
             obtain ⟨asize, bsize, csize⟩ := sizes
             have asize := congrArg BitVec.toNat asize
             have bsize := congrArg BitVec.toNat bsize
             have csize := congrArg BitVec.toNat csize
             simp only [BitVec.toNat_ofNat, BitVec.toNat_mul, Nat.mod_eq_of_lt ab,
               Nat.mod_eq_of_lt bb, Nat.mod_eq_of_lt cb, Nat.mod_eq_of_lt dimensions.inputABound,
               Nat.mod_eq_of_lt dimensions.inputBBound, Nat.mod_eq_of_lt dimensions.outputBound] at asize bsize csize
             cases a with | mk a sa =>
              cases b with | mk b sb =>
               cases c with | mk c sc =>
                dsimp at asize bsize csize
                subst sa; subst sb; subst sc
                have distinct := wellFormed.2.1
                simp [ABIArguments.memories, Values.toList, Value.ofTyped] at distinct
                exact success a b c m n k tile dimensions ⟨by omega, by omega, by omega, by omega⟩ (Ne.symm distinct.1.2) (Ne.symm distinct.2) bytes
           · intro failed
             apply reject
             simp [program, BExpr.eval, AExpr.eval, ABIArguments.initialState, ABIArguments.store,
               Values.toList, Value.ofTyped, State.bind, State.update, Value.localValue, Value.eqBits,
               Value.arithmetic, ArithmeticOp.evalUInt] at failed
             have ae : BitVec.ofNat 64 a.byteLength = m*k ↔ a.byteLength = m.toNat*k.toNat := by
               constructor
               · intro h; have h := congrArg BitVec.toNat h
                 simpa [Nat.mod_eq_of_lt ab, BitVec.toNat_mul, Nat.mod_eq_of_lt dimensions.inputABound] using h
               · intro h; apply BitVec.eq_of_toNat_eq
                 simp [h, BitVec.toNat_mul]
             have be : BitVec.ofNat 64 b.byteLength = k*n ↔ b.byteLength = k.toNat*n.toNat := by
               constructor
               · intro h; have h := congrArg BitVec.toNat h
                 simpa [Nat.mod_eq_of_lt bb, BitVec.toNat_mul, Nat.mod_eq_of_lt dimensions.inputBBound] using h
               · intro h; apply BitVec.eq_of_toNat_eq
                 simp [h, BitVec.toNat_mul]
             have ce : BitVec.ofNat 64 c.byteLength = m*n ↔ c.byteLength = m.toNat*n.toNat := by
               constructor
               · intro h; have h := congrArg BitVec.toNat h
                 simpa [Nat.mod_eq_of_lt cb, BitVec.toNat_mul, Nat.mod_eq_of_lt dimensions.outputBound] using h
               · intro h; apply BitVec.eq_of_toNat_eq
                 simp [h, BitVec.toNat_mul]
             simp only [ae, be, ce] at failed
             simp only [accepts, decide_eq_false_iff_not]
             intro h
             exact failed h.2.2.2.2.1 h.2.2.2.2.2.1 h.2.2.2.2.2.2
         · intro failed
           apply reject
           simp [program, BExpr.eval, AExpr.eval, ABIArguments.initialState, ABIArguments.store,
             Values.toList, Value.ofTyped, State.bind, State.update, Value.localValue, Value.le] at failed
           simp only [accepts, decide_eq_false_iff_not]
           omega

end CatenaLean.RuntimeExamples.TiledMatmul
