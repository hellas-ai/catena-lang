import CatenaLean.Stdlib.TiledMatmul.Proofs.Launch

namespace CatenaLean.Stdlib.TiledMatmul

/-- Full matrix ownership, no outstanding tokens, and exhausted loop credits.
The contents are unconstrained: this is not a numerical correctness assertion. -/
def Post (a b c : MemRef) (m n k : Nat) : Assertion := fun _ r =>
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
      (Post a b c m n k) R := by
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
    simpa only [cells, Post] using kernel_certificate (fs := fs) dimensions separateA separateB
      ⟨ba, bb, bc, bs, mEq, tileEq, nEq, kEq⟩ bytes initial

end CatenaLean.Stdlib.TiledMatmul
