import Qwen3.Proofs.LinearInit

namespace CatenaLean.Models.Qwen3.Proofs
namespace Linear
open TileCooperative
variable {scratch : MemRef}
set_option maxRecDepth 8192
set_option maxHeartbeats 800000

def row (columns : Nat) (key : ThreadKey) := key.block/columns*16+key.thread/16
def columnBase (columns : Nat) (key : ThreadKey) := key.block%columns*16
def column (columns : Nat) (key : ThreadKey) := columnBase columns key+key.thread%16

def locals : List Var := ["lane", "tileRow", "tileCol", "row", "columnBase", "col", "acc",
  "kTile", "inner", "k", "a", "b", "bits", "byte", "temp"]

def Coordinates (columns : Nat) (key : ThreadKey) (s : State) : Prop :=
  s "lane" = .u64 (BitVec.ofNat 64 key.thread) ∧
  s "tileRow" = .u64 (BitVec.ofNat 64 (key.thread/16)) ∧
  s "tileCol" = .u64 (BitVec.ofNat 64 (key.thread%16)) ∧
  s "row" = .u64 (BitVec.ofNat 64 (row columns key)) ∧
  s "columnBase" = .u64 (BitVec.ofNat 64 (columnBase columns key)) ∧
  s "col" = .u64 (BitVec.ofNat 64 (column columns key))

theorem Coordinates.keep (coords : Coordinates columns key entry) (kept : Unchanged loopLocals entry s) :
    Coordinates columns key s := by
  rcases coords with ⟨hl, hr, hc, hrow, hbase, hcol⟩
  exact ⟨(kept "lane" (by decide)).trans hl, (kept "tileRow" (by decide)).trans hr,
    (kept "tileCol" (by decide)).trans hc, (kept "row" (by decide)).trans hrow,
    (kept "columnBase" (by decide)).trans hbase, (kept "col" (by decide)).trans hcol⟩

theorem initialized_coordinates : Coordinates columns ⟨ctx.2.blockId.val, ctx.2.inBlockThreadId.val⟩
    (initialized columns ctx entry) := by
  simp [Coordinates, initialized, row, columnBase, column]

theorem initialized_kept : Unchanged locals entry (initialized columns ctx entry) := by
  intro x outside
  simp only [locals, List.mem_cons, List.not_mem_nil, or_false, not_or] at outside
  simp [initialized, State.update, outside.1, outside.2.1, outside.2.2.1, outside.2.2.2.1,
    outside.2.2.2.2.1, outside.2.2.2.2.2.1, outside.2.2.2.2.2.2.1]

/-- Actual tiled thread body. Address hypotheses refer only to live tensor words;
all guards, padding, shared accesses, loops and barriers are derived here. -/
theorem thread_body {source weight : Nat → Nat → Address} {target : Nat → Address}
    (binding : env "shared" = some (.shared, scratch))
    (lanes : ctx.1.threadsPerBlock = 256) (blockBound : ctx.2.blockId.val < 2^32)
    (inputBound : input ≤ 3072) (outputPositive : 0 < output) (outputBound : output ≤ vocabularySize)
    (rowsBound : rows ≤ maxPositions)
    (runtime : ∀ s, Unchanged locals caller s → n.eval s (some ctx) = some (.u64 (BitVec.ofNat 64 rows)))
    (sourceRead : ∀ k, k < (input+15)/16 →
      row ((output+15)/16) ⟨ctx.2.blockId.val, ctx.2.inBlockThreadId.val⟩ < rows →
      k*16+ctx.2.inBlockThreadId.val%16 < input → ∀ i, i < 4 → 0 < globalShares (source k i))
    (weightRead : ∀ k, k < (input+15)/16 →
      columnBase ((output+15)/16) ⟨ctx.2.blockId.val, ctx.2.inBlockThreadId.val⟩ + ctx.2.inBlockThreadId.val/16 < output →
      k*16+ctx.2.inBlockThreadId.val%16 < input → ∀ i, i < 4 → 0 < globalShares (weight k i))
    (targetWrite : row ((output+15)/16) ⟨ctx.2.blockId.val, ctx.2.inBlockThreadId.val⟩ < rows →
      column ((output+15)/16) ⟨ctx.2.blockId.val, ctx.2.inBlockThreadId.val⟩ < output →
      ∀ i, i < 4 → globalShares (target i) = scale.denominator)
    (sourceLoc : ∀ k, k < (input+15)/16 →
      row ((output+15)/16) ⟨ctx.2.blockId.val, ctx.2.inBlockThreadId.val⟩ < rows →
      k*16+ctx.2.inBlockThreadId.val%16 < input → ∀ s, Unchanged locals caller s →
      Coordinates ((output+15)/16) ⟨ctx.2.blockId.val, ctx.2.inBlockThreadId.val⟩ s →
      s "inner" = .u64 (BitVec.ofNat 64 (k*16+ctx.2.inBlockThreadId.val%16)) →
      ∀ i, i < 4 → (address src (aIndex input) i).eval env s (some ctx) = some (source k i))
    (weightLoc : ∀ k, k < (input+15)/16 →
      columnBase ((output+15)/16) ⟨ctx.2.blockId.val, ctx.2.inBlockThreadId.val⟩ + ctx.2.inBlockThreadId.val/16 < output →
      k*16+ctx.2.inBlockThreadId.val%16 < input → ∀ s, Unchanged locals caller s →
      Coordinates ((output+15)/16) ⟨ctx.2.blockId.val, ctx.2.inBlockThreadId.val⟩ s →
      s "inner" = .u64 (BitVec.ofNat 64 (k*16+ctx.2.inBlockThreadId.val%16)) →
      ∀ i, i < 4 → (address weights (bIndex input) i).eval env s (some ctx) = some (weight k i))
    (targetLoc : row ((output+15)/16) ⟨ctx.2.blockId.val, ctx.2.inBlockThreadId.val⟩ < rows →
      column ((output+15)/16) ⟨ctx.2.blockId.val, ctx.2.inBlockThreadId.val⟩ < output →
      ∀ s, Unchanged locals caller s → Coordinates ((output+15)/16) ⟨ctx.2.blockId.val, ctx.2.inBlockThreadId.val⟩ s →
      ∀ i, i < 4 → (address dst (matrixIndex (v "row") output (v "col")) i).eval env s (some ctx) = some (target i)) :
    Derives scale (TileMemory.table scale scratch) ⟨ctx.2.blockId.val, ctx.2.inBlockThreadId.val⟩ Stdlib.functions env (some ctx)
      (fun s r => s = caller ∧ Held scale scratch ⟨ctx.2.blockId.val, ctx.2.inBlockThreadId.val⟩ 0
        (cycles ((input+15)/16)) globalShares (((input+15)/16)*17+reserve) s r)
      (body n input output src dst weights)
      (fun s r => Held scale scratch ⟨ctx.2.blockId.val, ctx.2.inBlockThreadId.val⟩ 0 [] globalShares reserve s r) R := by
  let columns := (output+15)/16
  let key : ThreadKey := ⟨ctx.2.blockId.val, ctx.2.inBlockThreadId.val⟩
  let entry := initialized columns ctx caller
  have laneBound : key.thread < 256 := by simpa [key, lanes] using ctx.2.inBlockThreadId.isLt
  have columnsPositive : 0 < columns := by dsimp [columns]; omega
  have columnsBound : columns ≤ 9496 := by dsimp [columns]; simp [vocabularySize] at outputBound; omega
  have rowBound : row columns key < 2^64 := by
    have divBound := Nat.div_le_self key.block columns
    dsimp [row, key] at *; omega
  have baseBound : columnBase columns key < 151936 := by
    have rem := Nat.mod_lt key.block columnsPositive
    dsimp [columnBase]; omega
  have columnBound : column columns key < 2^64 := by dsimp [column]; omega
  have weightRowBound : columnBase columns key + key.thread/16 < 2^64 := by omega
  have rowSmall : rows < 2^64 := by simp [maxPositions] at rowsBound; omega
  have inputSmall : input < 2^64 := by omega
  have outputSmall : output < 2^64 := by simp [vocabularySize] at outputBound; omega
  have coords : Coordinates columns key entry := initialized_coordinates
  have kept : Unchanged locals caller entry := initialized_kept
  have subset : loopLocals ⊆ locals := by decide
  let acceptA := fun k => decide (row columns key < rows ∧ k*16+key.thread%16 < input)
  let acceptB := fun k => decide (columnBase columns key+key.thread/16 < output ∧ k*16+key.thread%16 < input)
  apply initialize_then laneBound (by omega) columnsPositive (by omega)
  have checked := core_derivation (n := n) (input := input) (output := output) (src := src) (dst := dst) (weights := weights)
    (accumulator := ⟨0⟩) (scale := scale) (ctx := ctx) (lane := key.thread)
    (globalShares := globalShares) (reserve := reserve) (R := R) binding
    coords.1 laneBound coords.2.1 (by omega) coords.2.2.1 (by omega)
    (by omega : (input+15)/16 < 2^64) (by simp [entry, initialized]) acceptA acceptB
    (fun k hk s keep innerEq => by
      have coords' := coords.keep keep
      have innerBound : k*16+key.thread%16 < 2^64 := by omega
      have evalN := runtime s (kept.trans keep (fun _ h => h) subset)
      constructor
      · simp [aGuard, lt, BExpr.eval, evalN, v, lit, AExpr.eval, coords'.2.2.2.1,
          innerEq, Value.localValue, Value.le, Nat.mod_eq_of_lt rowBound, Nat.mod_eq_of_lt rowSmall,
          Nat.mod_eq_of_lt innerBound, Nat.mod_eq_of_lt inputSmall, acceptA, ← Nat.not_le]
      · simp [bGuard, lt, BExpr.eval, v, lit, AExpr.eval, coords'.2.2.2.2.1, coords'.2.1,
          innerEq, Value.localValue, Value.le, Value.arithmetic, ArithmeticOp.evalUInt,
          ← BitVec.ofNat_add, Nat.mod_eq_of_lt weightRowBound, Nat.mod_eq_of_lt outputSmall,
          Nat.mod_eq_of_lt innerBound, Nat.mod_eq_of_lt inputSmall, acceptB, ← Nat.not_le])
    (fun k hk h => by have h := of_decide_eq_true h; exact sourceRead k hk h.1 h.2)
    (fun k hk h => by have h := of_decide_eq_true h; exact weightRead k hk h.1 h.2)
    (fun k hk h s keep innerEq => by
      have h := of_decide_eq_true h
      exact sourceLoc k hk h.1 h.2 s (kept.trans keep (fun _ h => h) subset) (coords.keep keep) innerEq)
    (fun k hk h s keep innerEq => by
      have h := of_decide_eq_true h
      exact weightLoc k hk h.1 h.2 s (kept.trans keep (fun _ h => h) subset) (coords.keep keep) innerEq)
    (accepted := decide (row columns key < rows ∧ column columns key < output))
    (fun s keep => by
      have coords' := coords.keep keep
      have evalN := runtime s (kept.trans keep (fun _ h => h) subset)
      simp [outputGuard, lt, BExpr.eval, evalN, v, lit, AExpr.eval, coords'.2.2.2.1, coords'.2.2.2.2.2,
        Value.localValue, Value.le, Nat.mod_eq_of_lt rowBound, Nat.mod_eq_of_lt rowSmall,
        Nat.mod_eq_of_lt columnBound, Nat.mod_eq_of_lt outputSmall, ← Nat.not_le])
    (fun h => by have h := of_decide_eq_true h; exact targetWrite h.1 h.2)
    (fun h s keep => by
      have h := of_decide_eq_true h
      exact targetLoc h.1 h.2 s (kept.trans keep (fun _ h => h) subset) (coords.keep keep))
  exact Derives.consequence (fun _ _ h => h) checked (fun _ _ h => h.1) (fun _ _ h => h)

theorem fragment : KernelFragment (body n input output src dst weights) Stdlib.functions := by
  unfold body initialization core tileStep tileCompute innerStep forLoop sequence read write loadWord
  dsimp only [List.map, sequence]
  repeat first
    | exact ⟨Stdlib.u8ToU64, _, rfl, rfl, Stdlib.u8ToU64_contract⟩
    | exact ⟨Stdlib.u64BitsToF32, _, rfl, rfl, Stdlib.u64BitsToF32_contract⟩
    | exact ⟨Stdlib.f32BitsToU64, _, rfl, rfl, Stdlib.f32BitsToU64_contract⟩
    | exact ⟨Stdlib.u64ToU8, _, rfl, rfl, Stdlib.u64ToU8_contract⟩
    | constructor

end Linear
end CatenaLean.Models.Qwen3.Proofs
