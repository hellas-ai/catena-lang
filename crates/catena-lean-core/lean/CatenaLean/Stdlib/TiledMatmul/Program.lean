import CatenaLean.Stdlib.TiledMatmul.Config
import CatenaLean.Stdlib.Program

namespace CatenaLean.Stdlib.TiledMatmul

private def sequence : List Stmt → Stmt
  | [] => .skip
  | [s] => s
  | s :: rest => .seq s (sequence rest)

private def v := AExpr.var
private def ceilTiles (size : AExpr) : AExpr :=
  .div (.add size (.sub (v "tile") (.lit 1))) (v "tile")

/-- Row-major u8 tiled matmul using modulo-256 arithmetic and partial tiles.
Reads global buffers `a`, `b`, writes `c`, and uses per-block scratch `shared`.
Dimensions `m`, `n`, `k`, and `tile` are u64 locals. See `Pre` and `contract`
for the obligations on a host caller. -/
def kernelBody : Stmt :=
  let less := fun a b => BExpr.not (.le b a)
  sequence [
    -- Each thread computes one candidate output cell.
    sequence [
      .assign "localRow" (.div (.thread .inBlockThreadId) (v "tile")),
      .assign "localCol" (.mod (.thread .inBlockThreadId) (v "tile")),
      .assign "row" (.add (.mul (.div (.thread .blockId) (ceilTiles (v "n"))) (v "tile")) (v "localRow")),
      .assign "col" (.add (.mul (.mod (.thread .blockId) (ceilTiles (v "n"))) (v "tile")) (v "localCol")),
      .assign "tileArea" (.mul (v "tile") (v "tile")),
      .assign "acc" (.lit (.u8 0)),
      .assign "q" (.lit 0)],
    .whileDo (less (v "q") (ceilTiles (v "k"))) (.seq
      -- Load one A cell and one B cell into the block's shared tiles.
      (sequence [
        .ifThenElse (.and (less (v "row") (v "m"))
          (less (.add (.mul (v "q") (v "tile")) (v "localCol")) (v "k")))
          (.read "av" ⟨"a", .add (.mul (v "row") (v "k"))
          (.add (.mul (v "q") (v "tile")) (v "localCol"))⟩) (.assign "av" (.lit (.u8 0))),
        .ifThenElse (.and (less (.add (.mul (v "q") (v "tile")) (v "localRow")) (v "k"))
          (less (v "col") (v "n")))
          (.read "bv" ⟨"b", .add (.mul (.add (.mul (v "q") (v "tile"))
          (v "localRow")) (v "n")) (v "col")⟩) (.assign "bv" (.lit (.u8 0))),
        .write ⟨"shared", .thread .inBlockThreadId⟩ (v "av"),
        .write ⟨"shared", .add (v "tileArea") (.thread .inBlockThreadId)⟩ (v "bv")])
      (sequence [
        .barrier 0,
        .assign "i" (.lit 0),
        .whileDo (less (v "i") (v "tile")) (sequence [
          .read "av" ⟨"shared", .add (.mul (v "localRow") (v "tile")) (v "i")⟩,
          .read "bv" ⟨"shared", .add (v "tileArea") (.add (.mul (v "i") (v "tile")) (v "localCol"))⟩,
          .assign "acc" (.add (v "acc") (.mul (v "av") (v "bv"))),
          .assign "i" (.add (v "i") (.lit 1))]),
        -- All readers finish before the next tile overwrites shared memory.
        .barrier 1,
        .assign "q" (.add (v "q") (.lit 1))])),
    .ifThenElse (.and (less (v "row") (v "m")) (less (v "col") (v "n")))
      (.write ⟨"c", .add (.mul (v "row") (v "n")) (v "col")⟩ (v "acc")) .skip,
    .ret []]

/-- Launch on the caller's `g` grid, allocating two shared tiles per block.
The host continues normally after the launch; the kernel's return is local. -/
def launch : Stmt :=
  .parallelFor "g" kernelBody
    [⟨"shared", .mul (.lit 2) (.mul (v "tile") (v "tile"))⟩]

end CatenaLean.Stdlib.TiledMatmul
