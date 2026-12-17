import CatenaLean.Stdlib.Program

namespace CatenaLean.Stdlib.NaiveMatmul

private def sequence : List Stmt → Stmt
  | [] => .skip
  | [s] => s
  | s :: rest => .seq s (sequence rest)

/-- Row-major u8 matmul, modulo 256: one thread computes one output cell,
reading A[m,k] and B[k,n] directly from global memory. `tile` is the side
of a square thread block, not a shared-memory tile. The host supplies the grid.
Bounds are checked against the matrix extents. Perfect coverage and partial
edge blocks are cases of the same kernel, determined by the dimensions. -/
def kernelBody : Stmt :=
  let v := AExpr.var
  let columns := AExpr.div (.add (v "n") (.sub (v "tile") (.lit 1))) (v "tile")
  let compute := sequence [
    .whileDo (.not (.le (v "k") (v "i"))) (sequence [
      .read "av" ⟨"a", .add (.mul (v "row") (v "k")) (v "i")⟩,
      .read "bv" ⟨"b", .add (.mul (v "i") (v "n")) (v "col")⟩,
      .assign "acc" (.add (v "acc") (.mul (v "av") (v "bv"))),
      .assign "i" (.add (v "i") (.lit 1))]),
    .write ⟨"c", .add (.mul (v "row") (v "n")) (v "col")⟩ (v "acc")]
  .seq (sequence [
    .assign "localRow" (.div (.thread .inBlockThreadId) (v "tile")),
    .assign "localCol" (.mod (.thread .inBlockThreadId) (v "tile")),
    .assign "row" (.add (.mul (.div (.thread .blockId) columns) (v "tile")) (v "localRow")),
    .assign "col" (.add (.mul (.mod (.thread .blockId) columns) (v "tile")) (v "localCol")),
    .assign "acc" (.lit (.u8 0)),
    .assign "i" (.lit 0)])
    (.seq (.ifThenElse (.and (.not (.le (v "m") (v "row"))) (.not (.le (v "n") (v "col"))))
        compute .skip)
      (.ret []))

end CatenaLean.Stdlib.NaiveMatmul
