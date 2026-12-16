import CatenaLean.Stdlib.TiledMatmul.Program

namespace CatenaLean.Stdlib.TiledMatmul

/-! Proof-local names for subterms extracted from the stdlib kernel AST.
These projections do not define a second program. The derivations check the extracted syntax,
without defining another copy of the kernel. -/

private def first : Stmt → Stmt
  | .seq a _ => a
  | _ => .skip

private def rest : Stmt → Stmt
  | .seq _ b => b
  | _ => .skip

private def loopBody : Stmt → Stmt
  | .whileDo _ body => body
  | _ => .skip

private def guarded : Stmt → Stmt
  | .ifThenElse _ yes _ => yes
  | other => other

private def condition : Stmt → BExpr
  | .ifThenElse guard _ _ => guard
  | _ => .lit false

private def location : Stmt → Location
  | .read _ loc | .write loc _ => loc
  | _ => ⟨"", .lit 0⟩

abbrev ceilExpression (size : AExpr) : AExpr :=
  .div (.add size (.sub (.var "tile") (.lit 1))) (.var "tile")

abbrev setupRegisters := first kernelBody
abbrev reduction := first (rest kernelBody)
abbrev finish := rest (rest kernelBody)
abbrev loadTile := first (loopBody reduction)
abbrev computeTile := rest (loopBody reduction)
abbrev accumulate := first (rest (rest computeTile))
abbrev accumulateBody := loopBody accumulate

abbrev inputLeft := location (guarded (first loadTile))
abbrev inputRight := location (guarded (first (rest loadTile)))
abbrev sharedWriteLeft := location (first (rest (rest loadTile)))
abbrev sharedWriteRight := location (rest (rest (rest loadTile)))
abbrev sharedLeft := location (first accumulateBody)
abbrev sharedRight := location (first (rest accumulateBody))
abbrev output := location (guarded (first finish))

abbrev loadLeftGuard := condition (first loadTile)
abbrev loadRightGuard := condition (first (rest loadTile))
abbrev storeGuard := condition (first finish)

end CatenaLean.Stdlib.TiledMatmul
