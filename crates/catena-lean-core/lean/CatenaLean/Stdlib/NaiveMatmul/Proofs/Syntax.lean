import CatenaLean.Stdlib.NaiveMatmul.Program

namespace CatenaLean.Stdlib.NaiveMatmul

-- Proof names project subterms of the kernel; there is only one executable definition.
private def first : Stmt → Stmt | .seq a _ => a | _ => .skip
private def rest : Stmt → Stmt | .seq _ b => b | _ => .skip
private def loopBody : Stmt → Stmt | .whileDo _ b => b | _ => .skip
private def location : Stmt → Location | .read _ l | .write l _ => l | _ => ⟨"", .lit 0⟩
abbrev setupRegisters := first kernelBody
private def guarded : Stmt → Stmt | .ifThenElse _ yes _ => yes | _ => .skip
abbrev compute := guarded (first (rest kernelBody))
abbrev accumulate := first compute
abbrev accumulateBody := loopBody accumulate
abbrev inputLeft := location (first accumulateBody)
abbrev inputRight := location (first (rest accumulateBody))
abbrev output := location (rest compute)
abbrev storeGuard : BExpr := .and (.not (.le (.var "m") (.var "row"))) (.not (.le (.var "n") (.var "col")))

end CatenaLean.Stdlib.NaiveMatmul
