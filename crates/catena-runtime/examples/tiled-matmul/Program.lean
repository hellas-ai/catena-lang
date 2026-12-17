import CatenaLean.Stdlib

namespace CatenaLean.RuntimeExamples.TiledMatmul

-- Row-major u8 matrices: A[m,k], B[k,n], C[m,n]. Dimensions are ABI inputs;
-- positive values below 2^31 keep all rounded sizes/products within u64.
-- The runtime consumes all inputs, frees a/b, and returns c on both paths.
def program : Stdlib.Program where
  parameters := [⟨"a", .mem⟩, ⟨"b", .mem⟩, ⟨"c", .mem⟩,
    ⟨"m", .u64⟩, ⟨"n", .u64⟩, ⟨"k", .u64⟩, ⟨"tile", .u64⟩]
  outputs := [.u64, .mem]
  validABI := ⟨⟨.cons ⟨"a", 0⟩ (.cons ⟨"b", 0⟩ (.cons ⟨"c", 0⟩
    (.cons 1 (.cons 1 (.cons 1 (.cons 1 .nil))))))⟩, by decide⟩
  body := .ifThenElse
    (.and (.and (.not (.le (.var "m") (.lit 0))) (.le (.var "m") (.lit 2147483647)))
      (.and (.and (.not (.le (.var "n") (.lit 0))) (.le (.var "n") (.lit 2147483647)))
        (.and (.and (.not (.le (.var "k") (.lit 0))) (.le (.var "k") (.lit 2147483647)))
          (.and (.not (.le (.var "tile") (.lit 0))) (.le (.var "tile") (.lit 2147483647))))))
    (.ifThenElse
      (.and (.eq (.memSize (.var "a")) (.mul (.var "m") (.var "k")))
        (.and (.eq (.memSize (.var "b")) (.mul (.var "k") (.var "n")))
          (.eq (.memSize (.var "c")) (.mul (.var "m") (.var "n")))))
      -- ceil(m/tile) * ceil(n/tile) blocks, tile² threads, two shared tiles.
      (.seq (.call ["g"] "grid.make"
        [.mul (.div (.add (.var "m") (.sub (.var "tile") (.lit 1))) (.var "tile"))
          (.div (.add (.var "n") (.sub (.var "tile") (.lit 1))) (.var "tile")),
         .mul (.var "tile") (.var "tile")]) <|
        .seq (.parallelFor "g" Stdlib.TiledMatmul.kernelBody
          [⟨"shared", .mul (.lit 2) (.mul (.var "tile") (.var "tile"))⟩])
          (.ret [.lit (.u64 0), .var "c"]))
      (.ret [.lit (.u64 1), .var "c"]))
    (.ret [.lit (.u64 1), .var "c"])

def arguments (a b c : Mem) (m n k tile : BitVec 64) : ABIArguments program.parameters :=
  ⟨.cons a (.cons b (.cons c (.cons m (.cons n (.cons k (.cons tile .nil))))))⟩

-- The certificate records the same checks as the executable host branches.
def accepts (a b c : Mem) (m n k tile : BitVec 64) : Bool := decide (
  (0 < m.toNat ∧ m.toNat ≤ 2147483647) ∧
  (0 < n.toNat ∧ n.toNat ≤ 2147483647) ∧
  (0 < k.toNat ∧ k.toNat ≤ 2147483647) ∧
  (0 < tile.toNat ∧ tile.toNat ≤ 2147483647) ∧
  a.byteLength = m.toNat*k.toNat ∧ b.byteLength = k.toNat*n.toNat ∧ c.byteLength = m.toNat*n.toNat)

-- Safety/termination and restored memory resources, not numerical correctness.
def post (args : ABIArguments program.parameters) (result : Outcome) (heap : Heap) : Prop :=
  ABI.postcondition args result heap ∧
  ∃ a b c m n k tile, args = arguments a b c m n k tile ∧
    result = .returned [.u64 (if accepts a b c m n k tile then 0 else 1), .mem c]

end CatenaLean.RuntimeExamples.TiledMatmul
