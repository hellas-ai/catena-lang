import CatenaLean.Stdlib

/-!
# Checked parallel memory copy

Signature: copy(mem src, mem dst, u64 n) → (u64 status, mem dst).
The runtime allocates the input regions. The program checks their lengths
before accessing memory and copies one byte per thread. The certificate derives
full byte permissions from the ABI and distributes them using separation logic.
Generated host code consumes both inputs, returns ownership of dst, and frees src.

Check: bash crates/catena-runtime/examples/memory-copy/check.sh
-/
namespace CatenaLean.RuntimeExamples.Copy

def program : Stdlib.Program where
  outputs := [.u64, .mem]
  parameters := [⟨"src", .mem⟩, ⟨"dst", .mem⟩, ⟨"n", .u64⟩]
  validABI := ⟨⟨.cons ⟨"source", 0⟩ (.cons ⟨"destination", 0⟩ (.cons (0 : BitVec 64) .nil))⟩, by decide⟩
  body := .ifThenElse
    (.and
      (.eq (.memSize (.var "src")) (.var "n"))
      (.eq (.memSize (.var "dst")) (.var "n")))
    (.ifThenElse (.eq (.var "n") (.lit (.u64 0)))
      (.ret [.lit (.u64 0), .var "dst"])
      (.seq
        (.call ["g"] "grid.make" [.var "n", .lit (.u64 1)])
        (.seq
          (.parallelFor "g"
            (.seq (.read "byte" ⟨"src", .thread .threadId⟩)
                  (.write ⟨"dst", .thread .threadId⟩ (.var "byte"))))
          (.ret [.lit (.u64 0), .var "dst"]))))
    (.ret [.lit (.u64 1), .var "dst"])

def arguments (src dst : Mem) (n : BitVec 64) : ABIArguments program.parameters :=
  ⟨.cons src (.cons dst (.cons n .nil))⟩

def address (m : MemRef) (i : Nat) : Address := ⟨.global, m, BitVec.ofNat 64 i, 0⟩

-- The modeled postcondition: full mem permissions are restored regardless
-- of status; on success each destination byte equals the corresponding source byte.
def post (args : ABIArguments program.parameters) (result : Outcome) (heap : Heap) : Prop :=
  ABI.postcondition args result heap ∧
  ∃ (src dst : Mem) (n : BitVec 64), args = arguments src dst n ∧
    if src.byteLength = n.toNat ∧ dst.byteLength = n.toNat then
      result = .returned [.u64 0, .mem dst] ∧
      ∀ i, i < n.toNat → heap.read (address dst.memory i) = heap.read (address src.memory i)
    else result = .returned [.u64 1, .mem dst]

end CatenaLean.RuntimeExamples.Copy
