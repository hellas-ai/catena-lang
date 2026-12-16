import CatenaLean.Stdlib.TiledMatmul.Config

namespace CatenaLean.Stdlib.TiledMatmul

/-- There are fewer than 2^64 threads, so every reader can receive a positive share. -/
def scale : PermissionScale := ⟨2^64, by decide⟩

def matrixCells (name : MemRef) (size : Nat) : List Address :=
  (List.range size).map fun index => ⟨.global, name, BitVec.ofNat 64 index, 0⟩

def globalCells (a b c : MemRef) (m n k : Nat) : List Address :=
  matrixCells a (m * k) ++ matrixCells b (k * n) ++ matrixCells c (m * n)

/-- Full ownership of the matrices; bytes are unconstrained. A and B may alias. -/
def MatrixOwnership (a b c : MemRef) (m n k : Nat) (resource : Resource) : Prop :=
  ∃ bytes : Address → BitVec 8,
    resource.memory = (Resource.empty.allocate scale (globalCells a b c m n k) bytes).memory

def loopCredits (m n k tile : Nat) : Nat :=
  threadCount m n tile * (tileCount k tile * (tile + 1))

/-- Internal proof resource: matrix ownership and a termination budget.
The caller supplies buffers; the proof supplies credits, and the launch supplies scratch. -/
def initialResource (a b c : MemRef) (m n k tile : Nat)
    (bytes : Address → BitVec 8) : Resource :=
  { Resource.empty.allocate scale (globalCells a b c m n k) bytes with
    credits := loopCredits m n k tile }

theorem initialResource_valid : (initialResource a b c m n k tile bytes).Valid scale :=
  Resource.valid_credits (Resource.allocate_valid (Resource.empty_valid scale)) _

end CatenaLean.Stdlib.TiledMatmul
