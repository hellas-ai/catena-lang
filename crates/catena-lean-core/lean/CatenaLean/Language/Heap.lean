import CatenaLean.Language.Types

namespace CatenaLean

/-- An evaluated location. Space distinguishes global from block-shared memory. -/
structure Address where
  space : MemorySpace
  memory : MemRef
  index : BitVec 64
  /-- Relevant only for shared addresses; global addresses always use zero. -/
  blockId : Nat := 0
  deriving Repr, DecidableEq

/-- A finite partial heap. Only cells in `domain` exist; writes never allocate.
Values outside the domain are unobservable. The current machine fragment uses bytes. -/
structure Heap where
  domain : List Address := []
  value : Address → BitVec 8 := fun _ => 0

def Heap.read (heap : Heap) (address : Address) : Option (BitVec 8) :=
  if address ∈ heap.domain then some (heap.value address) else none

def Heap.write (heap : Heap) (address : Address) (byte : BitVec 8) : Option Heap :=
  if address ∈ heap.domain then
    some { heap with value := fun other => if other = address then byte else heap.value other }
  else none

/-- A convenient finite-heap literal for examples, not an allocation operation. -/
def Heap.ofCells (cells : List (Address × BitVec 8)) : Heap :=
  ⟨cells.map Prod.fst, fun a => ((cells.find? (fun cell => cell.1 == a)).map Prod.snd).getD 0⟩

theorem Heap.write_domain {heap next : Heap} {address : Address} {byte : BitVec 8} (h : heap.write address byte = some next) :
    next.domain = heap.domain := by
  unfold Heap.write at h
  split at h
  · cases Option.some.inj h; rfl
  · cases h

theorem Heap.read_write_same {heap next : Heap} {address : Address} {byte : BitVec 8} (h : heap.write address byte = some next) :
    next.read address = some byte := by
  unfold Heap.write at h
  split at h
  · cases Option.some.inj h; simp_all [Heap.read]
  · cases h

end CatenaLean
