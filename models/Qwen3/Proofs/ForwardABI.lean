import Qwen3.Proofs.Forward
import Qwen3.Proofs.Host

namespace CatenaLean.Models.Qwen3.Proofs
namespace Forward
open Stdlib.TiledMatmul
open Certification

private theorem byte_bound (hw : word < count) (hi : i < 4) : word*4+i < count*4 := by omega

private theorem word_present {permission : PermissionScale} (args : ABIArguments ps) (member : mem ∈ args.memories)
    (inside : word*4+i < mem.byteLength) :
    OwnedCell.amount ((args.ownedResource permission bytes credits).memory
      (Linear.globalWord mem.memory 0 word i)) ≠ 0 := by
  have cell : Linear.globalWord mem.memory 0 word i ∈ args.memories.flatMap Mem.cells := by
    apply List.mem_flatMap.mpr
    refine ⟨mem, member, List.mem_map.mpr ⟨word*4+i, List.mem_range.mpr inside, ?_⟩⟩
    simp [Linear.globalWord]
  simp only [ABIArguments.ownedResource, Resource.allocate, cell, ↓reduceIte]
  change permission.denominator ≠ 0
  exact Nat.ne_of_gt permission.positive

private theorem initial_full (permission : PermissionScale) (args : ABIArguments ps) :
    ∀ a, OwnedCell.amount ((args.ownedResource permission bytes credits).memory a) = 0 ∨
      OwnedCell.amount ((args.ownedResource permission bytes credits).memory a) = permission.denominator := by
  intro a
  simp only [ABIArguments.ownedResource, Resource.allocate]
  split
  · exact Or.inr rfl
  · exact Or.inl rfl

def buffers (weights tokens workspace logits : Mem) (n : BitVec 64)
    (bytes : Address → BitVec 8) (credits : Nat)
    (wellFormed : (arguments weights tokens workspace logits n).WellFormed)
    (dimensions : Dimensions weights tokens workspace logits n.toNat) :
    Buffers (MemoryEnv.bindArgs program.parameters (arguments weights tokens workspace logits n).values.toList)
      n.toNat ((arguments weights tokens workspace logits n).ownedResource scale bytes credits).memory := by
  let args := arguments weights tokens workspace logits n
  have distinct := wellFormed.2.1
  simp only [arguments, ABIArguments.memories, Values.toList, Value.ofTyped,
    List.filterMap_cons, List.filterMap_nil, List.map_cons, List.map_nil,
    List.nodup_cons, List.mem_cons, List.not_mem_nil, or_false, not_or] at distinct
  have weightMember : weights ∈ args.memories := by simp [args, arguments, ABIArguments.memories, Values.toList, Value.ofTyped]
  have workspaceMember : workspace ∈ args.memories := by simp [args, arguments, ABIArguments.memories, Values.toList, Value.ofTyped]
  have logitsMember : logits ∈ args.memories := by simp [args, arguments, ABIArguments.memories, Values.toList, Value.ofTyped]
  refine { weights := weights.memory
           tokens := tokens.memory
           workspace := workspace.memory
           logits := logits.memory
           weightBinding := rfl
           tokenBinding := rfl
           workspaceBinding := rfl
           logitsBinding := rfl
           weightsWorkspace := distinct.1.2.1
           weightsLogits := distinct.1.2.2
           workspaceLogits := distinct.2.2.1
           tokensWorkspace := distinct.2.1.1
           tokensWeights := Ne.symm distinct.1.1
           length := dimensions.length
           full := initial_full scale args
           weightPresent := ?_
           workspacePresent := ?_
           logitsPresent := ?_ }
  · intro word hw i hi
    apply word_present (permission := scale) args weightMember
    rw [dimensions.weightsSize]
    simpa only [weightBytes, Nat.mul_comm] using byte_bound hw hi
  · intro word hw i hi
    apply word_present (permission := scale) args workspaceMember
    rw [dimensions.workspaceSize]
    simpa only [workspaceBytes, Nat.mul_comm] using byte_bound hw hi
  · intro word hw i hi
    apply word_present (permission := scale) args logitsMember
    rw [dimensions.logitsSize]
    simpa only [logitsBytes, Nat.mul_assoc, Nat.mul_comm, Nat.mul_left_comm] using byte_bound hw hi

end Forward
end CatenaLean.Models.Qwen3.Proofs
