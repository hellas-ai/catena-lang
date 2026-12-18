import Program
import CatenaLean.Logic.Lifetime

namespace MemoryLifecycle
open CatenaLean

theorem lifecycle (s : Lifetime.State) (r : Resource) (empty : s.live = []) (tokens : r.TokenFree) :
    Lifetime.Derives .unit post program.body s r := by
  apply Lifetime.Derives.memAlloc rfl
  intro scratch scratchSize _ _
  apply Lifetime.Derives.memFree (m := scratch)
  · simp [Lifetime.State.allocate]
  · simp [Lifetime.State.allocate]
  · intro a member
    exact ⟨0, by simp [Resource.allocate, member]⟩
  apply Lifetime.Derives.memAlloc rfl
  intro result resultSize _ _
  apply Lifetime.Derives.ret (values := [.mem result])
  · simp [evalArgs, AExpr.eval, Lifetime.State.allocate, Value.localValue]
  · simp [Lifetime.Outputs, Lifetime.outputMemories, Lifetime.State.allocate, Lifetime.State.free, empty]
  · intro m member
    have same : m = result := by
      simpa [Lifetime.State.allocate, Lifetime.State.free, empty] using member
    subst m
    intro a member
    exact ⟨0, by simp [Resource.allocate, member]⟩
  · simpa [Resource.TokenFree, Resource.allocate, Resource.dispose] using tokens
  · refine ⟨result, rfl, resultSize, ?_⟩
    intro a member
    simp [Lifetime.unreturned, Lifetime.outputMemories, Lifetime.State.allocate, Lifetime.State.free,
      empty, Resource.dispose, Resource.allocate, member, PermissionScale.unit]

end MemoryLifecycle
