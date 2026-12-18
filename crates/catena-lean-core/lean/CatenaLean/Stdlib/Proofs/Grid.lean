import CatenaLean.Stdlib.Definitions
import CatenaLean.Logic.Assertions

namespace CatenaLean.Stdlib

theorem makeGrid_contract : ExternalContractValid makeGrid := by
  intro inputs r hr
  cases inputs with | cons blocks rest =>
    cases rest with | cons threads rest =>
      cases rest
      obtain ⟨bounded, empty⟩ := hr
      refine ⟨fun fault => fault bounded, ?_, fun _ _ hp => ⟨hp, empty⟩⟩
      exact ⟨.cons ⟨blocks.toNat, threads.toNat⟩ .nil, trivial, rfl, rfl, bounded⟩

end CatenaLean.Stdlib
