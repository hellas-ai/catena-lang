import CatenaLean.Stdlib.Definitions
import CatenaLean.Logic.Assertions

namespace CatenaLean.Stdlib

theorem f32Neg_contract : ExternalContractValid f32Neg := by
  intro inputs r hr
  cases inputs with | cons x rest =>
    cases rest
    exact ⟨fun h => h, ⟨.cons (x.map (- ·)) .nil, trivial, rfl⟩, fun _ _ hp => ⟨hp, hr⟩⟩

theorem f32Sqrt_contract : ExternalContractValid f32Sqrt := by
  intro inputs r hr
  cases inputs with | cons x rest =>
    cases rest
    exact ⟨fun h => h, ⟨.cons (x.map Float32.sqrt) .nil, trivial, rfl⟩, fun _ _ hp => ⟨hp, hr⟩⟩

theorem f32Exp_contract : ExternalContractValid f32Exp := by
  intro inputs r hr
  cases inputs with | cons x rest =>
    cases rest
    exact ⟨fun h => h, ⟨.cons (x.map Float32.exp) .nil, trivial, rfl⟩, fun _ _ hp => ⟨hp, hr⟩⟩

theorem f32Sin_contract : ExternalContractValid f32Sin := by
  intro inputs r hr
  cases inputs with | cons x rest =>
    cases rest
    exact ⟨fun h => h, ⟨.cons (x.map Float32.sin) .nil, trivial, rfl⟩, fun _ _ hp => ⟨hp, hr⟩⟩

theorem f32Cos_contract : ExternalContractValid f32Cos := by
  intro inputs r hr
  cases inputs with | cons x rest =>
    cases rest
    exact ⟨fun h => h, ⟨.cons (x.map Float32.cos) .nil, trivial, rfl⟩, fun _ _ hp => ⟨hp, hr⟩⟩

theorem f32Pow_contract : ExternalContractValid f32Pow := by
  intro inputs r hr
  cases inputs with | cons x rest =>
    cases rest with | cons y rest =>
      cases rest
      exact ⟨fun h => h, ⟨.cons (x.map₂ Float32.pow y) .nil, trivial, rfl⟩, fun _ _ hp => ⟨hp, hr⟩⟩

theorem f32Max_contract : ExternalContractValid f32Max := by
  intro inputs r hr
  cases inputs with | cons x rest =>
    cases rest with | cons y rest =>
      cases rest
      exact ⟨fun h => h, ⟨.cons (x.map₂ (fun x y => if x < y then y else x) y) .nil, trivial, rfl⟩, fun _ _ hp => ⟨hp, hr⟩⟩

end CatenaLean.Stdlib
