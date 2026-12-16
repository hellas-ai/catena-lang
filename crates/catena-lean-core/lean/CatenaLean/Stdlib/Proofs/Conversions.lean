import CatenaLean.Stdlib.Definitions
import CatenaLean.Logic.Assertions

namespace CatenaLean.Stdlib

theorem u8ToU64_contract : ExternalContractValid u8ToU64 := by
  intro inputs r hr
  cases inputs with | cons x rest =>
    cases rest
    refine ⟨fun h => h, ⟨.cons (x.setWidth 64) .nil, trivial, ?_⟩, fun _ _ hp => ⟨hp, hr⟩⟩
    have bound : x.toNat < 2^64 := BitVec.toNat_lt_twoPow_of_le (by decide)
    change (x.setWidth 64).toNat = x.toNat
    simp [Nat.mod_eq_of_lt bound]

theorem u64ToU8_contract : ExternalContractValid u64ToU8 := by
  intro inputs r hr
  cases inputs with | cons x rest =>
    cases rest
    exact ⟨fun h => h, ⟨.cons (x.setWidth 8) .nil, trivial, by change (x.setWidth 8).toNat = x.toNat % 256; simp⟩, fun _ _ hp => ⟨hp, hr⟩⟩

theorem f32ToBF16_contract : ExternalContractValid f32ToBF16 := by
  intro inputs r hr
  cases inputs with | cons x rest =>
    cases rest
    exact ⟨fun h => h, ⟨.cons (roundBF16 x) .nil, trivial, rfl⟩, fun _ _ _ => hr⟩

theorem bf16ToF32_contract : ExternalContractValid bf16ToF32 := by
  intro inputs r hr
  cases inputs with | cons x rest =>
    cases rest
    exact ⟨fun h => h, ⟨.cons (widenBF16 x) .nil, trivial, rfl⟩, fun _ _ _ => hr⟩

theorem u64ToF32_contract : ExternalContractValid u64ToF32 := by
  intro inputs r hr
  cases inputs with | cons x rest =>
    cases rest
    exact ⟨fun h => h, ⟨.cons ⟨BitVec.ofNat 32 (UInt64.ofNat x.toNat).toFloat32.toBits.toNat⟩ .nil, trivial, rfl⟩, fun _ _ hp => ⟨hp, hr⟩⟩

theorem u64BitsToF32_contract : ExternalContractValid u64BitsToF32 := by
  intro inputs r hr
  cases inputs with | cons x rest =>
    cases rest
    exact ⟨fun h => h, ⟨.cons ⟨x.setWidth 32⟩ .nil, trivial, rfl⟩, fun _ _ hp => ⟨hp, hr⟩⟩

theorem f32BitsToU64_contract : ExternalContractValid f32BitsToU64 := by
  intro inputs r hr
  cases inputs with | cons x rest =>
    cases rest
    exact ⟨fun h => h, ⟨.cons (x.bits.setWidth 64) .nil, trivial, rfl⟩, fun _ _ hp => ⟨hp, hr⟩⟩

end CatenaLean.Stdlib
