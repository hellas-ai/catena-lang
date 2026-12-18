import Qwen3.Proofs.CooperativeLaunch

namespace CatenaLean.Models.Qwen3.Proofs
namespace Protocols
open Stdlib.TiledMatmul

/-- Causal attention has a different iteration count per query block. Every
lane in a block still receives exactly the same barrier protocol. -/
def tokens (keys : List ThreadKey) (protocol : Nat → Protocol) : TokenMap Protocol :=
  fun key => if key ∈ keys then some (protocol key.block) else none

theorem finite : (tokens keys protocol).Finite := by
  refine ⟨keys, ?_⟩
  intro key present
  by_cases member : key ∈ keys
  · exact member
  · exact (present (by simp [tokens, member])).elim

theorem uniform : (tokens keys protocol).Uniform := by
  intro a b x y block hx hy
  simp only [tokens] at hx hy
  split at hx <;> split at hy <;> simp_all

theorem cons (absent : key ∉ keys) :
    TokenMap.Join (tokens [key] protocol) (tokens keys protocol) (tokens (key::keys) protocol) := by
  constructor
  · intro other
    by_cases same : other = key
    · subst other; exact .inr (by simp [tokens, absent])
    · exact .inl (by simp [tokens, same])
  · funext other
    by_cases same : other = key <;> simp [tokens, TokenMap.union, same]

def resource (keys : List ThreadKey) (memory : OwnedMemory) (credits : Nat)
    (protocol : Nat → Protocol) : Resource :=
  ⟨memory, credits, familyTokens keys 0, tokens keys protocol⟩

theorem valid {memory : OwnedMemory} (valid : memory.Valid scale) :
    (resource keys memory credits protocol).Valid scale :=
  ⟨valid, familyTokens_finite, finite, familyTokens_uniform, uniform⟩

theorem singleton {memory : OwnedMemory} : resource [key] memory credits protocol =
    ⟨memory, credits, TokenMap.singleton key 0, TokenMap.singleton key (protocol key.block)⟩ := by
  unfold resource
  congr 1 <;> funext other <;> simp [tokens, familyTokens, TokenMap.singleton]
  split <;> simp_all

theorem sum (distinct : keys.Nodup)
    (summed : OwnedMemory.Sum scale (keys.map memories) total) (totalValid : total.Valid scale) :
    Resource.Sum scale (keys.map (fun key => resource [key] (memories key) credits protocol))
      (resource keys total (keys.length*credits) protocol) := by
  induction keys generalizing total with
  | nil =>
    cases summed
    have empty : tokens [] protocol = TokenMap.empty := by funext key; simp [tokens, TokenMap.empty]
    have emptyPhases : familyTokens [] 0 = TokenMap.empty := by funext key; simp [familyTokens, TokenMap.empty]
    simp only [List.map_nil, List.length_nil, Nat.zero_mul, resource, empty, emptyPhases]
    exact Resource.Sum.nil
  | cons key keys ih =>
    cases summed with
    | cons joined rest =>
      have unique := List.nodup_cons.mp distinct
      have headValid := OwnedMemory.valid_left joined totalValid
      have restValid := OwnedMemory.valid_left (OwnedMemory.join_comm joined) totalValid
      refine .cons ?_ (ih unique.2 rest restValid)
      exact ⟨valid headValid, valid restValid, valid totalValid, joined,
        by simp [resource, Nat.succ_mul, Nat.add_comm], familyTokens_cons unique.1, cons unique.1⟩

end Protocols
end CatenaLean.Models.Qwen3.Proofs
