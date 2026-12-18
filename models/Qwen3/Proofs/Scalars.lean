import Qwen3.Proofs.Kernel

namespace CatenaLean.Models.Qwen3.Proofs

/-- Runtime scalar calls preserve the caller's ownership and synchronization state. -/
theorem scalar_call (f : Function) (ip op : Parameter)
    {value : ip.type.Denote}
    (signature : f.signature = ⟨[ip], [op]⟩)
    (lookup : Stdlib.functions.resolve name = some (f, prior))
    (pre : ∀ inputs, f.contract.pre inputs Resource.empty)
    (post : ∀ inputs outputs r, f.contract.post inputs outputs r → r = Resource.empty)
    (host : f.domain = .host) (valid : owned.Valid scale)
    (evaluates : arg.eval entry ctx = some (Value.ofTyped ip.type value))
    (scalar : ∀ value : op.type.Denote, (Value.ofTyped op.type value).localValue = some (Value.ofTyped op.type value)) :
    Derives scale table thread Stdlib.functions env ctx
      (fun s r => s = entry ∧ r = owned) (.call [dst] name [arg])
      (fun s r => (∃ value : op.type.Denote, s dst = Value.ofTyped op.type value) ∧
        Unchanged [dst] entry s ∧ r = owned) R := by
  cases f with | mk fname sig contract behavior locals impl domain =>
    cases signature
    have call := Derives.call_preserving_resources (table := table) (thread := thread) (env := env) (R := R)
      (state := entry) (args := [arg]) (ctx := ctx) lookup (.cons value .nil)
      (by simp only [evalArgs, evaluates, bind, Option.bind_some, Values.toList]; rfl)
      (pre _) (post _) (destinations := [dst]) rfl (by simp) host valid
    refine Derives.consequence (fun _ _ h => h) call ?_ (fun _ _ h => h)
    rintro s r ⟨⟨outputs, hs⟩, hr⟩
    cases outputs with | cons result rest =>
      cases rest
      subst s; subst r
      simp only [Values.toList, State.bind, scalar]
      exact ⟨⟨result, by simp⟩, Unchanged.update Unchanged.refl (by simp), True.intro⟩

theorem neg_float (valid : owned.Valid scale)
    (evaluates : arg.eval entry ctx = some (.f32 value)) :
    Derives scale table thread Stdlib.functions env ctx
      (fun s r => s = entry ∧ r = owned) (.call [dst] "f32.neg" [arg])
      (fun s r => (∃ value, s dst = .f32 value) ∧ Unchanged [dst] entry s ∧ r = owned) R :=
  scalar_call Stdlib.f32Neg _ _ rfl rfl (fun _ => rfl) (fun _ _ _ h => h.2) rfl valid evaluates (fun _ => rfl)

theorem exp_float (valid : owned.Valid scale)
    (evaluates : arg.eval entry ctx = some (.f32 value)) :
    Derives scale table thread Stdlib.functions env ctx
      (fun s r => s = entry ∧ r = owned) (.call [dst] "f32.exp" [arg])
      (fun s r => (∃ value, s dst = .f32 value) ∧ Unchanged [dst] entry s ∧ r = owned) R :=
  scalar_call Stdlib.f32Exp _ _ rfl rfl (fun _ => rfl) (fun _ _ _ h => h.2) rfl valid evaluates (fun _ => rfl)

theorem sqrt_float (valid : owned.Valid scale)
    (evaluates : arg.eval entry ctx = some (.f32 value)) :
    Derives scale table thread Stdlib.functions env ctx
      (fun s r => s = entry ∧ r = owned) (.call [dst] "f32.sqrt" [arg])
      (fun s r => (∃ value, s dst = .f32 value) ∧ Unchanged [dst] entry s ∧ r = owned) R :=
  scalar_call Stdlib.f32Sqrt _ _ rfl rfl (fun _ => rfl) (fun _ _ _ h => h.2) rfl valid evaluates (fun _ => rfl)

theorem sin_float (valid : owned.Valid scale)
    (evaluates : arg.eval entry ctx = some (.f32 value)) :
    Derives scale table thread Stdlib.functions env ctx
      (fun s r => s = entry ∧ r = owned) (.call [dst] "f32.sin" [arg])
      (fun s r => (∃ value, s dst = .f32 value) ∧ Unchanged [dst] entry s ∧ r = owned) R :=
  scalar_call Stdlib.f32Sin _ _ rfl rfl (fun _ => rfl) (fun _ _ _ h => h.2) rfl valid evaluates (fun _ => rfl)

theorem cos_float (valid : owned.Valid scale)
    (evaluates : arg.eval entry ctx = some (.f32 value)) :
    Derives scale table thread Stdlib.functions env ctx
      (fun s r => s = entry ∧ r = owned) (.call [dst] "f32.cos" [arg])
      (fun s r => (∃ value, s dst = .f32 value) ∧ Unchanged [dst] entry s ∧ r = owned) R :=
  scalar_call Stdlib.f32Cos _ _ rfl rfl (fun _ => rfl) (fun _ _ _ h => h.2) rfl valid evaluates (fun _ => rfl)

theorem uint_float (valid : owned.Valid scale)
    (evaluates : arg.eval entry ctx = some (.u64 value)) :
    Derives scale table thread Stdlib.functions env ctx
      (fun s r => s = entry ∧ r = owned) (.call [dst] "u64.to-f32" [arg])
      (fun s r => (∃ value, s dst = .f32 value) ∧ Unchanged [dst] entry s ∧ r = owned) R :=
  scalar_call Stdlib.u64ToF32 _ _ rfl rfl (fun _ => rfl) (fun _ _ _ h => h.2) rfl valid evaluates (fun _ => rfl)

/-- Binary F32 runtime calls have no ownership effects. -/
theorem binary_float_call (f : Function)
    (signature : f.signature = ⟨[⟨"x", .f32⟩, ⟨"y", .f32⟩], [⟨"result", .f32⟩]⟩)
    (lookup : Stdlib.functions.resolve name = some (f, prior))
    (pre : ∀ inputs, f.contract.pre inputs Resource.empty)
    (post : ∀ inputs outputs r, f.contract.post inputs outputs r → r = Resource.empty)
    (host : f.domain = .host) (valid : owned.Valid scale)
    (leftEval : left.eval entry ctx = some (.f32 a))
    (rightEval : right.eval entry ctx = some (.f32 b)) :
    Derives scale table thread Stdlib.functions env ctx
      (fun s r => s = entry ∧ r = owned) (.call [dst] name [left, right])
      (fun s r => (∃ value, s dst = .f32 value) ∧ Unchanged [dst] entry s ∧ r = owned) R := by
  cases f with | mk fname sig contract behavior locals impl domain =>
    cases signature
    have call := Derives.call_preserving_resources (table := table) (thread := thread) (env := env) (R := R)
      (state := entry) (args := [left, right]) (ctx := ctx) lookup (.cons a (.cons b .nil))
      (by simp only [evalArgs, leftEval, rightEval, bind, Option.bind_some, Values.toList]; rfl)
      (pre _) (post _) (destinations := [dst]) rfl (by simp) host valid
    refine Derives.consequence (fun _ _ h => h) call ?_ (fun _ _ h => h)
    rintro s r ⟨⟨outputs, hs⟩, hr⟩
    cases outputs with | cons result rest =>
      cases rest
      subst s; subst r
      simp only [Values.toList, State.bind, Value.ofTyped, Value.localValue]
      exact ⟨⟨result, by simp⟩, Unchanged.update Unchanged.refl (by simp), True.intro⟩

theorem pow_float (valid : owned.Valid scale)
    (leftEval : left.eval entry ctx = some (.f32 a))
    (rightEval : right.eval entry ctx = some (.f32 b)) :
    Derives scale table thread Stdlib.functions env ctx
      (fun s r => s = entry ∧ r = owned) (.call [dst] "f32.pow" [left, right])
      (fun s r => (∃ value, s dst = .f32 value) ∧ Unchanged [dst] entry s ∧ r = owned) R :=
  binary_float_call Stdlib.f32Pow rfl rfl (fun _ => rfl) (fun _ _ _ h => h.2) rfl valid leftEval rightEval

theorem max_float (valid : owned.Valid scale)
    (leftEval : left.eval entry ctx = some (.f32 a))
    (rightEval : right.eval entry ctx = some (.f32 b)) :
    Derives scale table thread Stdlib.functions env ctx
      (fun s r => s = entry ∧ r = owned) (.call [dst] "f32.max" [left, right])
      (fun s r => (∃ value, s dst = .f32 value) ∧ Unchanged [dst] entry s ∧ r = owned) R :=
  binary_float_call Stdlib.f32Max rfl rfl (fun _ => rfl) (fun _ _ _ h => h.2) rfl valid leftEval rightEval

theorem make_grid (valid : owned.Valid scale) (bounded : grid.Bounded)
    (blocksEval : blocks.eval entry ctx = some (.u64 (BitVec.ofNat 64 grid.blockCount)))
    (threadsEval : threads.eval entry ctx = some (.u64 (BitVec.ofNat 64 grid.threadsPerBlock))) :
    Derives scale table thread Stdlib.functions env ctx
      (fun s r => s = entry ∧ r = owned) (.call [dst] "grid.make" [blocks, threads])
      (fun s r => s = entry.update dst (.grid grid) ∧ r = owned) R := by
  have limits := bounded
  simp only [Grid.Bounded, Grid.valid, Bool.and_eq_true, decide_eq_true_eq] at limits
  have smallB : grid.blockCount < 2^64 :=
    Nat.lt_of_le_of_lt (Nat.le_mul_of_pos_right _ limits.1.2) limits.2
  have smallT : grid.threadsPerBlock < 2^64 :=
    Nat.lt_of_le_of_lt (Nat.le_mul_of_pos_left _ limits.1.1) limits.2
  apply call_exact (f := Stdlib.makeGrid) (by rfl)
    (.cons (BitVec.ofNat 64 grid.blockCount) (.cons (BitVec.ofNat 64 grid.threadsPerBlock) .nil))
    (.cons grid .nil)
    (by simp [evalArgs, blocksEval, threadsEval, Values.toList, Value.ofTyped])
    (by
      change (Grid.mk (BitVec.ofNat 64 grid.blockCount).toNat
        (BitVec.ofNat 64 grid.threadsPerBlock).toNat).Bounded ∧ Resource.empty = Resource.empty
      simp only [BitVec.toNat_ofNat, Nat.mod_eq_of_lt smallB, Nat.mod_eq_of_lt smallT]
      exact ⟨bounded, True.intro⟩)
    ?_ (arity := rfl) (distinct := by simp) (host := rfl) valid
  intro actual r held
  cases actual with | cons result rest =>
    cases rest
    change (result.blockCount = (BitVec.ofNat 64 grid.blockCount).toNat ∧
      result.threadsPerBlock = (BitVec.ofNat 64 grid.threadsPerBlock).toNat ∧ result.Bounded) ∧ r = Resource.empty at held
    have eq : result = grid := by
      cases result; cases grid
      simp_all [Nat.mod_eq_of_lt smallB, Nat.mod_eq_of_lt smallT]
    subst result
    exact ⟨rfl, held.2⟩

end CatenaLean.Models.Qwen3.Proofs
