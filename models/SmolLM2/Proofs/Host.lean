import SmolLM2.Proofs.Blocks
import SmolLM2.Proofs.Initialization
import CatenaLean.Logic.Host

namespace CatenaLean.Models.SmolLM2.Internal
set_option maxRecDepth 8192
set_option maxHeartbeats 8000000

private theorem host_pre
    (proof : HostDerives scale fs env P' c Q R) (entails : Entails P P') :
    HostDerives scale fs env P c Q R :=
  .consequence entails proof (fun _ _ h => h) (fun _ _ h => h)

/-- A launch returns the caller's store and the updated arena. Scratch locals
belong to the child; only heap changes and remaining credits cross the launch. -/
theorem launch_derives (gridName : names "g") (grid : entry "g" = .grid forwardGrid)
    (fragment : BarrierFree body)
    (proof : ∀ ctx, Derives scale (fun _ => False) ⟨0, 0⟩ Stdlib.functions env ctx
      (Ready scale arena span (budget + credits body) (fun _ => False) (fun _ => .u64 0))
      body (Ready scale arena span budget (fun _ => False) (fun _ => .u64 0))
      (fun _ _ => False)) :
    HostDerives scale Stdlib.functions env
      (Ready scale arena span (budget + credits (.parallelFor "g" body)) names entry)
      (.parallelFor "g" body) (Ready scale arena span budget names entry) R := by
  apply HostDerives.singletonParallelFor
  · intro s r h
    exact (h.2.2.2 "g" gridName).trans grid
  intro caller
  apply CommandDerives.pointwise
  rintro _ owned ⟨rfl, ready⟩
  apply CommandDerives.sequential fragment
  apply Derives.consequence (P' := Ready scale arena span (budget + credits body)
    (fun _ => False) (fun _ => .u64 0))
    (Q' := Ready scale arena span budget (fun _ => False) (fun _ => .u64 0))
    (R' := fun _ _ => False) _ (proof _) _ _
  · rintro _ _ ⟨rfl, rfl⟩
    exact ⟨ready.1, ready.2.1, ready.2.2.1, fun _ h => h.elim⟩
  · intro _ _ done
    exact ⟨ready.1, done.2.1, done.2.2.1, ready.2.2.2⟩
  · intro _ _ h; exact h.elim

private theorem host_seq (outside : ∀ x, names x → x ∉ modified (.seq a b))
    (first : (∀ x, names x → x ∉ modified a) →
      HostDerives scale Stdlib.functions env
        (Ready scale arena span (budget + credits b + credits a) names entry) a
        (Ready scale arena span (budget + credits b) names entry) R)
    (second : (∀ x, names x → x ∉ modified b) →
      HostDerives scale Stdlib.functions env
        (Ready scale arena span (budget + credits b) names entry) b
        (Ready scale arena span budget names entry) R) :
    HostDerives scale Stdlib.functions env
      (Ready scale arena span (budget + credits (.seq a b)) names entry) (.seq a b)
      (Ready scale arena span budget names entry) R := by
  have oa : ∀ x, names x → x ∉ modified a := by
    intro x h m; exact outside x h (List.mem_append_left _ m)
  have ob : ∀ x, names x → x ∉ modified b := by
    intro x h m; exact outside x h (List.mem_append_right _ m)
  simpa [credits, Nat.add_assoc, Nat.add_comm, Nat.add_left_comm] using HostDerives.seq (first oa) (second ob)

private theorem guard_eval (hx : s x = .u64 (BitVec.ofNat 64 i))
    (small : i < 2^64) (evaluated : bound.eval s none = some (.u64 limit)) :
    (guard x bound).eval s none = some (decide (i < limit.toNat)) := by
  simp [guard, BExpr.eval, AExpr.eval, hx, evaluated, Value.le, Nat.mod_eq_of_lt small]
  by_cases h : i < limit.toNat
  · have hn : ¬ limit.toNat ≤ i := by omega
    simp [h, hn]
  · have hn : limit.toNat ≤ i := by omega
    simp [h, hn]

/-- The existing loop rule with a credit invariant for an ordinary counted loop. -/
private theorem host_for (safe : x ≠ "arena") (type : localType x = .u64)
    (boundEval : Evaluates bound .u64)
    (fresh : x ∉ modified body)
    (outside : ∀ y, names y → y ∉ modified (forLoop x bound body))
    (gridName : names "g") (grid : entry "g" = .grid forwardGrid)
    (bodyProof : ∀ budget names entry, names "g" → entry "g" = .grid forwardGrid → (∀ y, names y → y ∉ modified body) →
      HostDerives scale Stdlib.functions env
        (Ready scale arena span (budget + SmolLM2.Internal.credits body) names entry) body
        (Ready scale arena span budget names entry) R) :
    HostDerives scale Stdlib.functions env
      (Ready scale arena span (budget + credits (forLoop x bound body)) names entry)
      (forLoop x bound body) (Ready scale arena span budget names entry) R := by
  let n : Nat := 2^64 - 1
  have small : n < 2^64 := by decide
  have notKeep : ¬ names x := by
    intro hx; exact outside x hx (by simp [modified, forLoop])
  have bodyOutside : ∀ y, names y ∨ y = x → y ∉ modified body := by
    intro y hy
    rcases hy with hy | rfl
    · intro m; exact outside y hy (by simp [modified, forLoop, m])
    · exact fresh
  have cost : credits (forLoop x bound body) = n * (SmolLM2.Internal.credits body + 1) := by
    simp only [forLoop, credits, guard, Nat.add_zero, Nat.zero_add]
    rfl
  rw [cost]
  let J : Assertion := fun s r => ∃ i, i ≤ n ∧
    s x = .u64 (BitVec.ofNat 64 i) ∧
    Ready scale arena span (budget + (n-i)*(SmolLM2.Internal.credits body+1)) names entry s r
  let P : Assertion := fun s r => ∃ i, i < n ∧
    s x = .u64 (BitVec.ofNat 64 i) ∧
    Ready scale arena span (budget + (n-(i+1))*(SmolLM2.Internal.credits body+1) + SmolLM2.Internal.credits body) names entry s r
  have evaluates : ∀ s r, J s r → ∃ result, (guard x bound).eval s none = some result := by
    rintro s r ⟨i, hi, hx, typed, _⟩
    obtain ⟨limit, evaluated⟩ := boundEval span s typed
    exact ⟨_, guard_eval hx (Nat.lt_of_le_of_lt hi small) (evaluated none)⟩
  have spend : Entails (and J (pure (fun s => (guard x bound).eval s none = some true)))
      (star scale (Assertion.owns (credit 1)) P) := by
    rintro s r ⟨⟨i, hi, hx, typed, own, credits, keep⟩, active⟩
    obtain ⟨limit, evaluated⟩ := boundEval span s typed
    have he := guard_eval hx (Nat.lt_of_le_of_lt hi small) (evaluated none)
    change (guard x bound).eval s none = some true at active
    rw [he] at active
    have ltLimit : i < limit.toNat := of_decide_eq_true (Option.some.inj active)
    have lt : i < n := by have := limit.isLt; dsimp [n]; omega
    have split : (n-i)*(SmolLM2.Internal.credits body+1) = (n-(i+1))*(SmolLM2.Internal.credits body+1) + SmolLM2.Internal.credits body + 1 := by
      have eq : n-i = (n-(i+1))+1 := by omega
      rw [eq, Nat.add_mul]; omega
    apply supply_credit own.valid (by omega)
    exact ⟨i, lt, hx, typed, own.credits _, by dsimp; omega, keep⟩
  have step : HostDerives scale Stdlib.functions env P
      (.seq body (.assign x (.add (.var x) (.lit 1)))) J R := by
    apply HostDerives.pointwise
    rintro s r ⟨i, hi, hx, typed, own, credits, keep⟩
    let remaining := budget + (n-(i+1))*(SmolLM2.Internal.credits body+1)
    have block := bodyProof remaining (fun y => names y ∨ y = x) s (Or.inl gridName) ((keep "g" gridName).trans grid) bodyOutside
    apply HostDerives.seq (Q := Ready scale arena span remaining (fun y => names y ∨ y = x) s)
    · apply host_pre block
      rintro _ _ ⟨rfl, rfl⟩
      exact ⟨typed, own, credits, fun _ _ => rfl⟩
    · apply host_pre (.sequential (c := .assign x (.add (.var x) (.lit 1))) trivial Derives.assign)
      rintro s' r' ⟨typed', own', credits', kept⟩
      have hx' : s' x = .u64 (BitVec.ofNat 64 i) := (kept _ (Or.inr rfl)).trans hx
      refine ⟨.u64 (BitVec.ofNat 64 (i+1)), ?_, i+1, by omega, by simp,
        typed'.update_as safe type (BitVec.ofNat 64 (i+1)), own', credits', ?_⟩
      · simp [AExpr.eval, hx', Value.arithmetic, ArithmeticOp.evalUInt, BitVec.ofNat_add]
      · apply Keep.update (names := names) _ notKeep
        intro y hy; exact (kept y (Or.inl hy)).trans (keep y hy)
  apply HostDerives.seq (Q := J)
  · apply host_pre (.sequential (c := .assign x (lit 0)) trivial Derives.assign)
    rintro s r ⟨typed, own, credits, keep⟩
    exact ⟨.u64 0, rfl, 0, Nat.zero_le _, by simp,
      typed.update_as safe type 0, own, credits, keep.update notKeep⟩
  · refine HostDerives.consequence (fun _ _ h => h) (HostDerives.loop evaluates spend step) ?_
      (fun _ _ h => h)
    rintro s r ⟨⟨i, hi, hx, typed, own, credits, keep⟩, inactive⟩
    exact ⟨typed, own, Nat.le_trans (Nat.le_add_right _ _) credits, keep⟩


syntax "smol_host" ident ident ident : tactic
open Lean Elab Tactic Meta in
elab_rules : tactic
  | `(tactic| smol_host $positive:ident $bounded:ident $binding:ident) => do
    let target ← whnf (← instantiateMVars (← (← getMainGoal).getType))
    let args := target.getAppArgs
    unless target.getAppFn.isConstOf ``CommandDerives && args.size == 8 do
      throwError "Expected a CommandDerives goal, got {target}"
    let stmt ← whnf args[5]!
    match stmt.getAppFn.constName? with
    | some ``Stmt.skip => evalTactic (← `(tactic| exact HostDerives.sequential trivial Derives.skip))
    | some ``Stmt.seq => do
        evalTactic (← `(tactic| apply host_seq (by assumption)))
        evalTactic (← `(tactic| all_goals (intros; smol_host $positive $bounded $binding)))
    | some ``Stmt.parallelFor => do
        let body := stmt.getAppArgs[1]!
        let lemma := match body.getAppFn.constName? with
          | some ``embedding => `CatenaLean.Models.SmolLM2.Internal.embedding_derives
          | some ``linear => `CatenaLean.Models.SmolLM2.Internal.linear_derives
          | some ``rmsNorm => `CatenaLean.Models.SmolLM2.Internal.rmsNorm_derives
          | some ``residual => `CatenaLean.Models.SmolLM2.Internal.residual_derives
          | some ``rope => `CatenaLean.Models.SmolLM2.Internal.rope_derives
          | some ``attention => `CatenaLean.Models.SmolLM2.Internal.attention_derives
          | some ``feedForwardGate => `CatenaLean.Models.SmolLM2.Internal.feedForwardGate_derives
          | _ => Name.anonymous
        if lemma == Name.anonymous then throwError "No stage proof for {body}"
        let lemma := mkIdent lemma
        evalTactic (← `(tactic| first
          | apply launch_derives (by assumption) (by assumption)
            · simp [BarrierFree, embedding, feedForwardGate, linear, rmsNorm, residual,
                rope, attention, read, write, loadWord, storeWord, forLoop, sequence]
            · intro ctx
              apply $lemma
              all_goals first | assumption | eval_expr | (intro _ h; exact h.elim)))
    | _ => throwError "No host rule for {stmt}"

/-- Every decoder stage is a separate host launch. The common invariant returns
full arena ownership and keeps the host's layer index between launches. -/
theorem decoderLayer_derives (hn : Evaluates n .u64)
    (positive : 0 < span) (bounded : span < 2^64)
    (binding : env "arena" = some (.global, arena))
    (gridName : names "g") (grid : entry "g" = .grid forwardGrid)
    (outside : ∀ x, names x → x ∉ modified (decoderLayer n (runtimeLayout n))) :
    HostDerives scale Stdlib.functions env
      (Ready scale arena span (budget + credits (decoderLayer n (runtimeLayout n))) names entry)
      (decoderLayer n (runtimeLayout n)) (Ready scale arena span budget names entry) R := by
  simp only [decoderLayer, List.map_cons, List.map_nil, sequence] at outside ⊢
  smol_host positive bounded binding

theorem forward_derives (positive : 0 < span) (bounded : span < 2^64)
    (binding : env "arena" = some (.global, arena))
    (gridName : names "g") (grid : entry "g" = .grid forwardGrid)
    (outside : ∀ x, names x → x ∉ modified forwardCode) :
    HostDerives scale Stdlib.functions env
      (Ready scale arena span (budget + credits forwardCode) names entry)
      forwardCode (Ready scale arena span budget names entry) R := by
  simp only [forwardCode, sequence] at outside ⊢
  apply host_seq (by assumption)
  · intro; smol_host positive bounded binding
  · intro
    apply host_seq (by assumption)
    · intro
      apply host_for (by decide) rfl (by eval_expr)
        (by simp [modified, decoderLayer, sequence]) (by assumption) gridName grid
      intro budget names entry gridName grid outside
      exact decoderLayer_derives (by eval_expr) positive bounded binding gridName grid outside
    · intro; smol_host positive bounded binding

end CatenaLean.Models.SmolLM2.Internal
