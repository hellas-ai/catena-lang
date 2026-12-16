import Lean
import Qwen3.Proofs.Memory
import Qwen3.Proofs.Loops

namespace CatenaLean.Models.Qwen3.Internal
open Stdlib
set_option maxRecDepth 8192
set_option maxHeartbeats 8000000

syntax "qwen_runtime_call" : tactic
macro_rules
  | `(tactic| qwen_runtime_call) => `(tactic|
    first
    | apply call_rule u8ToU64 ⟨"x", .u8⟩ ⟨"result", .u64⟩ rfl (by rfl)
        (fun _ => rfl) (fun _ _ _ hp => hp.2) rfl (by first | assumption | decide)
      · qwen_eval_expr
      · first | assumption | rfl
      · intro value; rfl
      · assumption
    | apply call_rule u64ToU8 ⟨"x", .u64⟩ ⟨"result", .u8⟩ rfl (by rfl)
        (fun _ => rfl) (fun _ _ _ hp => hp.2) rfl (by first | assumption | decide)
      · qwen_eval_expr
      · first | assumption | rfl
      · intro value; rfl
      · assumption
    | apply call_rule u64BitsToF32 ⟨"x", .u64⟩ ⟨"result", .f32⟩ rfl (by rfl)
        (fun _ => rfl) (fun _ _ _ hp => hp.2) rfl (by first | assumption | decide)
      · qwen_eval_expr
      · first | assumption | rfl
      · intro value; rfl
      · assumption
    | apply call_rule f32BitsToU64 ⟨"x", .f32⟩ ⟨"result", .u64⟩ rfl (by rfl)
        (fun _ => rfl) (fun _ _ _ hp => hp.2) rfl (by first | assumption | decide)
      · qwen_eval_expr
      · first | assumption | rfl
      · intro value; rfl
      · assumption
    | apply call_rule u64ToF32 ⟨"x", .u64⟩ ⟨"result", .f32⟩ rfl (by rfl)
        (fun _ => rfl) (fun _ _ _ hp => hp.2) rfl (by first | assumption | decide)
      · qwen_eval_expr
      · first | assumption | rfl
      · intro value; rfl
      · assumption
    | apply call_rule f32Neg ⟨"x", .f32⟩ ⟨"result", .f32⟩ rfl (by rfl)
        (fun _ => rfl) (fun _ _ _ hp => hp.2) rfl (by first | assumption | decide)
      · qwen_eval_expr
      · first | assumption | rfl
      · intro value; rfl
      · assumption
    | apply call_rule f32Sqrt ⟨"x", .f32⟩ ⟨"result", .f32⟩ rfl (by rfl)
        (fun _ => rfl) (fun _ _ _ hp => hp.2) rfl (by first | assumption | decide)
      · qwen_eval_expr
      · first | assumption | rfl
      · intro value; rfl
      · assumption
    | apply call_rule f32Exp ⟨"x", .f32⟩ ⟨"result", .f32⟩ rfl (by rfl)
        (fun _ => rfl) (fun _ _ _ hp => hp.2) rfl (by first | assumption | decide)
      · qwen_eval_expr
      · first | assumption | rfl
      · intro value; rfl
      · assumption
    | apply call_rule f32Sin ⟨"x", .f32⟩ ⟨"result", .f32⟩ rfl (by rfl)
        (fun _ => rfl) (fun _ _ _ hp => hp.2) rfl (by first | assumption | decide)
      · qwen_eval_expr
      · first | assumption | rfl
      · intro value; rfl
      · assumption
    | apply call_rule f32Cos ⟨"x", .f32⟩ ⟨"result", .f32⟩ rfl (by rfl)
        (fun _ => rfl) (fun _ _ _ hp => hp.2) rfl (by first | assumption | decide)
      · qwen_eval_expr
      · first | assumption | rfl
      · intro value; rfl
      · assumption
    | apply binary_call_rule f32Pow ⟨"x", .f32⟩ ⟨"y", .f32⟩ ⟨"result", .f32⟩ rfl (by rfl)
        (fun _ => rfl) (fun _ _ _ hp => hp.2) rfl (by first | assumption | decide)
      · qwen_eval_expr
      · qwen_eval_expr
      · first | assumption | rfl
      · intro value; rfl
      · assumption
    | apply binary_call_rule f32Max ⟨"x", .f32⟩ ⟨"y", .f32⟩ ⟨"result", .f32⟩ rfl (by rfl)
        (fun _ => rfl) (fun _ _ _ hp => hp.2) rfl (by first | assumption | decide)
      · qwen_eval_expr
      · qwen_eval_expr
      · first | assumption | rfl
      · intro value; rfl
      · assumption)

syntax "qwen_prove_block" ident ident ident : tactic
open Lean Elab Tactic Meta in
elab_rules : tactic
  | `(tactic| qwen_prove_block $positive:ident $bounded:ident $binding:ident) => do
    let goal ← getMainGoal
    let target ← whnf (← instantiateMVars (← goal.getType))
    let args := target.getAppArgs
    unless target.getAppFn.isConstOf ``Derives && args.size == 10 do
      throwError "Expected a Derives goal, got {target}"
    let stmt := args[7]!
    let name := stmt.getAppFn.constName?
    let candidate := match name with
      | some ``loadWord => some `CatenaLean.Models.Qwen3.Internal.load_bits_derives
      | some ``storeWord => some `CatenaLean.Models.Qwen3.Internal.store_word_derives
      | some ``read => some `CatenaLean.Models.Qwen3.Internal.read_derives
      | some ``write => some `CatenaLean.Models.Qwen3.Internal.write_derives
      | some ``linear => some `CatenaLean.Models.Qwen3.Internal.linear_derives
      | some ``rmsNorm => some `CatenaLean.Models.Qwen3.Internal.rmsNorm_derives
      | some ``residual => some `CatenaLean.Models.Qwen3.Internal.residual_derives
      | some ``rope => some `CatenaLean.Models.Qwen3.Internal.rope_derives
      | some ``attention => some `CatenaLean.Models.Qwen3.Internal.attention_derives
      | _ => none
    if let some lemma := candidate then
      if (← getEnv).contains lemma then
        let lemma := mkIdent lemma
        let token := mkIdent `CatenaLean.Models.Qwen3.Internal.load_token_derives
        evalTactic (← `(tactic|
          first
          | apply $lemma <;> first | assumption | qwen_eval_expr | rfl | decide | omega
          | apply $token <;> first | assumption | qwen_eval_expr | rfl))
        return
    if name == some ``forLoop then
      evalTactic (← `(tactic| refine for_rule (by decide) (by rfl) (by qwen_eval_expr)
        (by simp [modified, forLoop, sequence, read, write, loadWord, storeWord, decoderLayer, linear, rmsNorm, residual, rope, attention]) (by assumption) ?_))
    else
      let stmt ← whnf stmt
      match stmt.getAppFn.constName? with
      | some ``Stmt.skip => evalTactic (← `(tactic| exact Derives.skip))
      | some ``Stmt.seq => evalTactic (← `(tactic| apply seq_rule (by assumption)))
      | some ``Stmt.ifThenElse => evalTactic (← `(tactic|
          refine branch_rule (by qwen_eval_expr) (by qwen_eval_expr) (by assumption) ?_ ?_))
      | some ``Stmt.assign => evalTactic (← `(tactic|
          exact assign_rule (by decide) (by qwen_eval_expr) (by assumption)))
      | some ``Stmt.read => evalTactic (← `(tactic|
          exact read_rule (by decide) $positive $bounded $binding (by qwen_eval_expr) rfl (by assumption)))
      | some ``Stmt.write => evalTactic (← `(tactic|
          exact write_rule $positive $bounded $binding (by qwen_eval_expr) (by qwen_eval_expr)))
      | some ``Stmt.call => evalTactic (← `(tactic| qwen_runtime_call))
      | _ => throwError "No block rule for {stmt}"
    evalTactic (← `(tactic| all_goals (intros; qwen_prove_block $positive $bounded $binding)))

theorem load_bits_derives (he : Evaluates index .u64)
    (positive : 0 < span) (bounded : span < 2^64)
    (binding : env "arena" = some (.global, arena))
    (outside : ∀ x, names x → x ∉ modified (loadWord "bits" index)) :
    Derives scale table thread Stdlib.functions env ctx
      (Ready scale arena span (budget + credits (loadWord "bits" index)) names entry)
      (loadWord "bits" index) (Ready scale arena span budget names entry) R := by
  simp only [loadWord, sequence, List.map_cons, List.map_nil, lit, v] at outside ⊢
  qwen_prove_block positive bounded binding

theorem load_token_derives (he : Evaluates index .u64)
    (positive : 0 < span) (bounded : span < 2^64)
    (binding : env "arena" = some (.global, arena))
    (outside : ∀ x, names x → x ∉ modified (loadWord "token" index)) :
    Derives scale table thread Stdlib.functions env ctx
      (Ready scale arena span (budget + credits (loadWord "token" index)) names entry)
      (loadWord "token" index) (Ready scale arena span budget names entry) R := by
  simp only [loadWord, sequence, List.map_cons, List.map_nil, lit, v] at outside ⊢
  qwen_prove_block positive bounded binding

theorem store_word_derives (hi : Evaluates index .u64) (hv : Evaluates value .u64)
    (positive : 0 < span) (bounded : span < 2^64)
    (binding : env "arena" = some (.global, arena))
    (outside : ∀ x, names x → x ∉ modified (storeWord index value)) :
    Derives scale table thread Stdlib.functions env ctx
      (Ready scale arena span (budget + credits (storeWord index value)) names entry)
      (storeWord index value) (Ready scale arena span budget names entry) R := by
  simp only [storeWord, sequence, List.map_cons, List.map_nil, lit, v] at outside ⊢
  qwen_prove_block positive bounded binding

theorem read_derives (safe : out ≠ "arena") (he : Evaluates (cell base index) .u64) (type : localType out = .f32)
    (positive : 0 < span) (bounded : span < 2^64)
    (binding : env "arena" = some (.global, arena))
    (outside : ∀ x, names x → x ∉ modified (read out base index)) :
    Derives scale table thread Stdlib.functions env ctx
      (Ready scale arena span (budget + credits (read out base index)) names entry)
      (read out base index) (Ready scale arena span budget names entry) R := by
  simp only [read] at outside ⊢
  qwen_prove_block positive bounded binding

theorem write_derives (hi : Evaluates (cell base index) .u64) (hv : Evaluates value .f32)
    (positive : 0 < span) (bounded : span < 2^64)
    (binding : env "arena" = some (.global, arena))
    (outside : ∀ x, names x → x ∉ modified (write base index value)) :
    Derives scale table thread Stdlib.functions env ctx
      (Ready scale arena span (budget + credits (write base index value)) names entry)
      (write base index value) (Ready scale arena span budget names entry) R := by
  simp only [write] at outside ⊢
  qwen_prove_block positive bounded binding

theorem linear_derives (n src dst weights : AExpr) (input output : Nat)
    (hn : Evaluates n .u64) (hs : Evaluates src .u64) (hd : Evaluates dst .u64) (hw : Evaluates weights .u64)
    (positive : 0 < span) (bounded : span < 2^64)
    (binding : env "arena" = some (.global, arena))
    (outside : ∀ x, names x → x ∉ modified (linear n input output src dst weights)) :
    Derives scale table thread Stdlib.functions env ctx
      (Ready scale arena span (budget + credits (linear n input output src dst weights)) names entry)
      (linear n input output src dst weights) (Ready scale arena span budget names entry) R := by
  simp only [linear, sequence, matrixIndex, lit, fbits, v] at outside ⊢
  qwen_prove_block positive bounded binding

theorem rmsNorm_derives (n src dst weights : AExpr) (width : Nat)
    (hn : Evaluates n .u64) (hs : Evaluates src .u64) (hd : Evaluates dst .u64) (hw : Evaluates weights .u64)
    (positive : 0 < span) (bounded : span < 2^64)
    (binding : env "arena" = some (.global, arena))
    (outside : ∀ x, names x → x ∉ modified (rmsNorm n width src dst weights)) :
    Derives scale table thread Stdlib.functions env ctx
      (Ready scale arena span (budget + credits (rmsNorm n width src dst weights)) names entry)
      (rmsNorm n width src dst weights) (Ready scale arena span budget names entry) R := by
  simp only [rmsNorm, sequence, matrixIndex, lit, fbits, fnat, v] at outside ⊢
  qwen_prove_block positive bounded binding

theorem residual_derives (n src dst : AExpr)
    (hn : Evaluates n .u64) (hs : Evaluates src .u64) (hd : Evaluates dst .u64)
    (positive : 0 < span) (bounded : span < 2^64)
    (binding : env "arena" = some (.global, arena))
    (outside : ∀ x, names x → x ∉ modified (residual n src dst)) :
    Derives scale table thread Stdlib.functions env ctx
      (Ready scale arena span (budget + credits (residual n src dst)) names entry)
      (residual n src dst) (Ready scale arena span budget names entry) R := by
  simp only [residual, sequence, lit, v] at outside ⊢
  qwen_prove_block positive bounded binding

theorem rope_derives (n base : AExpr) (heads : Nat)
    (hn : Evaluates n .u64) (hb : Evaluates base .u64)
    (positive : 0 < span) (bounded : span < 2^64)
    (binding : env "arena" = some (.global, arena))
    (outside : ∀ x, names x → x ∉ modified (rope n heads base)) :
    Derives scale table thread Stdlib.functions env ctx
      (Ready scale arena span (budget + credits (rope n heads base)) names entry)
      (rope n heads base) (Ready scale arena span budget names entry) R := by
  simp only [rope, sequence, lit, fbits, fnat, v] at outside ⊢
  qwen_prove_block positive bounded binding

theorem attention_derives (n : AExpr) (hn : Evaluates n .u64)
    (positive : 0 < span) (bounded : span < 2^64)
    (binding : env "arena" = some (.global, arena))
    (outside : ∀ x, names x → x ∉ modified (attention n (runtimeLayout n))) :
    Derives scale table thread Stdlib.functions env ctx
      (Ready scale arena span (budget + credits (attention n (runtimeLayout n))) names entry)
      (attention n (runtimeLayout n)) (Ready scale arena span budget names entry) R := by
  simp only [attention, runtimeLayout, sequence, lit, fbits, fnat, v] at outside ⊢
  qwen_prove_block positive bounded binding

theorem feedForwardGate_derives (hn : Evaluates n .u64)
    (positive : 0 < span) (bounded : span < 2^64)
    (binding : env "arena" = some (.global, arena))
    (outside : ∀ x, names x → x ∉ modified (feedForwardGate n (runtimeLayout n))) :
    Derives scale table thread Stdlib.functions env ctx
      (Ready scale arena span (budget + credits (feedForwardGate n (runtimeLayout n))) names entry)
      (feedForwardGate n (runtimeLayout n)) (Ready scale arena span budget names entry) R := by
  simp only [feedForwardGate, runtimeLayout, sequence, lit, fbits, v] at outside ⊢
  qwen_prove_block positive bounded binding

theorem embedding_derives (hn : Evaluates n .u64)
    (positive : 0 < span) (bounded : span < 2^64)
    (binding : env "arena" = some (.global, arena))
    (outside : ∀ x, names x → x ∉ modified (embedding n (runtimeLayout n))) :
    Derives scale table thread Stdlib.functions env ctx
      (Ready scale arena span (budget + credits (embedding n (runtimeLayout n))) names entry)
      (embedding n (runtimeLayout n)) (Ready scale arena span budget names entry) R := by
  simp only [embedding, runtimeLayout, sequence, matrixIndex, cell, lit, v] at outside ⊢
  qwen_prove_block positive bounded binding

end CatenaLean.Models.Qwen3.Internal
