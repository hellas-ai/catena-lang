import Qwen3.Proofs.LinearRegions
import Qwen3.Proofs.NormRegions
import Qwen3.Proofs.AttentionRegions
import Qwen3.Proofs.Embedding
import Qwen3.Proofs.Gate
import Qwen3.Proofs.Rope
import Qwen3.Proofs.Residual
import Qwen3.Proofs.HostLoops

namespace CatenaLean.Models.Qwen3.Proofs
namespace Forward
open Stdlib.TiledMatmul

/-- A fixed upper bound per launch leaves room for every valid prompt and shape. -/
def launchBudget : Nat := 2^64

def Own (initial : OwnedMemory) (r : Resource) : Prop :=
  r.Valid scale ∧ r.TokenFree ∧ OwnedMemory.HasShares (fun a => OwnedCell.amount (initial a)) r.memory

theorem Own.preserve (own : Own initial before) (valid : after.Valid scale) (free : after.TokenFree)
    (shape : OwnedMemory.HasShares (fun a => OwnedCell.amount (before.memory a)) after.memory) : Own initial after :=
  ⟨valid, free, fun a => (shape a).trans (own.2.2 a)⟩

theorem Own.full (own : Own initial r)
    (full : ∀ a, OwnedCell.amount (initial a) = 0 ∨ OwnedCell.amount (initial a) = scale.denominator) :
    ∀ a, OwnedCell.amount (r.memory a) = 0 ∨ OwnedCell.amount (r.memory a) = scale.denominator := by
  intro a; rw [own.2.2 a]; exact full a

theorem Own.present (own : Own initial r) (present : OwnedCell.amount (initial a) ≠ 0) :
    OwnedCell.amount (r.memory a) ≠ 0 := by rw [own.2.2 a]; exact present

structure Buffers (env : MemoryEnv) (rows : Nat) (initial : OwnedMemory) where
  weights : MemRef
  tokens : MemRef
  workspace : MemRef
  logits : MemRef
  weightBinding : env "weights" = some (.global, weights)
  tokenBinding : env "tokens" = some (.global, tokens)
  workspaceBinding : env "workspace" = some (.global, workspace)
  logitsBinding : env "logits" = some (.global, logits)
  weightsWorkspace : weights ≠ workspace
  weightsLogits : weights ≠ logits
  workspaceLogits : workspace ≠ logits
  tokensWorkspace : tokens ≠ workspace
  tokensWeights : tokens ≠ weights
  length : ValidLength rows
  full : ∀ a, OwnedCell.amount (initial a) = 0 ∨ OwnedCell.amount (initial a) = scale.denominator
  weightPresent : ∀ word, word < weightWords → ∀ i, i < 4 →
    OwnedCell.amount (initial (Linear.globalWord weights 0 word i)) ≠ 0
  workspacePresent : ∀ word, word < (layout rows).words → ∀ i, i < 4 →
    OwnedCell.amount (initial (Linear.globalWord workspace 0 word i)) ≠ 0
  logitsPresent : ∀ word, word < rows*vocabularySize → ∀ i, i < 4 →
    OwnedCell.amount (initial (Linear.globalWord logits 0 word i)) ≠ 0

/-- Host calls modify only the grid variable; arbitrary other caller locals survive. -/
def Ready (initial : OwnedMemory) (entry : State) (budget : Nat) : Assertion :=
  fun s r => Unchanged ["g"] entry s ∧ Own initial r ∧ budget ≤ r.credits

theorem launch
    (costBound : cost ≤ launchBudget)
    (proof : ∀ caller original, Unchanged ["g"] entry caller → Own initial original →
      reserve+launchBudget ≤ original.credits →
      CommandDerives scale Stdlib.functions env none (fun s r => s = caller ∧ r = original) code
        (fun s r => s = caller.update "g" (.grid grid) ∧ r.Valid scale ∧ r.TokenFree ∧
          OwnedMemory.HasShares (fun a => OwnedCell.amount (original.memory a)) r.memory ∧
          original.credits-cost ≤ r.credits) R) :
    CommandDerives scale Stdlib.functions env none (Ready initial entry (reserve+launchBudget)) code
      (Ready initial entry reserve) R := by
  apply CommandDerives.pointwise
  rintro caller original ⟨keep, own, enough⟩
  refine CommandDerives.consequence (fun _ _ h => h) (proof caller original keep own enough) ?_ (fun _ _ h => h)
  rintro s r ⟨rfl, valid, free, shape, credits⟩
  exact ⟨Unchanged.update keep (by simp), own.preserve valid free shape, by omega⟩

/-- Offset expressions depend only on the two host parameters used by the model. -/
def ParameterExpr : AExpr → Prop
  | .lit _ => True
  | .var x => x = "n" ∨ x = "layer"
  | .add a b | .mul a b => ParameterExpr a ∧ ParameterExpr b
  | _ => False

theorem ParameterExpr.uniform (h : ParameterExpr e) : ∀ s ctx, e.eval s ctx = e.eval s none := by
  induction e <;> simp only [ParameterExpr] at h <;> try contradiction
  all_goals first
    | intro s ctx; rfl
    | rename_i a b ha hb
      intro s ctx
      simp only [AExpr.eval, ha h.1 s ctx, hb h.2 s ctx]

theorem ParameterExpr.reads (h : ParameterExpr e) : ∀ x, x ∈ e.reads → x = "n" ∨ x = "layer" := by
  induction e <;> simp only [ParameterExpr] at h <;> try contradiction
  case lit => intro x hx; simp [AExpr.reads] at hx
  case var name =>
    intro x hx
    have eq : x = name := by simpa [AExpr.reads] using hx
    exact eq ▸ h
  case add a b ha hb =>
    intro x hx
    simp only [AExpr.reads, List.mem_append] at hx
    exact hx.elim (ha h.1 x) (hb h.2 x)
  case mul a b ha hb =>
    intro x hx
    simp only [AExpr.reads, List.mem_append] at hx
    exact hx.elim (ha h.1 x) (hb h.2 x)

theorem ParameterExpr.eval (h : ParameterExpr e) (keep : Unchanged names entry s)
    (nFree : ("n" : Var) ∉ names) (layerFree : ("layer" : Var) ∉ names) : e.eval s ctx = e.eval entry none := by
  rw [h.uniform]
  apply keep.eval
  intro x hx
  rcases h.reads x hx with rfl | rfl <;> assumption

structure Region (env : MemoryEnv) (initial : OwnedMemory) (entry : State) (t : Tensor) (count : Nat) where
  memory : MemRef
  base : Nat
  binding : env t.memory = some (.global, memory)
  expression : ParameterExpr t.offset
  evaluates : t.offset.eval entry none = some (.u64 (BitVec.ofNat 64 base))
  bound : (base+count)*4 < 2^64
  present : ∀ word, word < count → ∀ i, i < 4 →
    OwnedCell.amount (initial (Linear.globalWord memory base word i)) ≠ 0

theorem Region.reads {names : List Var} (r : Region env initial entry t count)
    (nFree : ("n" : Var) ∉ names) (layerFree : ("layer" : Var) ∉ names) :
    ∀ x, x ∈ t.offset.reads → x ∉ names := by
  intro x hx
  rcases r.expression.reads x hx with rfl | rfl <;> assumption

def Buffers.workspaceRegion (b : Buffers env rows initial)
    (expr : ParameterExpr offset) (eval : offset.eval entry none = some (.u64 (BitVec.ofNat 64 base)))
    (inside : base+count ≤ (layout rows).words) : Region env initial entry (scratch offset) count where
  memory := b.workspace
  base := base
  binding := b.workspaceBinding
  expression := expr
  evaluates := eval
  bound := by have h := (sizes_bounded b.length).2.2.1; simp only [workspaceBytes] at h; omega
  present := by
    intro word hw i hi
    simpa only [Linear.globalWord, Nat.zero_add] using b.workspacePresent (base+word) (by omega) i hi

def Buffers.weightRegion (b : Buffers env rows initial)
    (expr : ParameterExpr offset) (eval : offset.eval entry none = some (.u64 (BitVec.ofNat 64 base)))
    (inside : base+count ≤ weightWords) : Region env initial entry (tensor "weights" offset) count where
  memory := b.weights
  base := base
  binding := b.weightBinding
  expression := expr
  evaluates := eval
  bound := by
    have h : weightWords*4 < 2^64 := by decide
    omega
  present := by
    intro word hw i hi
    simpa only [Linear.globalWord, Nat.zero_add] using b.weightPresent (base+word) (by omega) i hi

def Buffers.logitsRegion (b : Buffers env rows initial) : Region env initial entry (tensor "logits") (rows*vocabularySize) where
  memory := b.logits
  base := 0
  binding := b.logitsBinding
  expression := trivial
  evaluates := rfl
  bound := by simpa [logitsBytes, Nat.mul_comm, Nat.mul_left_comm, Nat.mul_assoc] using (sizes_bounded b.length).2.2.2
  present := b.logitsPresent

end Forward
end CatenaLean.Models.Qwen3.Proofs
