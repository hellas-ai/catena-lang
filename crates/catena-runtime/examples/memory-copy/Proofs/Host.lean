import Program
import Proofs.Memory

namespace CatenaLean.RuntimeExamples.Copy
open CatenaLean.Certification
set_option linter.unusedSimpArgs false
set_option maxRecDepth 4096
set_option maxHeartbeats 1000000

theorem argument_bindings (src dst : Mem) (n : BitVec 64) :
    MemoryEnv.bindArgs program.parameters (arguments src dst n).values.toList "src" =
      some (.global, src.memory) ∧
    MemoryEnv.bindArgs program.parameters (arguments src dst n).values.toList "dst" =
      some (.global, dst.memory) := by
  simp [program, arguments,
    Values.toList, Value.ofTyped, MemoryEnv.bindArgs, MemoryEnv.bind, Value.memoryBinding]

theorem argument_store (src dst : Mem) (n : BitVec 64) :
    (arguments src dst n).store "dst" = .mem dst ∧
    (arguments src dst n).store "n" = .u64 n := by
  simp [ABIArguments.store, program,
    arguments, Values.toList, Value.ofTyped, State.bind, State.update, Value.localValue]

theorem argument_resource (a b : MemRef) (n : BitVec 64) (bytes : Address → BitVec 8) :
    (arguments ⟨a, n.toNat⟩ ⟨b, n.toNat⟩ n).ownedResource scale bytes 0 =
      resource a b n.toNat bytes := by
  simp [arguments, ABIArguments.ownedResource, ABIArguments.memories, Values.toList,
    Value.ofTyped, resource, cells, Resource.allocate, Resource.empty]

-- The successful host path, starting with resource witnesses derived from the ABI.
theorem copy_derives (a b : MemRef) (different : a ≠ b) (n : BitVec 64)
    (positive : 0 < n.toNat) (bytes : Address → BitVec 8) :
    let args := arguments ⟨a, n.toNat⟩ ⟨b, n.toNat⟩ n
    let env := MemoryEnv.bindArgs program.parameters args.values.toList
    HostDerives scale Stdlib.functions env
      (fun s r => s = args.store ∧ r = resource a b n.toNat bytes)
      (.seq (.call ["g"] "grid.make" [.var "n", .lit (.u64 1)])
        (.seq (.parallelFor "g" kernel) (.ret [.lit (.u64 0), .var "dst"])))
      (fun _ _ => False)
      (fun values r => values = [.u64 0, .mem ⟨b, n.toNat⟩] ∧
        r.memory = (resource a b n.toNat (copied a b bytes)).memory ∧ r.TokenFree) := by
  dsimp only
  let args := arguments ⟨a, n.toNat⟩ ⟨b, n.toNat⟩ n
  let caller := args.store.update "g" (.grid ⟨n.toNat, 1⟩)
  have bindings := argument_bindings ⟨a, n.toNat⟩ ⟨b, n.toNat⟩ n
  have store := argument_store ⟨a, n.toNat⟩ ⟨b, n.toNat⟩ n
  apply HostDerives.seq (make_grid n positive store.2 resource_valid)
  apply HostDerives.seq (Q := fun s r => s = caller ∧
    r.memory = (resource a b n.toNat (copied a b bytes)).memory ∧ r.TokenFree)
  · apply HostDerives.parallelFor
    rintro s r ⟨rfl, rfl⟩
    refine ⟨⟨n.toNat, 1⟩, ?_, ?_, ?_⟩
    · simp [State.update]
    · simp [Grid.Bounded, Grid.valid, positive, n.isLt]
    · exact launch_certificate different n.isLt bindings.1 bindings.2 caller bytes
  · apply HostDerives.sequential (c := .ret [.lit (.u64 0), .var "dst"]) trivial
    apply Derives.pre Derives.ret
    rintro s r ⟨rfl, memory, tokens⟩
    refine ⟨[.u64 0, .mem ⟨b, n.toNat⟩], ?_, rfl, memory, tokens⟩
    simp [evalArgs, AExpr.eval, caller, State.update, args, store.1, Value.localValue]

theorem success (a b : MemRef) (different : a ≠ b) (n : BitVec 64)
    (positive : 0 < n.toNat) (bytes : Address → BitVec 8) :
    let args := arguments ⟨a, n.toNat⟩ ⟨b, n.toNat⟩ n
    ProgramValidity Stdlib.functions (MemoryEnv.bindArgs program.parameters args.values.toList) none
      (.seq (.call ["g"] "grid.make" [.var "n", .lit (.u64 1)])
        (.seq (.parallelFor "g" kernel) (.ret [.lit (.u64 0), .var "dst"])))
      (args.initialState bytes) (post args) := by
  dsimp only
  have realizes := (arguments ⟨a, n.toNat⟩ ⟨b, n.toNat⟩ n).ownedResource_realizes
    (scale := scale) (bytes := bytes) (credits := 0)
  rw [argument_resource] at realizes
  apply ProgramValidity.of_command (copy_derives a b different n positive bytes)
    resource_valid resource_free realizes ⟨rfl, rfl⟩
  intro result returned heap valid concrete outcome
  cases result with
  | normal _ => exact outcome.elim
  | returned vs =>
    obtain ⟨rfl, memory, tokens⟩ := outcome
    constructor
    · refine ⟨_, rfl, scale, returned, valid, concrete, tokens, ?_⟩
      intro p member
      have belongs : p ∈ cells a b n.toNat := by
        simpa [arguments, ABIArguments.memories, Values.toList, Value.ofTyped,
          cells] using member
      exact ⟨copied a b bytes p, by rw [memory]; exact resource_lookup belongs⟩
    · refine ⟨⟨a, n.toNat⟩, ⟨b, n.toNat⟩, n, rfl, ?_⟩
      simp only [ite_eq_left (And.intro rfl rfl), and_self, true_and,
        Outcome.returned.injEq, List.cons.injEq, and_true]
      intro i bound
      have src := concrete (address a i)
      have dst := concrete (address b i)
      rw [memory, resource_lookup (cell_member bound)] at src
      rw [memory, resource_lookup (cell_member_right bound)] at dst
      have index : i < 2^64 := Nat.lt_trans bound n.isLt
      simp [copied, address, different, BitVec.toNat_ofNat, Nat.mod_eq_of_lt index] at src dst
      exact dst.trans src.symm

end CatenaLean.RuntimeExamples.Copy
