import SmolLM2.Proofs.Host

namespace CatenaLean.Models.SmolLM2
open CatenaLean.Certification Internal
set_option maxRecDepth 8192
set_option maxHeartbeats 8000000

/-- The host's ABI precondition covers every input. Its ordinary conditional
establishes the launch precondition, or returns status 1 without launching. -/
def certificate :
    ProgramCertificate program.toProgram (ABI.precondition program.parameters)
    (fun args result heap => ABI.postcondition args result heap ∧
      (result = .returned [] ∨ result = .returned [.u64 1])) where
  derivation := by
    rintro ⟨values⟩ initial ⟨_, bytes, rfl⟩
    cases values with | cons grid rest =>
      cases rest with | cons arena rest =>
        cases rest with | cons n rest =>
          cases rest
          change ProgramValidity _ _ _ (.ifThenElse _ _ _) _ _
          apply ProgramValidity.branch
          · simp [program, modelParameters, BExpr.eval, AExpr.eval, ABIArguments.initialState,
              ABIArguments.store, Values.toList, Value.ofTyped, State.bind, State.update,
              Value.localValue, Value.eqBits, Value.le, lit, requiredBytes, Value.arithmetic,
              ArithmeticOp.evalNat, arenaBytes_affine, maxPositions]
          · intro passed
            simp [program, modelParameters, BExpr.eval, AExpr.eval, ABIArguments.initialState,
              ABIArguments.store, Values.toList, Value.ofTyped, State.bind, State.update,
              Value.localValue, Value.eqBits, Value.le, lit, requiredBytes, Value.arithmetic,
              ArithmeticOp.evalNat, arenaBytes_affine, maxPositions] at passed
            obtain ⟨rfl, memory, positive, bounded, size⟩ := passed
            have valid : ValidLength n.toNat := ⟨Nat.pos_of_ne_zero positive, bounded⟩
            cases arena with | mk memoryId byteLength =>
              dsimp at memory size
              subst memoryId; subst byteLength
              let args : ABIArguments modelParameters :=
                ⟨.cons forwardGrid (.cons ⟨"arena", arenaBytes n.toNat⟩ (.cons n .nil))⟩
              let owned := args.ownedResource .unit bytes (credits forwardCode)
              have bindings : MemoryEnv.bindArgs modelParameters args.values.toList = forwardMemory := by
                funext x
                simp [args, modelParameters, Values.toList, Value.ofTyped, MemoryEnv.bindArgs,
                  MemoryEnv.bind, Value.memoryBinding, forwardMemory]
              let initial : Assertion := fun s r =>
                (∀ x, x ∈ scalarNames → ∃ value, s x = .u64 value) ∧
                (∃ b, s "arena" = .buffer b ∧ b.byteLength = arenaBytes n.toNat) ∧
                Own .unit "arena" (arenaBytes n.toNat) r ∧ credits forwardCode ≤ r.credits
              have pre : initial args.store owned := by
                have own : Own .unit "arena" (arenaBytes n.toNat) owned := by
                  refine ⟨args.ownedResource_valid, args.ownedResource_tokenFree, ?_⟩
                  intro i bound
                  have member : (⟨.global, "arena", i, 0⟩ : Address) ∈
                      args.buffers.flatMap Buffer.cells := by
                    simp only [args, ABIArguments.buffers, Values.toList, Value.ofTyped,
                      List.filterMap_cons, List.filterMap_nil, List.flatMap_cons, List.flatMap_nil,
                      List.append_nil, Buffer.cells, List.mem_map, List.mem_range]
                    exact ⟨i.toNat, bound, by simp⟩
                  exact ⟨bytes ⟨.global, "arena", i, 0⟩, by
                    simp only [owned, ABIArguments.ownedResource, Resource.allocate, ite_eq_left member]⟩
                refine ⟨?_, ⟨⟨"arena", arenaBytes n.toNat⟩, rfl, rfl⟩, own, Nat.le_refl _⟩
                intro x member
                have different : x ≠ "g" ∧ x ≠ "arena" := by
                  constructor <;> intro eq <;> subst x <;>
                    simp [scalarNames, floatLocals, wordLocals] at member
                by_cases lengthName : x = "n"
                · subst x; exact ⟨n, rfl⟩
                · exact ⟨0, by simp [args, ABIArguments.store, modelParameters, Values.toList, Value.ofTyped,
                    State.bind, State.update, Value.localValue, different.1, different.2, lengthName]⟩
              have proof : HostDerives .unit Stdlib.functions forwardMemory
                  (fun s r => s "g" = .grid forwardGrid ∧ initial s r)
                  (.seq initLocals (.seq forwardCode (.ret []))) (fun _ _ => False)
                  (fun values r => values = [] ∧ Own .unit "arena" (arenaBytes n.toNat) r) := by
                apply HostDerives.seq (Q := Ready .unit "arena" (arenaBytes n.toNat)
                  (credits forwardCode) (fun x => x = "g") args.store)
                · apply HostDerives.sequential
                    (by simp [initLocals, floatLocals, sequence, BarrierFree])
                  apply (initialize_derives (by
                    intro x h; subst x
                    simp [modified, initLocals, floatLocals, sequence])).pre
                  rintro s r ⟨grid, hs, buffer, own, credit⟩
                  exact ⟨hs, buffer, own, credit, fun x h => by subst x; exact grid⟩
                · apply HostDerives.seq (Q := Ready .unit "arena" (arenaBytes n.toNat)
                    0 (fun x => x = "g") args.store)
                  · simpa only [Nat.zero_add] using
                      (forward_derives (budget := 0) (names := fun x => x = "g") (entry := args.store)
                        (arena_boundsFor valid).1 (arena_boundsFor valid).2 (by rfl) rfl rfl
                        (by intro x h; subst x; simp [forwardCode, decoderLayer, sequence, forLoop, modified]))
                  · apply HostDerives.sequential (c := .ret []) trivial
                    apply Derives.consequence (Q' := fun _ _ => False)
                      (R' := fun values r => values = [] ∧ Own .unit "arena" (arenaBytes n.toNat) r)
                      (P' := fun s r => ∃ values, evalArgs s [] none = some values ∧
                        values = [] ∧ Own .unit "arena" (arenaBytes n.toNat) r)
                    · intro s r h; exact ⟨[], rfl, rfl, h.2.1⟩
                    · exact .ret
                    · intro _ _ h; exact h
                    · intro _ _ h; exact h
              change ProgramValidity Stdlib.functions
                (MemoryEnv.bindArgs modelParameters args.values.toList) none
                (.seq initLocals (.seq forwardCode (.ret []))) (args.initialState bytes) _
              rw [bindings]
              apply ProgramValidity.of_command proof args.ownedResource_valid args.ownedResource_tokenFree
                args.ownedResource_realizes ⟨rfl, pre⟩
              intro result returned heap validOwned concrete outcome
              cases result with
              | normal _ => exact outcome.elim
              | returned values =>
                refine ⟨⟨values, rfl, .unit, returned, validOwned, concrete, outcome.2.tokenFree, ?_⟩,
                  Or.inl (congrArg Outcome.returned outcome.1)⟩
                intro address member
                simp only [ABIArguments.buffers, Values.toList, Value.ofTyped,
                  List.filterMap_cons, List.filterMap_nil, List.flatMap_cons, List.flatMap_nil,
                  List.append_nil, Buffer.cells, List.mem_map, List.mem_range] at member
                obtain ⟨i, bound, rfl⟩ := member
                apply outcome.2.cells
                exact Nat.lt_of_le_of_lt (Nat.mod_le _ _) bound
          · intro _
            let args : ABIArguments modelParameters := ⟨.cons grid (.cons arena (.cons n .nil))⟩
            apply ProgramValidity.abi_return args bytes rfl
            intro heap returned
            exact ⟨returned, Or.inr rfl⟩

end CatenaLean.Models.SmolLM2
