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
      (result = .returned [.u64 0] ∨ result = .returned [.u64 1])) where
  derivation := by
    rintro ⟨values⟩ initial ⟨wellFormed, bytes, rfl⟩
    cases values with | cons arena rest =>
      cases rest with | cons n rest =>
        cases rest
        have extent : arena.byteLength < 2^64 := wellFormed.2.2.1 arena (by
          simp [ABIArguments.memories, Values.toList, Value.ofTyped])
        change ProgramValidity _ _ _ (.ifThenElse _ _ _) _ _
        apply ProgramValidity.branch
        · simp [program, modelParameters, BExpr.eval, AExpr.eval, ABIArguments.initialState,
            ABIArguments.store, Values.toList, Value.ofTyped, State.bind, State.update,
            Value.localValue, Value.eqBits, Value.le, lit, Value.arithmetic,
            ArithmeticOp.evalUInt, maxPositions, requiredBytes_eval]
        · intro passed
          simp [program, modelParameters, BExpr.eval, AExpr.eval, ABIArguments.initialState,
            ABIArguments.store, Values.toList, Value.ofTyped, State.bind, State.update,
            Value.localValue, Value.eqBits, Value.le, lit, Value.arithmetic,
            ArithmeticOp.evalUInt, maxPositions, requiredBytes_eval] at passed
          obtain ⟨positive, bounded, size⟩ := passed
          have valid : ValidLength n.toNat := ⟨Nat.pos_of_ne_zero positive, bounded⟩
          have size : arena.byteLength = arenaBytes n.toNat := by
            have := congrArg BitVec.toNat size
            simpa [Nat.mod_eq_of_lt extent, Nat.mod_eq_of_lt (arena_boundsFor valid).2] using this
          cases arena with | mk memoryId byteLength =>
            dsimp at size
            subst byteLength
            let args : ABIArguments modelParameters :=
              ⟨.cons ⟨memoryId, arenaBytes n.toNat⟩ (.cons n .nil)⟩
            let entry := args.store.update "g" (.grid forwardGrid)
            let owned := args.ownedResource .unit bytes (credits forwardCode)
            have bindings : MemoryEnv.bindArgs modelParameters args.values.toList = forwardMemory memoryId := by
              funext x
              simp [args, modelParameters, Values.toList, Value.ofTyped, MemoryEnv.bindArgs,
                MemoryEnv.bind, Value.memoryBinding, forwardMemory]
            let initial : Assertion := fun s r =>
              (∀ x, x ∈ scalarNames → ∃ value, s x = .u64 value) ∧
              (∃ b, s "arena" = .mem b ∧ b.byteLength = arenaBytes n.toNat) ∧
              Own .unit memoryId (arenaBytes n.toNat) r ∧ credits forwardCode ≤ r.credits
            have pre : initial entry owned := by
              have own : Own .unit memoryId (arenaBytes n.toNat) owned := by
                refine ⟨args.ownedResource_valid, args.ownedResource_tokenFree, ?_⟩
                intro i bound
                have member : (⟨.global, memoryId, i, 0⟩ : Address) ∈
                    args.memories.flatMap Mem.cells := by
                  simp only [args, ABIArguments.memories, Values.toList, Value.ofTyped,
                    List.filterMap_cons, List.filterMap_nil, List.flatMap_cons, List.flatMap_nil,
                    List.append_nil, Mem.cells, List.mem_map, List.mem_range]
                  exact ⟨i.toNat, bound, by simp⟩
                exact ⟨bytes ⟨.global, memoryId, i, 0⟩, by
                  simp only [owned, ABIArguments.ownedResource, Resource.allocate, ite_eq_left member]⟩
              refine ⟨?_, ⟨⟨memoryId, arenaBytes n.toNat⟩, rfl, rfl⟩, own, Nat.le_refl _⟩
              intro x member
              have different : x ≠ "g" ∧ x ≠ "arena" := by
                constructor <;> intro eq <;> subst x <;>
                  simp [scalarNames, floatLocals, wordLocals] at member
              by_cases lengthName : x = "n"
              · subst x; exact ⟨n, rfl⟩
              · exact ⟨0, by simp [entry, args, ABIArguments.store, modelParameters, Values.toList, Value.ofTyped,
                  State.bind, State.update, Value.localValue, different.1, different.2, lengthName]⟩
            have proof : HostDerives .unit Stdlib.functions (forwardMemory memoryId)
                (fun s r => s "g" = .grid forwardGrid ∧ initial s r)
                (.seq initLocals (.seq forwardCode (.ret [.lit (.u64 0)]))) (fun _ _ => False)
                (fun values r => values = [.u64 0] ∧ Own .unit memoryId (arenaBytes n.toNat) r) := by
              apply HostDerives.seq (Q := Ready .unit memoryId (arenaBytes n.toNat)
                (credits forwardCode) (fun x => x = "g") entry)
              · apply HostDerives.sequential
                  (by simp [initLocals, floatLocals, sequence, BarrierFree])
                apply (initialize_derives (by
                  intro x h; subst x
                  simp [modified, initLocals, floatLocals, sequence])).pre
                rintro s r ⟨grid, hs, mem, own, credit⟩
                exact ⟨hs, mem, own, credit, fun x h => by subst x; exact grid⟩
              · apply HostDerives.seq (Q := Ready .unit memoryId (arenaBytes n.toNat)
                  0 (fun x => x = "g") entry)
                · simpa only [Nat.zero_add] using
                    (forward_derives (budget := 0) (names := fun x => x = "g") (entry := entry)
                      (arena_boundsFor valid).1 (arena_boundsFor valid).2 (by rfl) rfl rfl
                      (by intro x h; subst x; simp [forwardCode, decoderLayer, sequence, forLoop, modified]))
                · apply HostDerives.sequential (c := .ret [.lit (.u64 0)]) trivial
                  apply Derives.consequence (Q' := fun _ _ => False)
                    (R' := fun values r => values = [.u64 0] ∧ Own .unit memoryId (arenaBytes n.toNat) r)
                    (P' := fun s r => ∃ values, evalArgs s [.lit (.u64 0)] none = some values ∧
                      values = [.u64 0] ∧ Own .unit memoryId (arenaBytes n.toNat) r)
                  · intro s r h; exact ⟨[.u64 0], rfl, rfl, h.2.1⟩
                  · exact .ret
                  · intro _ _ h; exact h
                  · intro _ _ h; exact h
            change ProgramValidity Stdlib.functions
              (MemoryEnv.bindArgs modelParameters args.values.toList) none
              (.seq (.assign "g" (.lit (.grid forwardGrid)))
                (.seq initLocals (.seq forwardCode (.ret [.lit (.u64 0)])))) (args.initialState bytes) _
            rw [bindings]
            apply ProgramValidity.of_command
              (HostDerives.seq (HostDerives.sequential (c := .assign "g" (.lit (.grid forwardGrid))) trivial Derives.assign) proof)
              args.ownedResource_valid args.ownedResource_tokenFree
              args.ownedResource_realizes ⟨.grid forwardGrid, rfl, by simp [State.update], pre⟩
            intro result returned heap validOwned concrete outcome
            cases result with
            | normal _ => exact outcome.elim
            | returned values =>
              refine ⟨⟨values, rfl, .unit, returned, validOwned, concrete, outcome.2.tokenFree, ?_⟩,
                Or.inl (congrArg Outcome.returned outcome.1)⟩
              intro address member
              simp only [ABIArguments.memories, Values.toList, Value.ofTyped,
                List.filterMap_cons, List.filterMap_nil, List.flatMap_cons, List.flatMap_nil,
                List.append_nil, Mem.cells, List.mem_map, List.mem_range] at member
              obtain ⟨i, bound, rfl⟩ := member
              apply outcome.2.cells
              exact Nat.lt_of_le_of_lt (Nat.mod_le _ _) bound
        · intro _
          let args : ABIArguments modelParameters := ⟨.cons arena (.cons n .nil)⟩
          apply ProgramValidity.abi_return args bytes rfl
          intro heap returned
          exact ⟨returned, Or.inr rfl⟩

end CatenaLean.Models.SmolLM2
