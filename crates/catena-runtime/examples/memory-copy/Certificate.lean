import Proofs.Host

namespace CatenaLean.RuntimeExamples.Copy
open CatenaLean.Certification
set_option linter.unusedSimpArgs false
set_option maxRecDepth 4096
set_option maxHeartbeats 1000000

-- Like model certificates, this covers every well-formed ABI input. The guards
-- establish program-specific extents; callers do not supply those proofs.
def certificate : ProgramCertificate program.toProgram (ABI.precondition program.parameters) post where
  derivation := by
    rintro ⟨values⟩ initial ⟨wellFormed, bytes, rfl⟩
    cases values with | cons src rest =>
      cases rest with | cons dst rest =>
        cases rest with | cons n rest =>
          cases rest
          have srcBound : src.byteLength < 2^64 := wellFormed.2.2.1 src (by
            change src ∈ [src, dst]
            exact .head _)
          have dstBound : dst.byteLength < 2^64 := wellFormed.2.2.1 dst (by
            change dst ∈ [src, dst]
            exact .tail _ (.head _))
          change ProgramValidity _ _ _ (.ifThenElse _ _ _) _ _
          apply ProgramValidity.branch
          · simp [program, BExpr.eval, AExpr.eval,
              ABIArguments.initialState, ABIArguments.store, Values.toList, Value.ofTyped,
              State.bind, State.update, Value.localValue, Value.eqBits]
          · intro passed
            simp [program, BExpr.eval, AExpr.eval,
                ABIArguments.initialState, ABIArguments.store, Values.toList, Value.ofTyped,
                State.bind, State.update, Value.localValue, Value.eqBits, BitVec.toNat_eq,
                Nat.mod_eq_of_lt srcBound, Nat.mod_eq_of_lt dstBound] at passed
            obtain ⟨srcSize, dstSize⟩ := passed
            cases src with | mk a sa =>
              cases dst with | mk b sb =>
                dsimp at srcSize dstSize
                subst sa; subst sb
                have different : a ≠ b := by
                  have distinct := wellFormed.2.1
                  simpa [ABIArguments.memories, Values.toList, Value.ofTyped] using distinct
                apply ProgramValidity.branch
                · simp [program, BExpr.eval, AExpr.eval,
                    ABIArguments.initialState, ABIArguments.store, Values.toList, Value.ofTyped,
                    State.bind, State.update, Value.localValue, Value.eqBits]
                · intro empty
                  simp [program, BExpr.eval, AExpr.eval,
                      ABIArguments.initialState, ABIArguments.store, Values.toList, Value.ofTyped,
                      State.bind, State.update, Value.localValue, Value.eqBits] at empty
                  apply ProgramValidity.abi_return (arguments ⟨a, n.toNat⟩ ⟨b, n.toNat⟩ n) bytes
                    (values := [.u64 0, .mem ⟨b, n.toNat⟩]) (by
                    simp [evalArgs, AExpr.eval, (argument_store ⟨a, n.toNat⟩ ⟨b, n.toNat⟩ n).1])
                  intro heap returned
                  refine ⟨returned, ⟨a, n.toNat⟩, ⟨b, n.toNat⟩, n, rfl, ?_⟩
                  simp [empty]
                · intro nonempty
                  simp [program, BExpr.eval, AExpr.eval,
                      ABIArguments.initialState, ABIArguments.store, Values.toList, Value.ofTyped,
                      State.bind, State.update, Value.localValue, Value.eqBits] at nonempty
                  have positive : 0 < n.toNat := Nat.pos_of_ne_zero
                    (fun h => nonempty (BitVec.eq_of_toNat_eq (by simpa using h)))
                  exact success a b different n positive bytes
          · intro failed
            simp [program, BExpr.eval, AExpr.eval,
                ABIArguments.initialState, ABIArguments.store, Values.toList, Value.ofTyped,
                State.bind, State.update, Value.localValue, Value.eqBits, BitVec.toNat_eq,
                Nat.mod_eq_of_lt srcBound, Nat.mod_eq_of_lt dstBound] at failed
            apply ProgramValidity.abi_return (arguments src dst n) bytes (values := [.u64 1, .mem dst]) (by
              simp [evalArgs, AExpr.eval, (argument_store src dst n).1])
            intro heap returned
            refine ⟨returned, src, dst, n, rfl, ?_⟩
            have bad : ¬(src.byteLength = n.toNat ∧ dst.byteLength = n.toNat) :=
              fun h => failed h.1 h.2
            simp [bad]

-- The existing trusted consumer derives total correctness and race freedom.
theorem certified_call (args : ABIArguments program.parameters) (valid : args.WellFormed)
    (bytes : Address → BitVec 8) :
    Total (post args) (program.toProgram.run args (args.initialState bytes)) (args.initialState bytes).heap ∧
      RaceFree (program.toProgram.run args (args.initialState bytes)) (args.initialState bytes).heap :=
  certificate.call args valid bytes

#print axioms certificate

end CatenaLean.RuntimeExamples.Copy
