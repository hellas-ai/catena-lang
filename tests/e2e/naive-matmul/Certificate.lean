import Proofs.Host

namespace CatenaLean.E2E.NaiveMatmul

-- Covers every well-formed ABI input, including exact and partial launch coverage.
def certificate : Certification.ProgramCertificate program.toProgram
    (ABI.precondition program.parameters) post where
  derivation := program_derivation

#print axioms certificate
end CatenaLean.E2E.NaiveMatmul
