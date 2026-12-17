import Proofs.Host

namespace CatenaLean.RuntimeExamples.TiledMatmul

-- Covers every well-formed ABI input; the program checks dimensions and byte lengths itself.
def certificate : Certification.ProgramCertificate program.toProgram
    (ABI.precondition program.parameters) post where
  derivation := program_derivation

#print axioms certificate
end CatenaLean.RuntimeExamples.TiledMatmul
