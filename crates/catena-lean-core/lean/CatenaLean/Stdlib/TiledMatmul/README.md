# TiledMatmul

Import `CatenaLean.Stdlib.TiledMatmul` for the kernel and its safety/termination proof.
The caller supplies the host program, grid, and shared-memory declarations.

- [Program](Program.lean): row-major `u8` kernel, modulo-256 arithmetic, and partial tiles.
- [Configuration](Config.lean): dimension and arithmetic bounds.
- [Resources](Proofs/Resources.lean): matrix ownership and loop credits.
- [Kernel certificate](Proofs/Launch.lean): required bindings and collective safety/termination proof; no numerical correctness claim.
