# Qwen3

Qwen3-0.6B full-prompt F32 inference with runtime inputs
`(weights, tokens, workspace, logits, n)`. Returns status and all four buffers.

- [Run inference](../usage.md): prepare weights, run forward, and generate text locally or on RunPod.
- [Runner manifest](model.json): checkpoint and execution configuration.
- [Configuration](Config.lean): model dimensions and packed tensor offsets.
- [Program](Program.lean): validation and parallel inference kernels.
- [Certificate](Certificate.lean): exact-program certificate and ABI postcondition.
- [Forward proofs](Proofs/Forward.lean): launch composition and decoder loop.
- [Program design](../../design/programs.md): imperative programs and certificates.

Full-checkpoint GPU execution is untested.

```sh
lake build Qwen3
```
