# Model primitive conformance

`catena-conformance` compiles the embedded [Hex fixture](model_ops.hex) through
Catena's normal compiler and runtime. It compares device outputs bit for bit
against a hardware reference from HIP, including NaN payloads, signed zero,
integer results, and output padding. No model weights or Python environment
are needed.

Run from the catena-lang workspace with the matching runtime and compiler
installed and the GPU exposed to the process.

```sh
cargo run --release -p catena-lang --bin catena-conformance -- verify --backend hip --reference catena-lang/tests/fixtures/conformance/hip-gfx1151
cargo run --release -p catena-lang --bin catena-conformance -- verify --backend cuda --reference catena-lang/tests/fixtures/conformance/hip-gfx1151 --report cuda-report.json
```

The packaged reference comes from the AMD Radeon 8060S Graphics (gfx1151).
CUDA verification requires an SM80+ device. A mismatch exits nonzero and prints
the first differing row, column, input words, expected word, and actual word
for every failing case. `--case reduce-64` (or any case named in the manifest)
replays one case. The input buffer for a reduction contains all lanes, so the
same block and reduction order are preserved on replay. The JSON report path,
if supplied, must be new.

To record the current HIP behavior after changing the fixture or standard
library, use a fresh destination. The recorder compares three hardware runs
before it publishes a package.

```sh
cargo run --release -p catena-lang --bin catena-conformance -- record --backend hip --reference /tmp/catena-hip-reference
cargo test -p catena-lang --bin catena-conformance
cargo run -p catena-lang --bin catena-conformance -- compile --backend cuda --emit-source /tmp/conformance.cu
```

The GPU runs turn off Catena's native artifact cache. The test target and
`compile` check both lowerings without a device. Native compilation and actual
device execution are covered by `record` and `verify`.

## Cases

| Case | Runtime coverage |
| --- | --- |
| `scalar` | F32 add, subtract, multiply, divide, negation, comparisons, max, selection, separated multiply/add, F32 bitcasts, BF16 narrowing, and nearest-even F32-to-U32 rounding on valid inputs. |
| `integer` | U32 and U64 arithmetic, comparisons, remainder, checked narrowing, ceiling division, U32-to-F32, and bit shifts. |
| `bf16-widen` | All 65,536 BF16 encodings through typed packed loads, low/high extraction, repacking, and widening. |
| `bf16` | Scalar BF16 arithmetic and comparison, packed BF16 inputs, BF16 scalar stores, and the model's ordered F32 pair dot. |
| `math` | The model's Hex exponential, softplus, sigmoid, SiLU, positive log, square root, and RoPE sine/cosine. |
| `reduce-32`, `reduce-64`, `reduce-256` | Model shared-memory add and max reduction stages. Each block saves every lane after each stage. Stages past the logical tree width are no-ops. |
| `select` | Stable top-two selection, including first-index ties, signed zeros, and duplicate scores. |
| `memory` | Hex allocation and release, typed borrowed reads and owned writes, and preserved padding bytes. |
| `model-step` | Four tokens of packed projection, RMS calculation, RoPE, masked online softmax, and recurrent state, with intermediates and BF16-rounded state. Uses a 2D launch and a guarded tail. |

The fixture exercises host and device folds, conditionals, barrier sequencing,
borrowed and owned views, and 1D and 2D launch indexing. It uses no native
tensor arithmetic. CUDA-only shuffle, FP8, and NVFP4 are future shared cases
once portable paths exist.

## Reference format

The manifest records the input and output checksums, fixture and standard library
hash, corpus version, seed, HIP compiler and device information, and layouts.
Offsets and column widths are in little-endian 64-bit words. Each case lists
the names of its input and output columns. F32 bits use the low 32 bits of a
word, BF16 packed values use four consecutive 16-bit lanes, and other columns
use unsigned integer words. Seven sentinel words follow each case's active
output rows.

Verification uses the saved input bytes and rejects a reference whose source,
layout, or corpus no longer matches. It tests equality with the observed HIP
baseline. CUDA differences can guide changes to compiler lowering or model Hex.
