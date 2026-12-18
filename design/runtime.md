# Native runtime

Models are defined in Lean and lowered to CUDA/HIP. The runtime manages device
allocations and invokes generated entry points. Calls are synchronous.
See [Building programs and certificates](programs.md) for program structure and proofs.

## Lean boundary

Lean owns syntax, execution rules, ABI validation, canonical snapshots, certificate
admission, and code generation. Its FFI returns language results and verification
facts. The Rust `catena-lean-core` wrapper caches backend metadata and packages
receipts, snapshots, and generated modules for callers.

The wrapper implements `step()` through Lean's bounded execution with a budget of
one. Output validation sends scalars and buffer lengths; Lean checks their ABI
meaning. Rust sets the output byte limit, which Lean enforces before extraction.
Rust transports language values but does not interpret syntax or certificates.

## Loaded modules and allocations

`Runtime` loads the GPU API and manages a device independently of programs.
Allocate zeroed memory or upload bytes before or after loading a module.
Loading returns a `LoadedModule` with prepared `libffi` entrypoints. Compiled
libraries are cached by source, ABI metadata, compiler identity, flags, and build
environment. Native code stays mapped for the process lifetime for GPU registrations.

`Mem` uniquely owns an allocation and retains the device API needed to free it.
Calls transfer input ownership to native code at invocation. Native code must free
consumed allocations or transfer them back through outputs. Rust constructs owners
from returned descriptors, including newly allocated memory. Returned identities
must be unique among live allocations. Memory from another runtime is rejected.
Before invocation, validation errors release inputs in Rust. After invocation,
native code owns input cleanup; Rust releases any returned allocations on error.
Uploads and downloads are explicit; calls perform neither automatically.

## ABI types

| ABI type | Lean value | Native argument |
| --- | --- | --- |
| `bool` | `Bool` | `uint8_t`, either 0 or 1 |
| `u8` | `BitVec 8` | `uint8_t` |
| `u16` | `BitVec 16` | `uint16_t` |
| `u32` | `BitVec 32` | `uint32_t` |
| `u64` | `BitVec 64` | `uint64_t` |
| `f32` | `F32` (IEEE 754 bits) | `float` |
| `bf16` | `BF16` (16-bit encoding) | `uint16_t` |
| `mem` | `Mem` (identity and byte length) | `catena_memory` (pointer, byte length, identity) |

These are the public argument and return types. `ValueType.isABI` defines this
boundary in CatenaLean. Each entry declares fixed input and output types. Native
functions receive inputs by value and one typed pointer per output; all return
branches must match the output signature. Each memory output transfers an exclusive,
initialized allocation base on the runtime's device, with its byte length and
identity. Each allocation can appear at most once in the outputs. BF16 values
cross the ABI as bits without conversion.

## Allocation and errors

`memAlloc` allocates and zeroes memory directly through CUDA/HIP. It returns
a fresh identity and the requested byte extent. `memFree` releases a live allocation
after device work completes. Returning memory transfers it to the caller; all
other call-owned memory is freed. Empty allocations have identities but no device
storage. `Runtime.allocate(size)` and `Runtime.upload(bytes)` assign identities
automatically, independently of any loaded module. Parameter names bind to the
identities of the supplied allocations; certificates quantify over those identities.
An allocation retains its identity when transferred or returned. The runtime seeds
the module's identity counter above all live identities before each call. Identity exhaustion is reported before allocating.

Codegen emits cleanup at each return: returned allocations transfer to the caller,
and the rest are freed. Stable descriptor snapshots preserve allocations when
locals are overwritten. Known aliases need direct frees; conditional aliases use
inline identity comparisons and, after a conditional free, liveness flags.
Allocation is also available through `Runtime`, independently of loaded modules.

Program constraint failures are ordinary typed outputs and follow normal ownership
cleanup. Generated GPU failures and violated native preconditions print a diagnostic
and abort; process teardown releases allocations. Loading, argument, and runtime-side
memory/GPU operations return structured `Error` values.

## Generated native support

Codegen recursively lowers the program into structured expressions, instructions,
and functions. `emit` appends instructions; branches and loops collect nested
bodies. A separate renderer formats this representation as CUDA/HIP C++, including
function signatures, launches, and native support headers.

Codegen embeds C++ support for the features used by a program:

| Header | Role |
| --- | --- |
| `types.hpp` | Common native types and fatal checks. |
| `arithmetic.hpp` | Integer and floating-point operations. |
| `gpu.hpp` | GPU error handling and launch checks. |
| `memory.hpp` | Memory descriptors, byte access, and free. |
| `allocation.hpp` | Zeroed allocation and fresh identities. |

These headers compile into generated modules and belong to codegen. They are part
of trusted native lowering; Lake tracks them as build dependencies.

## Internal types

These types are used inside programs and kernels:

| Type | Lean representation | Native representation |
| --- | --- | --- |
| `grid` | `Grid` (block count and threads per block) | `catena_grid` (two `uint64_t` fields) |
| `shared` | `MemRef` identifying block-shared memory | `catena_memory` pointing into the block's shared-memory region |

Grid construction establishes positive dimensions and a total thread count below
`2^64`. Shared-memory declarations belong to a `parallelFor`; each block gets its
own region for the duration of the launch.

## Integer arithmetic

Unsigned addition, subtraction, and multiplication are modulo `2^w`, where `w`
is the operand width. They do not trap on overflow. `memSize` returns `u64`;
`toU64` widens an unsigned integer without changing its value.

Programs explicitly check bounds needed for allocation sizes and memory accesses.
Certificates use those checks to prove that relevant calculations do not wrap,
or that a wrapped index is safe. For example, check `n ≤ UINT64_MAX / 4` before
using `n * 4` as the size of `n` four-byte cells. A failed check returns an ordinary
error status with its own postcondition; this is a total program outcome.
Division and remainder require a nonzero divisor, established by a check or proof.
Certificates use Lean `Nat` for mathematical bounds and resource descriptions.

## GPU launch with `parallelFor`

The host constructs a grid with `grid.make blocks threadsPerBlock`, then executes
`parallelFor` with that grid and a thread body. Code generation turns the body
into a CUDA/HIP kernel and `parallelFor` into its GPU launch, passing captured
values and memory descriptors as kernel arguments. The host waits for completion
before continuing. The general syntax permits nested `parallelFor`; GPU codegen
rejects launches from device code. Allocation/free also require host execution,
and GPU codegen currently rejects them inside loops.

Each GPU thread executes the body once. `blockId` and `inBlockThreadId` identify
its position; `threadId = blockId * threadsPerBlock + inBlockThreadId` is its global
index. Programs handle empty work explicitly before constructing a nonempty grid.

The certificate splits the memory resources among threads before `parallelFor`
and joins them afterwards. GPU launch limits are checked by the native runtime.

## Memory operations

| Operation | Meaning |
| --- | --- |
| `memSize` | Read a descriptor's byte length; preserve resources. |
| `sameMemory` | Compare descriptor allocation identities, independently of length. This grants no permissions. |
| Memory binding | ABI parameters and host allocation bind byte accesses to an allocation; local descriptor assignments do not rebind it. |
| `memAlloc` | Create a fresh allocation and full resources for its zeroed bytes. |
| `memFree` | Require the live allocation and full resources for its entire extent; consume both. |
| `read` | Require a positive share of the addressed byte and preserve it. |
| `write` | Require full permission and replace that byte's value. |
| `parallelFor` | Distribute thread resources and join their proved postconditions. |

Native adapter and code-generation correctness are outside the Lean certificate
guarantee.

Generated native modules use schema version 7; serialized programs identify
`catena-canonical-v1` semantics.
