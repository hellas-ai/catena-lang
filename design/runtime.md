# Native runtime

Models are defined in Lean and lowered to CUDA/HIP. The runtime manages device
allocations and invokes generated entry points. Calls are synchronous.
See [Building programs and certificates](programs.md) for program structure and proofs.

## ABI types

| ABI type | Lean value | Native argument |
| --- | --- | --- |
| `bool` | `Bool` | `uint8_t`, either 0 or 1 |
| `u16` | `BitVec 16` | `uint16_t` |
| `u32` | `BitVec 32` | `uint32_t` |
| `u64` | `BitVec 64` | `uint64_t` |
| `f32` | `F32` (IEEE 754 bits) | `float` |
| `mem` | `Mem` (identity and byte length) | `catena_memory` (pointer, byte length, identity) |

These are the public argument and return types. `ValueType.isABI` defines this
boundary in CatenaLean.

## Internal types

These types are used inside programs and kernels:

| Type | Lean representation | Native representation |
| --- | --- | --- |
| `u8` | `BitVec 8` | `uint8_t`, used for byte reads and writes |
| `bf16` | `BF16` (`BitVec 16` encoding) | `uint16_t` storage, with explicit conversion to/from `float` |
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
before continuing.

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
| Parameter memory binding | Resolve byte accesses to the input allocation; local descriptor assignments do not rebind it. |
| `read` | Require a positive share of the addressed byte and preserve it. |
| `write` | Require full permission and replace that byte's value. |
| `parallelFor` | Distribute thread resources and join their proved postconditions. |

Native adapter and code-generation correctness are outside the Lean certificate
guarantee.

Generated native modules use schema version 2; serialized programs identify
`catena-canonical-v1` semantics.
