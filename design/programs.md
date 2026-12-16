# Building programs and certificates

## Bind the certificate to the program

`Program.lean` defines a `Stdlib.Program`: its ABI parameters, output types, and executable body.
`Certificate.lean` imports that definition and proves a certificate with this type:

```lean
ProgramCertificate program.toProgram (ABI.precondition program.parameters) post
```

The program itself is a parameter of the certificate's type. Its derivation must
prove that program's body, using its parameter list and the standard-library
contracts selected by `toProgram`. A matching signature alone is not enough.
Changing the program requires Lean to check the proof against the new definition.

Declare `outputs`, for example `outputs := [.u64, .mem]`. Code generation checks
that every host return supplies those types, including error branches. A status
result can use `0` for success and `1` for failure while returning the same memory
descriptor on both paths.

`post` states the promised result and final memory properties. It can depend on
the input arguments. Include `ABI.postcondition` to require restoration of the
input memory resources on return, alongside the program-specific result.

`certificate.call` establishes total correctness and race freedom for every
well-formed ABI input and arbitrary initial memory contents. The certificate is
checked in Lean; callers do not supply a new proof for each invocation.

## Programs with allocation lifetimes

Allocation and free are statements in the same `Stdlib.Program` body:

```lean
.memAlloc "dst" bytes <|
  .seq commands <|
  .ret [.var "dst"]
```

`memAlloc name bytes next` binds a zeroed allocation for `next`.
`memFree name next` frees the named descriptor before continuing. Use ordinary
`ifThenElse` for checks and `parallelFor` for parallel work.

`Lifetime.Certificate program post` binds lifetime proofs to this same program.
`Lifetime.Derives` uses `CommandDerives` for ordinary command segments, adds full
byte resources on allocation, and consumes them on free. A live-allocation list
also tracks empty allocations. Return transfers output allocations and frees the
rest, requiring full byte resources and no outstanding synchronization tokens.

Lifetime certificates establish safety of successful native operations;
environmental failures terminate the process. The step interpreter supports
statements without allocation/free. Syntax, available proof rules, and
[GPU codegen restrictions](runtime.md#gpu-launch-with-parallelfor) are separate.

## ABI arguments and resources

The program and certificate share the same named, typed parameter list. See
[Runtime ABI types](runtime.md#abi-types) for their representations.

| Argument | In the program | In the certificate |
| --- | --- | --- |
| Scalar | A value used in expressions and checks. | The same value used in bounds and assertions. |
| `mem` | A descriptor whose identity resolves byte accesses. | Full byte permissions for the descriptor's region. |

`ABIArguments.store` binds values and `MemoryEnv.bindArgs` binds memory identities.
`ABIArguments.ownedResource` describes the initial memory as separation-logic
resources. These are proof objects, not runtime allocations. The runtime manages
allocation lifetimes; separation logic controls access and sharing.

## Check constraints in code

Check program-specific sizes and dimensions before using memory. Each failed
check returns an error result. The certificate follows both branches with
`ProgramValidity.branch`:

- Success supplies the bounds needed by the read/write and parallel rules.
- Failure proves the error result and preserves the required memory resources.

Checks establish facts about existing resources; they do not create permissions.
For wrapping integer arithmetic, also prove that size calculations stay within
bounds or that the wrapped result is safe. See [Integer arithmetic](runtime.md#integer-arithmetic).

## Folder convention

Keep the program and certificate at the directory root, with supporting proofs
in `Proofs/`:

```text
<program>/
  Program.lean
  Certificate.lean
  Proofs/
    Memory.lean
    Host.lean
```

Name proof files by their subject. The certificate imports the program and proof
helpers; the program stays independent of those helpers. Register the modules in
Lake so builds and the editor resolve the same imports.
