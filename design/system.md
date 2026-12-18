---
title: System overview
header-includes: |
  \usepackage{tikz}
  \usetikzlibrary{arrows.meta,positioning,fit}
  \setlength{\emergencystretch}{2em}
---

# Motivation and scenario

Alice wants Bob to perform a GPU computation. Alice writes the program and its
certificate; Bob checks them, lowers the program to GPU code, runs it, and
returns a result. If Alice challenges that result, Alice and Bob narrow their
disagreement to one reference transition for Sue to judge.

```{=latex}
\begin{center}
\begin{tikzpicture}[y=0.9cm,
 call/.style={-{Latex}},
 reply/.style={dashed,-{Latex}},
 actor/.style={draw,fill=white,minimum width=18mm,minimum height=7mm},
 msg/.style={font=\footnotesize,fill=white,inner sep=2pt},
 phase/.style={font=\small\bfseries,fill=white,anchor=west,inner sep=3pt}]
\node[actor] (alice) at (0,0) {Alice};
\node[actor] (bob) at (5,0) {Bob};
\node[actor] (sue) at (10,0) {Sue};
\foreach \x in {0,5,10} {
  \draw[dashed,gray] (\x,-0.45)--(\x,-13.3);
}
% Phase 1: certification.
\draw[dashed] (-0.9,-0.8)--(11,-0.8);
\node[phase] at (-0.9,-0.8) {1. Certification};
\draw[call] (0,-1.35)--(0.65,-1.35)--(0.65,-1.9)--(0,-1.9);
\node[msg,anchor=west] at (0.8,-1.62) {write program and certificate};
\draw[call] (0,-2.35)--node[msg,above]{program, certificate, input}(5,-2.35);
\draw[call] (5,-2.8)--(5.65,-2.8)--(5.65,-3.35)--(5,-3.35);
\node[msg,anchor=west] at (5.8,-3.07) {check certificate and input};
% Phase 2: execution, after successful checking.
\draw[dashed] (-0.9,-3.85)--(11,-3.85);
\node[phase] at (-0.9,-3.85) {2. Execution};
\draw[call] (5,-4.4)--(5.65,-4.4)--(5.65,-4.95)--(5,-4.95);
\node[msg,anchor=west] at (5.8,-4.67) {lower program to GPU code};
\draw[call] (5,-5.35)--(5.65,-5.35)--(5.65,-5.9)--(5,-5.9);
\node[msg,anchor=west] at (5.8,-5.62) {run on GPU};
\draw[reply] (5,-6.35)--node[msg,above]{claimed result}(0,-6.35);
% Phase 3: optional dispute, with repeated bisection rounds.
\draw[dashed] (-0.9,-6.85)--(11,-6.85);
\node[phase] at (-0.9,-6.85) {3. Dispute (if challenged)};
\draw[call] (0,-7.45)--node[msg,above]{challenge}(5,-7.45);
\draw (-0.6,-7.95) rectangle (6.1,-11.05);
\node[draw,fill=white,font=\footnotesize,anchor=north west,inner sep=3pt]
  at (-0.6,-7.95) {loop};
\node[msg,anchor=north west] at (0.45,-7.95) {until one transition remains};
\draw[call] (5,-8.85)--node[msg,above]{midpoint state}(0,-8.85);
\draw[call] (0,-9.35)--(0.65,-9.35)--(0.65,-9.95)--(0,-9.95);
\node[msg,anchor=west] at (0.8,-9.65) {compare with reference execution};
\draw[call] (0,-10.55)--node[msg,above]{select the disputed half}(5,-10.55);
\draw[call] (5,-11.6)--node[msg,above]{disputed transition}(10,-11.6);
\draw[call] (10,-12.05)--(10.65,-12.05)--(10.65,-12.65)--(10,-12.65);
\node[msg,anchor=east] at (9.85,-12.35) {judge the reference step};
\draw[reply] (10,-13.1)--node[msg,above]{judgment}(0,-13.1);
\end{tikzpicture}
\end{center}
```

Certification precedes lowering and execution. A rejected certificate or an
input that does not satisfy its precondition stops the computation. A dispute
occurs only if Alice challenges. In each bisection round, the parties compare a
midpoint state and continue with the disputed half until one transition remains.
Sue checks that transition rather than repeating the whole computation.

## What if either party cheats?

- **Bob may return a false result.** Alice can challenge it. Bisection reduces
  the disagreement to a transition that Sue checks against the reference
  semantics, rather than trusting Bob's account of his GPU execution.
- **Alice may submit a malicious program or certificate.** She could try to
  compromise Bob's machine or use an invalid computation to obtain money from
  him. Bob checks the certificate before lowering or running the program. Alice
  may also challenge a correct result; Sue checks the disputed step by the same
  rules, rather than accepting Alice's accusation.

The certificate establishes safety and successful termination in the modeled
language. It does not by itself protect against bugs in Bob's checker, compiler, or
runtime, nor prove that payment and penalty rules prevent theft. Those remain
separate implementation and dispute-protocol concerns.

For this scenario, the parties need **deterministic and terminating reference
semantics whose result agrees exactly with GPU execution**. Determinism makes
execution reproducible from the same input; termination makes its trace finite.
Races, invalid accesses, deadlock, and divergence threaten these requirements.
The aim is to let Bob compute on the GPU while Sue judges a reproducible
reference step.

# Strategy: proof-carrying code

Alice supplies a program $C$ and a certificate deriving

$$
\vdash\{P\}\,C\,\{Q\}
$$

from fixed axioms and inference rules. Bob validates the derivation with a
trusted checker and checks that the actual input $\sigma$ satisfies $P$.
The certificate is a proof about the program, not a record of one execution.

Soundness guarantees that every maximal interleaving from such an input is
race-free, terminates successfully, and satisfies $Q$. Independent thread steps
then commute, and termination gives the same final result for all interleavings.
A fixed scheduler selects the reference execution. Writing $I$ for interleaving
semantics and $E$ for reference semantics,

$$
\vdash\{P\}\,C\,\{Q\}\ \land\ \sigma\models P
\quad\Longrightarrow\quad
\exists y.\ \mathsf{Results}_I(C,\sigma)
=\mathsf{Results}_E(C,\sigma)=\{y\}.
$$

The results agree even though interleaving traces may differ. The unique maximal
$E$ trace is finite and successful, providing the reference for bisection.

# Implementation: logic and reference execution

## Model and certificate

The model supports one fixed finite block with separate local stores, a fixed
heap, and collective label-matched barriers, or a standalone barrier-free
sequential command. Expressions are typed, total, deterministic, and local.
Allocation, recursion, atomics, interactions between blocks, and host
launch/return are outside the supported fragment.

The certificate combines local thread derivations with valid barrier contracts.
The separation logic uses the following resources to establish its guarantees:

- **Memory permissions:** positive shares allow reading; full shares allow
  writing. Barriers redistribute permissions without changing the heap.
- **Work credits:** each loop iteration consumes a credit from a finite budget.
- **Phase and synchronization tokens:** threads follow a common finite barrier
  sequence and complete it before finishing.

These are ghost resources used in the proof. Runtime states contain commands,
local stores, and the concrete heap. The [formal specification](semantics.md)
gives the rules and proofs.

## Lowering and reference execution

After checking, Bob lowers the program to GPU code and executes it. Lowering
must preserve the checked program's meaning; the present semantic argument
assumes agreement with the supported GPU behavior:

$$
\mathsf{Results}_{\mathrm{GPU}}(C,\sigma)=\mathsf{Results}_I(C,\sigma),
$$

including arithmetic, memory, and synchronization. This equality is a modeling
assumption, not a proved property of a compiler.

The reference scheduler orders threads and runs the first runnable thread until
it waits or finishes. A barrier releases when all threads offer the same label.
The reference trace uses small steps, so Sue checks one local operation or
collective transition rather than an entire thread segment.
