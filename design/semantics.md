---
title: Semantics, certification, and proofs
header-includes: |
  \usepackage{tikz}
  \usetikzlibrary{arrows.meta,positioning,fit}
  \setlength{\emergencystretch}{2em}
---

The definitions and rules below specify execution and certification. The proofs
establish soundness and agreement with the reference scheduler. See
[System](system.md) for the motivation, strategy, and implementation overview.

# Execution

## Syntax and states

Let $T$ be a fixed finite nonempty set of threads. Commands are

$$
\begin{split}
C ::= {}&\mathsf{skip}\mid x:=e\mid x:=\mathsf{read}(m,j)
 \mid\mathsf{write}(m,j,e)\mid\mathsf{barrier}(b)\\
 &\mid C;C\mid\mathsf{if}\ g\ \mathsf{then}\ C\ \mathsf{else}\ C
 \mid\mathsf{while}\ g\ \mathsf{do}\ C\mid\mathop{\|}_{t\in T}C_t.
\end{split}
$$

Supported programs are one block with parallel-free thread commands or a
barrier-free sequential command. Within this fragment there is no allocation or recursion. Global allocation and
free use the lifetime proof rules described in [Building programs](programs.md);
each ordinary command segment uses these same byte-resource rules.

A local store is $s$; block stores are $\bar s=(s_t)_{t\in T}$. A finite heap
$H:(m,i)\rightharpoonup v$ has a fixed domain. Memory names distinguish disjoint global
and block-shared parts; both use the same access rules within this block. Expressions
are well-typed, total, deterministic, and local. Write $[\![
e]\!]_s$ for evaluation and $a_s=(m,[\![j]\!]_s)$ for an address. Concrete
configurations are $(C,s,H)$, $(C,\bar s,H)$, or $\mathsf{abort}$.

## Local transitions

Ordinary transitions are $\longrightarrow_I$. A barrier offer is labeled
$\mathrel{\xrightarrow{\mathrm{sync}(b)}_I}$ and is not an ordinary local execution
step. Let $\ell\in\{\tau,\mathrm{sync}(b)\}$, with
$\xrightarrow{\tau}_I=\longrightarrow_I$.

$$
\frac{}{(x:=e,s,H)\longrightarrow_I(\mathsf{skip},s[x\mapsto[\![e]\!]_s],H)}\;\text{Assign}
$$

$$
\frac{a_s\in\operatorname{dom}(H)}{(x:=\mathsf{read}(m,j),s,H)\longrightarrow_I(\mathsf{skip},s[x\mapsto H(a_s)],H)}\;\text{Read}
$$

$$
\frac{a_s\in\operatorname{dom}(H)}{(\mathsf{write}(m,j,e),s,H)\longrightarrow_I(\mathsf{skip},s,H[a_s\mapsto[\![e]\!]_s])}\;\text{Write}
$$

Either read or write steps to $\mathsf{abort}$ when $a_s\notin\operatorname{dom}(H)$.
Only writes change the heap; they do not change its domain.

$$
\frac{(C_1,s,H)\xrightarrow{\ell}_I(C'_1,s',H')}{(C_1;C_2,s,H)\xrightarrow{\ell}_I(C'_1;C_2,s',H')}\;\text{Seq}
$$

$$
\frac{}{(\mathsf{skip};C,s,H)\longrightarrow_I(C,s,H)}\;\text{Seq-Skip}
\qquad
\frac{(C_1,s,H)\longrightarrow_I\mathsf{abort}}{(C_1;C_2,s,H)\longrightarrow_I\mathsf{abort}}\;\text{Seq-Fault}
$$

$$
\frac{[\![g]\!]_s=\mathrm{true}}{(\mathsf{if}\ g\ \mathsf{then}\ C_1\ \mathsf{else}\ C_2,s,H)\longrightarrow_I(C_1,s,H)}\;\text{If-True}
$$

$$
\frac{[\![g]\!]_s=\mathrm{false}}{(\mathsf{if}\ g\ \mathsf{then}\ C_1\ \mathsf{else}\ C_2,s,H)\longrightarrow_I(C_2,s,H)}\;\text{If-False}
$$

For $W=\mathsf{while}\ g\ \mathsf{do}\ C$,

$$
\frac{[\![g]\!]_s=\mathrm{true}}{(W,s,H)\longrightarrow_I(C;W,s,H)}\;\text{While-True}
\qquad
\frac{[\![g]\!]_s=\mathrm{false}}{(W,s,H)\longrightarrow_I(\mathsf{skip},s,H)}\;\text{While-False}.
$$

$$
\frac{}{(\mathsf{barrier}(b),s,H)\mathrel{\xrightarrow{\mathrm{sync}(b)}_I}(\mathsf{skip},s,H)}\;\text{Offer}
$$

Neither $\mathsf{skip}$ nor $\mathsf{abort}$ has a local transition. Sequence
propagation can expose an offer without consuming it. Waiting takes no step.

## Block transitions

For a local step of thread $i$, set $C'_t=C_t$ for $t\ne i$.

$$
\frac{i\in T\quad(C_i,s_i,H)\longrightarrow_I(C'_i,s'_i,H')}{(\mathop{\|}_t C_t,\bar s,H)\longrightarrow_I(\mathop{\|}_t C'_t,\bar s[i\mapsto s'_i],H')}\;\text{Par}
$$

$$
\frac{i\in T\quad(C_i,s_i,H)\longrightarrow_I\mathsf{abort}}{(\mathop{\|}_t C_t,\bar s,H)\longrightarrow_I\mathsf{abort}}\;\text{Par-Fault}
$$

$$
\frac{\forall t\in T.\ (C_t,s_t,H)\mathrel{\xrightarrow{\mathrm{sync}(b)}_I}(C'_t,s_t,H)}{(\mathop{\|}_t C_t,\bar s,H)\longrightarrow_I(\mathop{\|}_t C'_t,\bar s,H)}\;\text{Release}
$$

$$
\frac{\forall t\in T.\ C_t=\mathsf{skip}}{(\mathop{\|}_t C_t,\bar s,H)\longrightarrow_I(\mathsf{skip},\bar s,H)}\;\text{Finish}
$$

Offers execute only through collective release; labels determine matching.
Waiting takes no steps. Scheduling has no fairness constraint.

## Outcomes and validity

A terminal configuration has no successor. A maximal execution is infinite or ends at a
terminal configuration. A finite maximal execution succeeds at whole program
$\mathsf{skip}$, faults at $\mathsf{abort}$, and deadlocks otherwise. An infinite
execution diverges.

Fix an observation function $\mathsf{Obs}$ on final stores and heaps. For $X\in\{I,E\}$
and $\sigma=(\bar s,H)$,

$$
\mathsf{Results}_X(C,\sigma)=
 \{\mathsf{Obs}(\bar s',H')\mid(C,\bar s,H)\longrightarrow_X^*(\mathsf{skip},\bar s',H')\}.
$$

Use a single store for sequential commands. Semantic validity $\models_I\{P\}\,C\,\{Q\}$ requires that every maximal
execution from every input satisfying $P$ is race-free, finite, and successful with $Q$.
A race means enabled accesses by distinct threads to the same cell with at least one
write.

## Canonical reference scheduler

Fix a total order $\prec$ on $T$. For $\gamma=(\mathop{\|}_tC_t,\bar s,H)$ define

$$
\mathrm{Runnable}(\gamma)=\{t\in T\mid\exists\eta.\ (C_t,s_t,H)\longrightarrow_I\eta\}.
$$

The successor $\eta$ may be $\mathsf{abort}$. Offers do not make a thread runnable. The
complete definition of $E$ is:

1.  If runnable threads exist, choose $i=\min_\prec\mathrm{Runnable}(\gamma)$. Apply its
unique ordinary local step, lifted by Par, or step to $\mathsf{abort}$ if its step
faults. These are E-Step and E-Fault.

2.  If no thread is runnable and all offer the same label, perform Release as one step
    (E-Release).

3.  If no thread is runnable and all are $\mathsf{skip}$, perform Finish as one step
    (E-Finish).

4.  Otherwise there is no successor. For standalone sequential commands, $E$ has exactly
the ordinary local $I$ transitions (E-Seq).

Every $E$ transition is one $I$ transition. Selecting the least runnable thread on each
step runs it until it waits or finishes. Determinism holds even without a certificate;
termination and result agreement require validity.

Small steps let a dispute isolate one local operation or collective transition,
rather than a whole thread segment.

# Resources and assertions

## Resource algebra

A resource is $r=(p,k,u,w)$, where

$$
\begin{aligned}
p &: (m,i)\rightharpoonup(v,\pi), &&0<\pi\leq1,\\
k &\in\mathbb N, &&\text{work credits},\\
u &: T\rightharpoonup b, &&\text{access phases},\\
w &: T\rightharpoonup\rho, &&\rho::=\mathrm{end}\mid b;\rho.
\end{aligned}
$$

Protocols are finite. Each of $u,w$ has image size at most one; their agreement
conditions are independent.

Write $|p|$ for the concrete heap obtained by forgetting shares. Composition is partial:

$$
(p_1,k_1,u_1,w_1)\oplus(p_2,k_2,u_2,w_2)=
(p_1\oplus p_2,k_1+k_2,u_1\uplus u_2,w_1\uplus w_2).
$$

For overlapping cells, values
must agree and shares add to at most one. Other cells are retained. For each token map,
domains must be disjoint and the union must have image size at most one. The unit is
$\epsilon=(\varnothing,0,
\varnothing,\varnothing)$.

A positive share permits reading. Share one permits writing and excludes every other
positive share at that cell. A thread token cannot be duplicated because its map key
cannot occur in both operands. Ordinary steps preserve token maps; collective release
changes them together.

## Assertions

Atomic resource assertions describe exactly these resources:

$$
\begin{array}{rcl}
\mathsf{emp}&:& \epsilon,\\
a\mapsto_\pi v &:& (\{a\mapsto(v,\pi)\},0,\varnothing,\varnothing),\\
\mathsf{Credit}(n)&:&(\varnothing,n,\varnothing,\varnothing),\\
\mathsf{Phase}(t,b)&:&(\varnothing,0,\{t\mapsto b\},\varnothing),\\
\mathsf{Sync}(t,\rho)&:&(\varnothing,0,\varnothing,\{t\mapsto\rho\}).
\end{array}
$$

Assertions also have ordinary connectives and logical quantifiers. Pure
facts $B$ inspect local stores and logical values only and are independent of resources.
Use $P\land B$ to attach such a fact without changing the resource described by $P$.
Assertions cannot read unowned concrete memory. Logical substitution is
capture-avoiding.

$$
\begin{split}
(s,r)\models P*Q\quad\Longleftrightarrow\quad
 &\exists r_1,r_2.\ r=r_1\oplus r_2\ \land\\
 &(s,r_1)\models P\ \land\ (s,r_2)\models Q,\\
P\models Q\quad\Longleftrightarrow\quad
 &\forall s,r.\ (s,r)\models P\Rightarrow(s,r)\models Q.
\end{split}
$$

In particular,

$$
(a\mapsto_\pi v)*(a\mapsto_{\pi'}v)\equiv a\mapsto_{\pi+\pi'}v
\quad(\pi+\pi'\leq1),\qquad
\mathsf{Credit}(n+q)\equiv\mathsf{Credit}(n)*\mathsf{Credit}(q).
$$

## Concrete satisfaction

For per-thread resources $r_t=(p_t,k_t,u_t,w_t)$, define

$$
\begin{split}
(\bar s,H)\models\mathop{*}_{t\in T}P_t\quad\Longleftrightarrow\quad
\exists(r_t)_t.\ &\bigoplus_t r_t\text{ is defined},\\
&H=\left|\bigoplus_t p_t\right|,
\quad\forall t.\ (s_t,r_t)\models P_t.
\end{split}
$$

Initial resources contain exactly each thread's own phase and synchronization
tokens.

For a standalone sequential program,

$$
(s,H)\models P\quad\Longleftrightarrow\quad
\exists r=(p,k,\varnothing,\varnothing).\ (s,r)\models P\land H=|p|.
$$

An assertion is
*token-free* when every satisfying resource has $u=w=
\varnothing$. It is *memory-only* when it is token-free and also requires $k=0$.

## Ghost state and execution

Neither shares nor tokens nor credits appear in concrete runtime configurations. They
witness why every concrete step is safe and why execution progresses. A While-True step
removes one credit in the proof; other ordinary steps preserve credits. A release
redistributes permission heaps, updates phase tokens, and removes the common protocol
head, while preserving the concrete heap and credits.

# Certification rules

## Judgments and barrier tables

The local judgment $\Delta\vdash_t\{P\}\,C\,\{Q\}$ describes one parallel-free thread
command. A barrier table contains rows $(b,b',t,I,O)$: entering label and phase $b$,
outgoing phase $b'$, thread $t$, and incoming and outgoing memory-only assertions $I,O$.
Rows may have logical contents parameters. They contain no credits, protocols, phase
tokens, or local-store facts. Checking a local row alone is insufficient; the whole
table must satisfy collective validity.

All local premises below use the same $\Delta,t$, omitted where convenient. Let
$\mathcal D(P,C,Q)$ abbreviate $\Delta\vdash_t\{P\}\,C\,\{Q\}$.

## Local rules

$$
\frac{}{\mathcal D(P,\mathsf{skip},P)}\;\text{L-Skip}
\qquad
\frac{}{\mathcal D(P[e/x],x:=e,P)}\;\text{L-Assign}
$$

For logical values $i,v,z$
unaffected by assignment:

$$
\frac{0<\pi\leq 1}{\mathcal D((m,i)\mapsto_\pi v\land j=i,
x:=\mathsf{read}(m,j),(m,i)\mapsto_\pi v\land x=v)}\;\text{L-Read}
$$

$$
\frac{}{\mathcal D((m,i)\mapsto_1 v\land j=i\land e=z,
 \mathsf{write}(m,j,e),(m,i)\mapsto_1 z)}\;\text{L-Write}
$$

Expression equalities in
these preconditions refer to the current local store.

$$
\frac{\mathcal D(P,C_1,R)\quad\mathcal D(R,C_2,Q)}{\mathcal D(P,C_1;C_2,Q)}\;\text{L-Seq}
$$

$$
\frac{\mathcal D(P\land g,C_1,Q)\quad\mathcal D(P\land\neg g,C_2,Q)}{\mathcal D(P,\mathsf{if}\ g\ \mathsf{then}\ C_1\ \mathsf{else}\ C_2,Q)}\;\text{L-If}
$$

$$
\frac{J\land g\models\mathsf{Credit}(1)*R\quad\mathcal D(R,C,J)}{\mathcal D(J,\mathsf{while}\ g\ \mathsf{do}\ C,J\land\neg g)}\;\text{L-While}
$$

Each true loop unfolding consumes one ghost credit, including inside sequences or
parallel contexts. There is no partial-correctness loop rule.

$$
\frac{P\models P'\quad\mathcal D(P',C,Q')\quad Q'\models Q}{\mathcal D(P,C,Q)}\;\text{L-Consequence}
$$

$$
\frac{\mathcal D(P,C,Q)\quad\mathsf{Mod}(C)\cap\mathsf{FV}(F)=\varnothing\quad\mathrm{FrameOK}(C,F)}{\mathcal D(P*F,C,Q*F)}\;\text{L-Frame}
$$

$\mathsf{Mod}(C)$ is the set of assigned local variables, and $\mathsf{FV}(F)$ includes
free local variables used by the frame. $\mathrm{FrameOK}(C,F)$ means that $C$ is
barrier-free or $F$ is semantically token-free. Credits may be framed across a barrier;
phase and protocol tokens may not.

$$
\frac{\forall z.\ \mathcal D(P(z),C,Q(z))\quad z\notin\mathsf{FV}(C)\cup\mathsf{FV}(\Delta)}{\mathcal D(\exists z.\ P(z),C,\exists z.\ Q(z))}\;\text{L-Exists}
$$

Here $z$ is a logical parameter. All substitutions and witness instantiations must
respect scope.

## Barrier participation

Given $(b,b',t,I,O)\in\Delta$, token-free $F$, and pure $B$, L-Barrier gives

$$
\begin{split}
\Delta\vdash_t\quad
 &\{(I*\mathsf{Phase}(t,b)*\mathsf{Sync}(t,b;\rho)*F)\land B\}\\
 &\qquad\mathsf{barrier}(b)\\
 &\{(O*\mathsf{Phase}(t,b')*\mathsf{Sync}(t,\rho)*F)\land B\}.
\end{split}
$$

This rule justifies participation in a collective release, not independent
execution of an offer. The local store, concrete heap, retained frame, and credits are
unchanged. The permission heap can be redistributed across threads; the total permission
heap must stay the same.

## Collective validity

$\mathsf{Valid}(\Delta)$ quantifies over every label $b$ and every family of rows
$(b,b'_t,t,I_t,O_t)$. Choose one row per thread and instantiate its logical parameters
independently. For all incoming permission heaps $p_t$ and retained permission heaps
$f_t$,

$$
\left(\forall t.\ p_t\models I_t\right)
 \land\left(\bigoplus_t(p_t\oplus f_t)\text{ is defined}\right)
$$

must imply the
existence of $b'$ and heaps $p'_t$ such that

$$
\begin{aligned}
 &\forall t.\ b'_t=b'\ \land\ p'_t\models O_t,\\
 &\bigoplus_t p'_t=\bigoplus_t p_t,\\
 &\bigoplus_t(p'_t\oplus f_t)\text{ is defined}.
\end{aligned}
$$

Here $p\models I$ means satisfaction by the memory-only resource, under
the chosen logical instantiation. Equality includes both shares and values, not just the
underlying concrete heap. No agreement between row parameters is assumed unless
compatible incoming resources force it.

## Program entry and exit

Choose a common phase $b_0$, a common finite protocol $\rho_0$, and finite natural
credit budgets $n_t$. Let

$$
\begin{aligned}
P_t&=H_t*\mathsf{Credit}(n_t)*\mathsf{Phase}(t,b_0)*\mathsf{Sync}(t,\rho_0),\\
Q_t&=\exists k\in\mathbb N.\ H'_t*\mathsf{Credit}(k)*\mathsf{Phase}(t,b_0)*\mathsf{Sync}(t,\mathrm{end}).
\end{aligned}
$$

$H_t,H'_t$ are memory-only assertions, optionally conjoined with local
facts. The postcondition may constrain the remaining credit more precisely.

$$
\frac{\mathsf{Valid}(\Delta)\quad\forall t\in T.\ \Delta\vdash_t\{P_t\}\,C_t\,\{Q_t\}}{\vdash\{\mathop{*}_tP_t\}\,\mathop{\|}_t C_t\,\{\mathop{*}_tQ_t\}}\;\text{L-Par}
$$

The other admission rule is

$$
\frac{\varnothing\vdash_t\{P\}\,C\,\{Q\}\quad
C\text{ barrier- and parallel-free}\quad P,Q\text{ token-free}}{\vdash\{P\}\,C\,\{Q\}}\;\text{L-SeqProg}.
$$

Whole-program judgments are conclusions of L-Par or L-SeqProg.

## Required result

The soundness obligation is

$$
\vdash\{P\}\,C\,\{Q\}\quad\Longrightarrow\quad\models_I\{P\}\,C\,\{Q\}.
$$

See
[the soundness proof](#soundness).

# Soundness

## Statement and invariant

For the [rules and machine](#execution), we establish

$$
\vdash\{P\}\,C\,\{Q\}\quad\Longrightarrow\quad\models_I\{P\}\,C\,\{Q\}.
$$

This is
total correctness for every maximal interleaving, without a fairness assumption. The
proof uses ghost resources; it does not instrument the runtime.

Split a resource as $r=h\oplus g$, with $h=(p,0,\varnothing,\varnothing)$ and
$g=(\varnothing,k,u,w)$. Let $d=h_d\oplus g_d$ be an arbitrary compatible additional
resource, and write $|h|=|p|$. The local concrete heap is $H=|h\oplus h_d|$. An
assertion describes exactly the owned resource $r$, while the concrete heap also
contains the memory described by $d$.

## Local reasoning

### Local progress and access ownership {#lem:progress}

If $\Delta\vdash_t\{P\}\,C\,\{Q\}$
and $(s,r)\models P$, then for every compatible $d$, the configuration
$(C,s,|h\oplus h_d|)$ cannot step to abort. Either $C=\mathsf{skip}$ with
$(s,r)\models Q$, or it has an ordinary step or a barrier offer. Every enabled read owns
a positive share at its target cell; every enabled write owns share one.

*Proof.* Induct on the derivation. Skip supplies its unchanged postcondition. Assignment
is enabled by total expression evaluation. Read and write preconditions supply an
allocated address and the required share, excluding their fault rules. For a sequence,
apply induction to its first command: skip permits Seq-Skip; otherwise lift its step or
offer by Seq. Its fault is excluded. A total guard selects exactly one conditional or
loop rule. A barrier supplies an offer, not an ordinary step.

Consequence transfers the precondition to its premise and, at skip, transfers the
resulting postcondition. For frame, split $r=r_0\oplus r_F$ and apply the premise with
additional resource $r_F\oplus d$; recombine at skip. For exists, choose a witness and
apply the corresponding premise; freshness ensures the choice does not change $C$ or
$\Delta$. The same induction propagates the access ownership facts through sequences and
structural rules. $\square$

### Local preservation {#lem:local}

Under [Local progress and access ownership](#lem:progress)'s hypotheses, suppose

$$
(C,s,H)\longrightarrow_I(C',s',H').
$$

Let $c=1$ if the step uses While-True,
including inside a sequence, and $c=0$ otherwise. There exist $P',h',g'$ such that

$$
\begin{aligned}
 &\Delta\vdash_t\{P'\}\,C'\,\{Q\},\qquad(s',h'\oplus g')\models P',\\
 &(h'\oplus g')\oplus d\text{ is defined},\qquad H'=|h'\oplus h_d|,\\
 &g'=(\varnothing,k-c,u,w),\qquad c\leq k.
\end{aligned}
$$

*Proof.* Induct on the derivation. Assignment uses the substitution lemma. Read
preserves the owned cell and records its value locally. A write owns the full share, so
the target is absent from $h_d$; updating its value in $h$ preserves compatibility and
gives exactly the concrete update. Skip has no step.

For Seq, compose the residual first-command derivation with the second-command
derivation. If the first command is skip, local progress supplies the intermediate
assertion and Seq-Skip preserves resources. A conditional takes the derivation of the
selected branch. A false loop guard gives the skip postcondition. A true guard uses
$J\land g\models\mathsf{Credit}(1)*R$: remove that single credit and compose
$\{R\}\,C\,\{J\}$ with the original loop derivation. All other ordinary steps preserve
credits; all preserve phase and protocol tokens.

For consequence retain its entailments. For frame apply induction with $r_F\oplus d$ as
the additional resource, then recombine $r_F$. The variable side condition preserves its
local facts; write exclusivity preserves its memory values. Exists retains a selected
witness. A barrier has no ordinary step, so its case is vacuous. $\square$

## Collective reasoning

### Collective preservation {#lem:collective}

Suppose $\mathsf{Valid}(\Delta)$, compatible
resources $r_t=h_t\oplus g_t$ describe $H$, each thread owns exactly its own phase and
protocol tokens, and

$$
(s_t,r_t)\models P_t,\qquad\Delta\vdash_t\{P_t\}\,C_t\,\{Q_t\}.
$$

If all threads offer label $b$, a collective release produces residual derivations with
the same $Q_t$ and compatible resources describing the same heap. All threads advance
from a common protocol $b;\rho$ to $\rho$ and to one common outgoing phase. Credits and
stores are unchanged.

*Proof.* Induction through each derivation's enclosing sequence and structural rules
exposes a barrier row and an input assertion

$$
(I_t*\mathsf{Phase}(t,b)*\mathsf{Sync}(t,b;\rho_t)*F_t)\land B_t,
$$

where $F_t$ is
token-free and $B_t$ is pure. Token compatibility forces the tails $\rho_t$ to agree.
Split off the incoming contract heap $p_t$ and retained frame heap $f_t$. Collective
validity supplies outgoing $p'_t$ satisfying the selected $O_t$, a common outgoing
phase, equality of total contract heaps, and compatibility with all $f_t$. Update all
tokens together, preserving their singleton domains. Retain frames, credits, and stores.

The resulting output assertions satisfy the residual derivations: replace each exposed
barrier by skip using its output assertion, then rebuild the enclosing sequence and
structural rules. Barrier-crossing frame restrictions ensure no unchanged frame hides a
token that needs updating. The aggregate permission heap is unchanged, hence so is the
concrete heap. $\square$

### Finite-prefix invariant {#lem:prefix}

Fix an admitted program, an input satisfying its
precondition, and particular initial resource witnesses with total credit $K_0$. Every
finite execution prefix
$\pi:\gamma_0\longrightarrow_I\cdots\longrightarrow_I\gamma_n$
avoids abort. It has current witnesses with total credit $K_n$ and

$$
K_n+L(\pi)=K_0,
$$

where $L(\pi)$ counts true loop unfoldings. Before completion, each residual thread
command is derivable with its original postcondition under a satisfied current
precondition. Resources remain compatible and describe the entire current heap; each
thread still owns exactly its own tokens. At completion the resources establish the
program postcondition. The sequential case has one token-free resource and an empty
table.

*Proof.* Induct on prefix length. At length zero, input witnesses and L-Par or L-SeqProg
supply all claims. A Par step uses local preservation with all other threads' resources
as $d$; only a true loop unfolding decreases credit. A Release step uses collective
preservation and preserves total credits. Par-Fault is excluded by local progress. At
Finish every thread is skip, so local progress gives every $Q_t$; the compatible
witnesses establish their separating conjunction. For a sequential step use local
preservation with $d=\epsilon$. At sequential skip, local progress gives $Q$. Completed
configurations have no successor. $\square$

## Global safety and progress

### No races or deadlocks {#lem:global}

Every reachable configuration is race-free and is
either successful with its postcondition or has a successor.

*Proof.* Fix a finite prefix and apply [Finite-prefix invariant](#lem:prefix). Two reads do not conflict. An enabled write and read to the
same cell by distinct threads would require combined share $1+\pi>1$. Two writes require
share $2$. Both contradict resource compatibility, so no race is enabled.

For a block, local progress gives each thread skip, an ordinary step, or a barrier
offer. If any ordinary step exists, Par applies. Otherwise all threads are skip or
waiting. All skip enables Finish; all offering the same label enables Release. A skip
thread's final postcondition requires protocol end, incompatible with another thread's
offered protocol $b;\rho$. Two different offered labels require different protocol
heads, also incompatible. These exhaust the cases. An early offer has not yet consumed
its protocol head, since only collective release does so. Thus there is no remaining
stuck block. A sequential program has no offers, so local progress directly gives a step
or successful skip. $\square$

## Termination and soundness

### No infinite execution {#lem:termination}

Every execution from an admitted input is finite.

*Proof.* Nonnegative credits and the finite-prefix equation imply at most $K_0$ true
loop unfoldings along any execution. If an infinite execution existed, take its suffix
after the last such unfolding, or the whole execution if there are none. Each residual
command is finite syntax. With no further true unfolding, atomic commands finish,
sequences consume finite components, conditionals select one branch, and each
encountered loop exits. A structural induction therefore bounds the remaining steps.
There are finitely many threads, releases advance commands, and waiting takes no steps.
No infinite suffix exists, a contradiction.

$\square$

### Soundness theorem

For programs admitted by L-Par or L-SeqProg,
$\vdash\{P\}\,C\,\{Q\}$ implies $\models_I\{P\}\,C\,\{Q\}$.

*Proof.* Fix any input satisfying $P$ and witnesses for it. Every maximal execution is
finite by [No infinite execution](#lem:termination),
avoids faults by [Finite-prefix invariant](#lem:prefix),
and is race-free by [No races or deadlocks](#lem:global).
Its last configuration has no successor by maximality. Global progress therefore makes
it whole-program skip satisfying $Q$. Both the input and execution were arbitrary. $\square$

# Deterministic results

## Scheduler determinism

Use the interleaving relation $I$ and canonical scheduler $E$ from
[Execution](#execution).

Every configuration in the supported fragment has at most one $E$
successor.

*Proof.* If runnable threads exist, the least one in the fixed total order is unique.
Its ordinary local step is unique because expressions and local control are
deterministic. A fault is also a uniquely determined successor. If none are runnable,
collective release and whole-block finish are mutually exclusive and each determines one
successor. Otherwise there is no step. Standalone sequential commands use the
deterministic local relation. $\square$

## Commuting enabled steps

### Local diamond

For any $\gamma$ reachable from an input satisfying the
precondition of a certified program,

$$
\gamma\longrightarrow_I\gamma_1\ \land\ \gamma\longrightarrow_I\gamma_2\ \land\ \gamma_1\ne\gamma_2
 \quad\Longrightarrow\quad
 \exists\delta.\ \gamma_1\longrightarrow_I\delta\ \land\ \gamma_2\longrightarrow_I\delta.
$$

*Proof.* Soundness excludes faults. When release is enabled, all threads are offering
and none has an ordinary step; when finish is enabled, all are skip. These collective
transitions are therefore the only possible transition in their respective states. Local
transitions are deterministic, so distinct successors must come from ordinary steps of
different threads.

The threads modify separate local stores. Their address and expression evaluations use
those stores only. Race freedom excludes a write by either step to any cell accessed by
the other. Read/read overlap is harmless; writes to different cells commute. Thus each
step remains enabled after the other, sees the same values, and has the same effect.
Performing both in either order gives the same residual commands, local stores, and
concrete heap. $\square$

```{=latex}
\begin{center}
\begin{tikzpicture}[node distance=13mm and 22mm,a/.style={-{Latex}}]
\node (g) {$\gamma$};
\node[below left=of g] (g1) {$\gamma_1$};
\node[below right=of g] (g2) {$\gamma_2$};
\node[below right=of g1] (d) {$\delta$};
\draw[a] (g)--node[above left]{thread $i$}(g1);
\draw[a] (g)--node[above right]{thread $j$}(g2);
\draw[a] (g1)--node[below left]{thread $j$}(d);
\draw[a] (g2)--node[below right]{thread $i$}(d);
\end{tikzpicture}
\end{center}
```

## Unique final state

Every configuration reachable from a certified, admitted input has exactly
one reachable terminal state, and that state is successful.

*Proof.* Soundness gives termination and excludes unsuccessful terminal states. Use
well-founded induction over the transition relation on reachable configurations. A
terminal configuration is its own unique final state. Otherwise consider two executions
to final states $f_1,f_2$ with first successors $\gamma_1,\gamma_2$. If these successors
coincide, induction gives $f_1=f_2$. If they differ, the local diamond provides $\delta$
reachable in one step from each. Termination and progress give a final state $f$
reachable from $\delta$. Induction at $\gamma_1$ gives $f_1=f$, and induction at
$\gamma_2$ gives $f_2=f$. Existence follows from termination and progress. Thus the
unique final state includes the entire final stores and heap, not merely a selected
observation. $\square$

## Reference agreement

If $\vdash\{P\}\,C\,\{Q\}$ and $\sigma\models P$, then

$$
\exists y.\ \mathsf{Results}_E(C,\sigma)=\mathsf{Results}_I(C,\sigma)=\{y\}.
$$

The
unique maximal $E$ execution is finite, successful, and satisfies $Q$.

*Proof.* Every $E$ transition is an $I$ transition. Conversely, if $I$ can step, either
a thread has an ordinary step, all threads can release, or all threads have finished.
The corresponding canonical rule is enabled, so $E$ creates no new terminal
configurations. The sequential case is immediate because the relations coincide.
Scheduler determinism gives one maximal reference execution. Soundness for $I$ makes it
finite and successful with $Q$. The unique-final-state lemma makes every $I$ execution
finish at the same state. Apply the fixed observation function to obtain $y$. $\square$

## Consequence for bisection

The unique finite reference trace lets parties using the same initial state
isolate one disputed transition for a judge. Agreement with GPU results requires
$\mathsf{Results}_{\mathrm{GPU}}=\mathsf{Results}_I$ for the supported behavior,
including arithmetic, memory, and synchronization. These semantic results do not
establish cryptographic or economic security of the dispute protocol.
