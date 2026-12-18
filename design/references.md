---
title: References
bibliography: design/references.bib
---

# Reading guide

- **Motivation:** optimistic verification and bisection
  [@teutsch2019verification]; outsourced tensor computation
  [@cryptoeconlab2026hellas].
- **Strategy:** proof-carrying code separates untrusted proof production from
  trusted checking [@necula1997pcc].
- **Ownership and soundness:** concurrent separation logic
  [@ohearn2007resources], with trace-based [@brookes2007semantics], operational
  [@vafeiadis2011operational], and GPU soundness arguments [@asakura2016gpucsl].
- **Determinism:** fractional permissions for structured parallel programs
  [@boyland2003permissions], and agreement between interleaving and lockstep
  execution for race-free GPU programs [@kojima2017gpu].
- **Termination and barriers:** consumable resources [@atkey2011resources],
  time credits [@chargueraud2019credits], liveness obligations
  [@dosualdo2021tada], and collective permission redistribution
  [@hobor2012barriers].

The design uses credits for loop iterations, a common finite barrier sequence,
and a run-until-barrier reference scheduler. Its barrier reasoning includes
termination and complete participation.

# Bibliography

::: {#refs}
:::
