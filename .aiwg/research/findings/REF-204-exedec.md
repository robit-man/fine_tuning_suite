---
id: REF-204
title: "ExeDec"
author_credit: "Shi et al."
year: 2024
publication: "ICLR"
kind: paper
status: inducted
confidence: HIGH
source_url: https://arxiv.org/abs/2307.13883
pdf_sha256: bbead73ae258a5267f7c24da18c48c6d64c2e99473c4b0d39d2e5fb00a9c57b5
pages: 30
tags: [inkling, adapter, reasoning]
---

# ExeDec

Shi et al., 2024. Full paper reviewed for the relevant evidence in
Sections 3–5 and Limitations. The confidence rating applies to the cited result and method
in the paper's setting. The proposed transfer to Inkling requires local
testing. [Primary source](https://arxiv.org/abs/2307.13883)

## Evidence and application to Inkling

ExeDec predicts intermediate outputs, proposes the next subprogram, executes it, and continues from the executed state. Explicit subgoals improved many compositional splits on RobustFill and DeepCoder, with exceptions relative to its no-subgoal control. Training used ground-truth decompositions from synthetic programs. Use verifiable milestones such as reproducing a failure or eliminating a hypothesis as supervision.

## Discriminating experiment

Compare prediction plus execution with execution alone. Hold out such compositions as an unseen sequence of two familiar operations and a familiar operation in a new control-flow context.

## Related evidence

[REF-201](REF-201-clrs.md) · [REF-205](REF-205-debug-gym.md) · [REF-207](REF-207-induction-transduction.md)

[Inkling synthesis](../reports/inkling-adapter-reasoning/SYNTHESIS.md) ·
[Acquisition record](../reports/inkling-adapter-reasoning/acquisition.json)
