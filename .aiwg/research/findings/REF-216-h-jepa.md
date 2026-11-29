---
id: REF-216
title: "H-JEPA"
author_credit: "Zhang et al."
year: 2026
publication: "Preprint v2"
kind: paper
status: inducted
confidence: MODERATE
source_url: https://arxiv.org/abs/2610.06805v2
pdf_sha256: fc6b8b1c04d7f2809bcb44815bc9188a29488ebbc2f0f8e1c175d1e3f8f5e0eb
pages: 41
tags: [inkling, adapter, reasoning]
---

# H-JEPA

Zhang et al., 2026. Full paper reviewed for the relevant evidence in
Sections 2, 4.1–4.2, Figures 4–6. The confidence rating applies to the cited result and method
in the paper's setting. The proposed transfer to Inkling requires local
testing. [Primary source](https://arxiv.org/abs/2610.06805v2)

## Evidence and application to Inkling

The hierarchy learns action-conditioned prediction at different temporal strides. Higher-level predicted states supply subgoals for lower-level planning. The selective abstraction depends on separable event timescales. Some studied manipulation settings show less separation. Borrow a slow task/subgoal state beside fast evidence updates only after the one-step feedback loop works.

## Discriminating experiment

Compare flat and hierarchical updates at equal action and compute budgets. Check whether the slow state retains the information needed to choose an action, especially under rapid changes in the goal.

## Related evidence

[REF-210](REF-210-dreamcoder.md) · [REF-211](REF-211-v-jepa-2.md) · [REF-214](REF-214-arc-agi-3.md)

[Inkling synthesis](../reports/inkling-adapter-reasoning/SYNTHESIS.md) ·
[Acquisition record](../reports/inkling-adapter-reasoning/acquisition.json)
