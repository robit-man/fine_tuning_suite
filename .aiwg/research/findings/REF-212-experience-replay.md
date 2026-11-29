---
id: REF-212
title: "Experience Replay for Continual Learning"
author_credit: "Rolnick et al."
year: 2019
publication: "NeurIPS"
kind: paper
status: inducted
confidence: HIGH
source_url: https://arxiv.org/abs/1811.11682
pdf_sha256: d67eea63e22842c92d9e7f84eb704e3f834bdc5998393853dc4291625d380345
pages: 14
tags: [inkling, adapter, reasoning]
---

# Experience Replay for Continual Learning

Rolnick et al., 2019. Full paper reviewed for the relevant evidence in
Sections 3–4 and buffer ablations. The confidence rating applies to the cited result and method
in the paper's setting. The proposed transfer to Inkling requires local
testing. [Primary source](https://arxiv.org/abs/1811.11682)

## Evidence and application to Inkling

Replay mixes old trajectories with new data to reduce forgetting in studied Atari and DMLab environments. Bounded replay remains useful in the paper's experiments. The retention effect for language adapters remains an experimental question. Replay old successful and failed transitions, balance by operation/role and age, and keep retention measurements separate from sample selection.

## Discriminating experiment

Compare no replay, reservoir replay and balanced replay across multiple update sequences and restarts. Report backward and forward transfer and the cost of changing the active snapshot.

## Related evidence

[REF-209](REF-209-arc-test-time-training.md) · [REF-210](REF-210-dreamcoder.md) · [REF-206](REF-206-swe-gym.md)

[Inkling synthesis](../reports/inkling-adapter-reasoning/SYNTHESIS.md) ·
[Acquisition record](../reports/inkling-adapter-reasoning/acquisition.json)
