---
id: REF-201
title: "The CLRS Algorithmic Reasoning Benchmark"
author_credit: "Veličković et al."
year: 2022
publication: "ICML"
kind: paper
status: inducted
confidence: HIGH
source_url: https://proceedings.mlr.press/v162/velickovic22a.html
pdf_sha256: df2c151510cee51d1b1ed5e9db2c754e0af383327b67daf3d743b1aa2a9b6fb4
pages: 19
tags: [inkling, adapter, reasoning]
---

# The CLRS Algorithmic Reasoning Benchmark

Veličković et al., 2022. Full paper reviewed for the relevant evidence in
Sections 3.1–3.2 and 4. The confidence rating applies to the cited result and method
in the paper's setting. The proposed transfer to Inkling requires local
testing. [Primary source](https://proceedings.mlr.press/v162/velickovic22a.html)

## Evidence and application to Inkling

CLRS supplies typed graph inputs, outputs, and intermediate probes for 30 algorithms. Its baselines test generalization to longer inputs and include a mixed ground-truth and model-predicted hint regime. The graph and probes are provided by the benchmark. Borrow typed trace supervision and size/OOD splits. In the adapter, score recovery when the processor consumes its own predicted state and make termination independent of oracle trace length.

## Discriminating experiment

Compare final-only, transition-supervised, and transition-supervised with on-policy corrections on the same data. Hold out operation order, graph topology, and size independently.

## Related evidence

[REF-202](REF-202-discrete-reasoning.md) · [REF-204](REF-204-exedec.md) · [REF-215](REF-215-tiny-recursive-model.md)

[Inkling synthesis](../reports/inkling-adapter-reasoning/SYNTHESIS.md) ·
[Acquisition record](../reports/inkling-adapter-reasoning/acquisition.json)
