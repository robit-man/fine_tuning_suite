---
id: REF-202
title: "Discrete Neural Algorithmic Reasoning"
author_credit: "Rodionov and Prokhorenkova"
year: 2024
publication: "ICML"
kind: paper
status: inducted
confidence: MODERATE
source_url: https://arxiv.org/abs/2402.11628
pdf_sha256: 5b043112e83ff6ebb71518c7b694f10df2265f730bdfc1f10eb7ae3c25bf7228
pages: 15
tags: [inkling, adapter, reasoning]
---

# Discrete Neural Algorithmic Reasoning

Rodionov and Prokhorenkova, 2024. Full paper reviewed for the relevant evidence in
Sections 3.2–3.5 and 4. The confidence rating applies to the cited result and method
in the paper's setting. The proposed transfer to Inkling requires local
testing. [Primary source](https://arxiv.org/abs/2402.11628)

## Evidence and application to Inkling

The authors discretize learned execution state and handle exact scalars through a separate constrained interface. They report successful length extrapolation on selected graph algorithms and prove correctness under conditions for specific learned transitions. Their assumptions include access to the task graph and an appropriate state vocabulary. Preserve exact IDs, counts, signatures and scalar values in a symbolic record while learning which record to use.

## Discriminating experiment

Hold latent state constant and swap one discrete reference. Check completeness of the resulting downstream change and verify the exact processor against an independent oracle.

## Related evidence

[REF-201](REF-201-clrs.md) · [REF-203](REF-203-ravel.md) · [REF-218](REF-218-causal-probing-reliability.md)

[Inkling synthesis](../reports/inkling-adapter-reasoning/SYNTHESIS.md) ·
[Acquisition record](../reports/inkling-adapter-reasoning/acquisition.json)
