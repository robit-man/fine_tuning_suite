---
id: REF-215
title: "Less is More: Recursive Reasoning with Tiny Networks"
author_credit: "Jolicoeur-Martineau"
year: 2025
publication: "Preprint"
kind: paper
status: inducted
confidence: MODERATE
source_url: https://arxiv.org/abs/2510.04871
pdf_sha256: c2b3ef5a8d6bc68e667aa01e8405dcfd9ebe88cfe1c6e58f04c5a6d652ce7af9
pages: 12
tags: [inkling, adapter, reasoning]
---

# Less is More: Recursive Reasoning with Tiny Networks

Jolicoeur-Martineau, 2025. Full paper reviewed for the relevant evidence in
Sections 2.4, 3 and 4. The confidence rating applies to the cited result and method
in the paper's setting. The proposed transfer to Inkling requires local
testing. [Primary source](https://arxiv.org/abs/2510.04871)

## Evidence and application to Inkling

A small network iteratively refines a latent solution and receives supervision at multiple refinement steps. It shows task-specific improvements on selected grid tasks. Its training and puzzle encoding differ from frozen Inkling hidden states. Use repeated small adapter updates and a calibrated halt policy after measuring the effect of one update, with depth held fixed in the backbone.

## Discriminating experiment

Compare one versus several adapter steps at equal backbone calls and with equal total compute. Test that intermediate predictions and interventions change task outcomes, instead of using convergence as a proxy for correctness.

## Related evidence

[REF-201](REF-201-clrs.md) · [REF-202](REF-202-discrete-reasoning.md) · [REF-208](REF-208-latent-program-networks.md)

[Inkling synthesis](../reports/inkling-adapter-reasoning/SYNTHESIS.md) ·
[Acquisition record](../reports/inkling-adapter-reasoning/acquisition.json)
