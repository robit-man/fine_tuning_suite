---
id: REF-208
title: "Searching Latent Program Spaces"
author_credit: "Macfarlane and Bonnet"
year: 2025
publication: "NeurIPS Spotlight"
kind: paper
status: inducted
confidence: HIGH
source_url: https://arxiv.org/abs/2411.08706v3
pdf_sha256: 5ee81d4801dac08715827ba8bff877bdeb2ba1255526e1490a53ecd1a9ca3372
pages: 58
tags: [inkling, adapter, reasoning]
---

# Searching Latent Program Spaces

Macfarlane and Bonnet, 2025. Full paper reviewed for the relevant evidence in
Sections 4–6 and Table 4. The confidence rating applies to the cited result and method
in the paper's setting. The proposed transfer to Inkling requires local
testing. [Primary source](https://arxiv.org/abs/2411.08706v3)

## Evidence and application to Inkling

The latent program encoder initializes a task-specific continuous program. A decoder predicts mappings, and search can refine the latent against demonstrated pairs without persistent model changes. Leave-one-pair-out encoding makes it harder to bypass the task through target copying. The paper reports improved held-out ARC-AGI performance with search, but also examples where latent composition fails and a narrow program prior limits transfer.

## Discriminating experiment

Hold actions and inference FLOPs fixed. Compare no search, random restart, discrete program search and a small task-local latent update, using held-out demonstration likelihood and exact outputs independently.

## Related evidence

[REF-207](REF-207-induction-transduction.md) · [REF-209](REF-209-arc-test-time-training.md) · [REF-215](REF-215-tiny-recursive-model.md)

[Inkling synthesis](../reports/inkling-adapter-reasoning/SYNTHESIS.md) ·
[Acquisition record](../reports/inkling-adapter-reasoning/acquisition.json)
