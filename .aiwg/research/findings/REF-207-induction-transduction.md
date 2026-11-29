---
id: REF-207
title: "Combining Induction and Transduction for Abstract Reasoning"
author_credit: "Li et al."
year: 2024
publication: "Author paper"
kind: paper
status: inducted
confidence: MODERATE
source_url: https://arxiv.org/abs/2411.02272
pdf_sha256: 31ba234dc32b3d7acc55fe9098a5fe0b77a9e78a1f41dc8bd42b0b475ea81120
pages: 47
tags: [inkling, adapter, reasoning]
---

# Combining Induction and Transduction for Abstract Reasoning

Li et al., 2024. Full paper reviewed for the relevant evidence in
Sections 3–5 and Appendix on inference. The confidence rating applies to the cited result and method
in the paper's setting. The proposed transfer to Inkling requires local
testing. [Primary source](https://arxiv.org/abs/2411.02272)

## Evidence and application to Inkling

Using related training data and model architectures, executable program induction and direct output prediction solve different ARC tasks. Induction helps precise compositional rules, while transduction handles some perceptual patterns better. The study builds on synthetic variants of ARC training programs. Keep an executable hypothesis lane and a directly predicted-grid control. Demonstrations filter candidate rules, and distinct rules that agree on examples remain distinct.

## Discriminating experiment

Report proposal coverage before ranking, exact execution after ranking, duplicate outputs, and compute spent per attempt. Evaluate unseen generator lineages and operator compositions.

## Related evidence

[REF-204](REF-204-exedec.md) · [REF-208](REF-208-latent-program-networks.md) · [REF-209](REF-209-arc-test-time-training.md)

[Inkling synthesis](../reports/inkling-adapter-reasoning/SYNTHESIS.md) ·
[Acquisition record](../reports/inkling-adapter-reasoning/acquisition.json)
