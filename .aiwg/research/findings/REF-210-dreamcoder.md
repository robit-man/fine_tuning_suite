---
id: REF-210
title: "DreamCoder"
author_credit: "Ellis et al."
year: 2021
publication: "PLDI"
kind: paper
status: inducted
confidence: MODERATE
source_url: https://arxiv.org/abs/2006.08381
pdf_sha256: 547027556f1220f22555c35f91d2527d78d825553a1b24201f58d56274ec0e80
pages: 22
tags: [inkling, adapter, reasoning]
---

# DreamCoder

Ellis et al., 2021. Full paper reviewed for the relevant evidence in
Learning algorithm, Figure 2, and abstraction/dreaming sections. The confidence rating applies to the cited result and method
in the paper's setting. The proposed transfer to Inkling requires local
testing. [Primary source](https://arxiv.org/abs/2006.08381)

## Evidence and application to Inkling

DreamCoder alternates search for solutions, library compression into reusable program abstractions, and recognition-model training on replay and sampled problems. This depends on executable domain languages and tasks in the studied synthesis settings. Its transferable idea is to sample new tasks from verified compositions and train on real outcomes and counterfactuals.

## Discriminating experiment

Try replacing repeated sequences of already verified operations with candidate subroutines. Confirm semantic equivalence under perturbations and compare replay-only with replay plus generated training episodes.

## Related evidence

[REF-204](REF-204-exedec.md) · [REF-212](REF-212-experience-replay.md) · [REF-216](REF-216-h-jepa.md)

[Inkling synthesis](../reports/inkling-adapter-reasoning/SYNTHESIS.md) ·
[Acquisition record](../reports/inkling-adapter-reasoning/acquisition.json)
