---
id: REF-209
title: "The Surprising Effectiveness of Test-Time Training for Abstract Reasoning"
author_credit: "Akyürek et al."
year: 2024
publication: "Author paper"
kind: paper
status: inducted
confidence: MODERATE
source_url: https://arxiv.org/abs/2411.07279
pdf_sha256: 9da8f434864b90ec18378dfa8c920e1d128e5bb694343f8a5a524302e17a5dad
pages: 22
tags: [inkling, adapter, reasoning]
---

# The Surprising Effectiveness of Test-Time Training for Abstract Reasoning

Akyürek et al., 2024. Full paper reviewed for the relevant evidence in
Sections 2–4 and Appendix C. The confidence rating applies to the cited result and method
in the paper's setting. The proposed transfer to Inkling requires local
testing. [Primary source](https://arxiv.org/abs/2411.07279)

## Evidence and application to Inkling

The authors combine prior fine-tuning, leave-one-out auxiliary tasks, equivariant grid augmentation, and temporary task-specific LoRA. Their improvements depend on pretraining for similar problems and available compute. The reported A100 procedure in Appendix C takes roughly 12 hours across 100 validation tasks. Test cheaper per-episode latent adaptation first, with task-local LoRA as an A100 comparison.

## Discriminating experiment

Reset adapters between independent puzzles, derive losses only from provided demonstrations, and count both optimization and sampled execution against the budget.

## Related evidence

[REF-207](REF-207-induction-transduction.md) · [REF-208](REF-208-latent-program-networks.md) · [REF-212](REF-212-experience-replay.md)

[Inkling synthesis](../reports/inkling-adapter-reasoning/SYNTHESIS.md) ·
[Acquisition record](../reports/inkling-adapter-reasoning/acquisition.json)
