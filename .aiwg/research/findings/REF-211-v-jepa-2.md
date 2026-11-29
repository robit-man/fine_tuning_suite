---
id: REF-211
title: "V-JEPA 2"
author_credit: "Assran et al."
year: 2025
publication: "Author paper"
kind: paper
status: inducted
confidence: MODERATE
source_url: https://arxiv.org/abs/2506.09985
pdf_sha256: 9cfcfde5fb0d9730637da5b9e7317825c3f3d09e91f3553e22eeba42c74d2226
pages: 48
tags: [inkling, adapter, reasoning]
---

# V-JEPA 2

Assran et al., 2025. Full paper reviewed for the relevant evidence in
Sections 2–3 and robot planning evaluation. The confidence rating applies to the cited result and method
in the paper's setting. The proposed transfer to Inkling requires local
testing. [Primary source](https://arxiv.org/abs/2506.09985)

## Evidence and application to Inkling

V-JEPA 2 learns visual states with masked latent prediction, then uses robot video and actions to train an action-conditioned predictor. The planning experiments score predicted outcomes in representation space and replan with observations. Its visual setting does not establish alignment with code or tool text. Use candidate action predictions as ranking features and update state from actual tool evidence.

## Discriminating experiment

Shuffle action labels and compare with a state-only predictor. Measure action ranking under intervention and close the loop by executing the chosen permitted diagnostic.

## Related evidence

[REF-213](REF-213-causalprism.md) · [REF-214](REF-214-arc-agi-3.md) · [REF-216](REF-216-h-jepa.md)

[Inkling synthesis](../reports/inkling-adapter-reasoning/SYNTHESIS.md) ·
[Acquisition record](../reports/inkling-adapter-reasoning/acquisition.json)
