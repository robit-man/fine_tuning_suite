---
id: REF-213
title: "CausalPrism"
author_credit: "Feng and Rudzicz"
year: 2026
publication: "Findings of EMNLP"
kind: paper
status: inducted
confidence: MODERATE
source_url: https://aclanthology.org/2026.findings-emnlp.1294/
pdf_sha256: f289afa8c0f7bdc3d85f4e59b5e0c9fc9138ff17a485c26b88b876b65dfcab1a
pages: 26
tags: [inkling, adapter, reasoning]
---

# CausalPrism

Feng and Rudzicz, 2026. Full paper reviewed for the relevant evidence in
Sections 2–4 and Table 2. The confidence rating applies to the cited result and method
in the paper's setting. The proposed transfer to Inkling requires local
testing. [Primary source](https://aclanthology.org/2026.findings-emnlp.1294/)

## Evidence and application to Inkling

CausalPrism distinguishes prior, forward tracing, belief updating, and sensitivity to who performed an intervention. Best reported pooled belief-update accuracy was 0.613, even though some models performed strongly on tracing. These are constructed DAG scenarios, so the finding motivates a separate real-repository revision test. The trace must represent which evidence contradicts a cause and which evidence is irrelevant.

## Discriminating experiment

Use pairs where a diagnostic contradicts the initial candidate, a different diagnostic confirms it, and an uninformative observation leaves it unchanged. Independently test selective revision and justified abstention.

## Related evidence

[REF-203](REF-203-ravel.md) · [REF-205](REF-205-debug-gym.md) · [REF-218](REF-218-causal-probing-reliability.md)

[Inkling synthesis](../reports/inkling-adapter-reasoning/SYNTHESIS.md) ·
[Acquisition record](../reports/inkling-adapter-reasoning/acquisition.json)
