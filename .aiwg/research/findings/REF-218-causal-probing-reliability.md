---
id: REF-218
title: "How Reliable are Causal Probing Interventions?"
author_credit: "Canby et al."
year: 2025
publication: "IJCNLP–AACL"
kind: paper
status: inducted
confidence: HIGH
source_url: https://aclanthology.org/2025.ijcnlp-long.47/
pdf_sha256: 23065e31930e7c3ceffb45e632369edfef92ad2062ca488076f1237ce17cd44e
pages: 22
tags: [inkling, adapter, reasoning]
---

# How Reliable are Causal Probing Interventions?

Canby et al., 2025. Full paper reviewed for the relevant evidence in
Sections 2–5 and Limitations. The confidence rating applies to the cited result and method
in the paper's setting. The proposed transfer to Inkling requires local
testing. [Primary source](https://aclanthology.org/2025.ijcnlp-long.47/)

## Evidence and application to Inkling

The paper measures both how fully an edit changes the target latent and how little it changes other properties. Methods trade completeness against selectivity, and some nonlinear interventions perform more reliably in the studied setting. A predictable feature, or a successful ablation alone, is weak causal evidence. Validate the intervention with independent readouts, edits and unchanged-property controls.

## Discriminating experiment

Measure targeted behavior change, unrelated constraint retention, zero and matched-norm shuffle controls, and confirmed forward transfer in the normal runtime.

## Related evidence

[REF-203](REF-203-ravel.md) · [REF-217](REF-217-reft.md) · [REF-213](REF-213-causalprism.md)

[Inkling synthesis](../reports/inkling-adapter-reasoning/SYNTHESIS.md) ·
[Acquisition record](../reports/inkling-adapter-reasoning/acquisition.json)
