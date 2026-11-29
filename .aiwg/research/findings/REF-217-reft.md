---
id: REF-217
title: "ReFT"
author_credit: "Wu et al."
year: 2024
publication: "NeurIPS"
kind: paper
status: inducted
confidence: HIGH
source_url: https://arxiv.org/abs/2404.03592
pdf_sha256: 0a05f0a333aaa5a660fcd04ebe773904a880168480990dd5e42ab5e0ec56e32b
pages: 49
tags: [inkling, adapter, reasoning]
---

# ReFT

Wu et al., 2024. Full paper reviewed for the relevant evidence in
Definitions 3.1–3.2, Section 4, and Limitations. The confidence rating applies to the cited result and method
in the paper's setting. The proposed transfer to Inkling requires local
testing. [Primary source](https://arxiv.org/abs/2404.03592)

## Evidence and application to Inkling

ReFT adapts a frozen language model through trained representation interventions at selected layers and positions. Its low-rank formulation provides a parameter-efficient baseline for a coda write. Published results use other models and tasks. An Inkling conditional write that reads episode state is an extension and needs its own measured causality and generation-quality tests.

## Discriminating experiment

Compare a stock coda, same-data LoRA, a state-conditioned intervention, and textual injection of the same state. Evaluate at zero copy-logit bias and match reference/counterfactual write strengths.

## Related evidence

[REF-203](REF-203-ravel.md) · [REF-218](REF-218-causal-probing-reliability.md) · [REF-204](REF-204-exedec.md)

[Inkling synthesis](../reports/inkling-adapter-reasoning/SYNTHESIS.md) ·
[Acquisition record](../reports/inkling-adapter-reasoning/acquisition.json)
