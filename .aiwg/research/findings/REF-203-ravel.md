---
id: REF-203
title: "RAVEL"
author_credit: "Huang et al."
year: 2024
publication: "ACL"
kind: paper
status: inducted
confidence: HIGH
source_url: https://aclanthology.org/2024.acl-long.470/
pdf_sha256: 74313569bc8e9bdd5ca878bc26d0cbd9a562997ccfcab2d607fc3f37157af2eb
pages: 19
tags: [inkling, adapter, reasoning]
---

# RAVEL

Huang et al., 2024. Full paper reviewed for the relevant evidence in
Sections 2–4 and Figure 1. The confidence rating applies to the cited result and method
in the paper's setting. The proposed transfer to Inkling requires local
testing. [Primary source](https://aclanthology.org/2024.acl-long.470/)

## Evidence and application to Inkling

RAVEL tests a representation intervention by transferring a target attribute while measuring whether another attribute stays correct. Its controlled facts and stable completions differ from code repair. Transfer the paired cause and isolation design. Edit a candidate cause in the adapter state while binding the same repository and requirement IDs. Score whether the next operation changes and unrelated constraints stay stable.

## Discriminating experiment

Use an unchanged-logit, zero-write, matched-norm random write, and unrelated-slot swap as controls. Include a full end-to-end task measure in addition to intervention success.

## Related evidence

[REF-217](REF-217-reft.md) · [REF-218](REF-218-causal-probing-reliability.md) · [REF-213](REF-213-causalprism.md)

[Inkling synthesis](../reports/inkling-adapter-reasoning/SYNTHESIS.md) ·
[Acquisition record](../reports/inkling-adapter-reasoning/acquisition.json)
