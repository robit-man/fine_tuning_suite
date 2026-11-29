---
id: REF-205
title: "debug-gym"
author_credit: "Yuan et al."
year: 2025
publication: "Author paper"
kind: paper
status: inducted
confidence: MODERATE
source_url: https://arxiv.org/abs/2503.21557
pdf_sha256: a9b5fff511757daa05e8fbe586eee242a65f5e444470146a46abd2e41c9fc99f
pages: 33
tags: [inkling, adapter, reasoning]
---

# debug-gym

Yuan et al., 2025. Full paper reviewed for the relevant evidence in
Sections 2.1, 3.1 and 3.3. The confidence rating applies to the cited result and method
in the paper's setting. The proposed transfer to Inkling requires local
testing. [Primary source](https://arxiv.org/abs/2503.21557)

## Evidence and application to Inkling

The environment treats a repository as partially observed and allows targeted runtime inspection. Debugging tools helped in some suites and rarely helped on simple Aider cases. The paper's SWE-bench integration can expose tests differently from an official held-out run. Use normalized, versioned runtime observations and train the model to ask which permitted observation would separate plausible causes.

## Discriminating experiment

Compare against equal-tool stock and a deterministic heuristic for choosing tests. Log repair validity and whether tool calls actually eliminated hypotheses.

## Related evidence

[REF-204](REF-204-exedec.md) · [REF-206](REF-206-swe-gym.md) · [REF-213](REF-213-causalprism.md)

[Inkling synthesis](../reports/inkling-adapter-reasoning/SYNTHESIS.md) ·
[Acquisition record](../reports/inkling-adapter-reasoning/acquisition.json)
