---
id: REF-206
title: "Training Software Engineering Agents and Verifiers with SWE-Gym"
author_credit: "Pan et al."
year: 2025
publication: "Author paper"
kind: paper
status: inducted
confidence: MODERATE
source_url: https://arxiv.org/abs/2412.21139
pdf_sha256: 5c35e277544323fcc4ce8929e208bb8cc32efbbd40b8069c7daa084548d79396
pages: 21
tags: [inkling, adapter, reasoning]
---

# Training Software Engineering Agents and Verifiers with SWE-Gym

Pan et al., 2025. Full paper reviewed for the relevant evidence in
Sections 3–5, especially Figure 3 and verifier ablations. The confidence rating applies to the cited result and method
in the paper's setting. The proposed transfer to Inkling requires local
testing. [Primary source](https://arxiv.org/abs/2412.21139)

## Evidence and application to Inkling

SWE-Gym provides executable repository environments and trajectories with outcomes. Its learned verifier ranks candidate trajectories, while an oracle metric measures success when any candidate works. The gap measures imperfect selection. Fine-tuning predominantly on successful trajectories has different failure coverage from learning a verifier. Train with paired correct, wrong and superseded decisions linked to executable evidence, and report oracle and selected success separately.

## Discriminating experiment

Match candidate count and tool budget for stock and adapter. Keep train and sealed evaluation repositories and near-duplicate issue/test families disjoint.

## Related evidence

[REF-205](REF-205-debug-gym.md) · [REF-204](REF-204-exedec.md) · [REF-212](REF-212-experience-replay.md)

[Inkling synthesis](../reports/inkling-adapter-reasoning/SYNTHESIS.md) ·
[Acquisition record](../reports/inkling-adapter-reasoning/acquisition.json)
