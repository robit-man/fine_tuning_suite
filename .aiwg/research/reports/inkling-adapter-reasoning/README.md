# Inkling adapter reasoning research

Research inducted on 2026-11-29 for the frozen three-pass Inkling 2 Mini adapter.
The work asks how the model can derive a task state from ordinary input, revise
it using new evidence, and act on it through normal generation.

- [Research synthesis](SYNTHESIS.md) connects measured failure modes to mechanisms
  from neural algorithmic reasoning, execution-guided synthesis, causal probing,
  latent planning, and continual learning.
- [Proposed architecture](../../../architecture/inkling-evidence-state-adapter.md)
  specifies the state, updater, readout, runtime integration, and promotion path.
- [Experiment specification](../../../testing/inkling-evidence-state-adapter.md)
  defines data splits, matched controls, and diagnostic and end-to-end outcomes.
- [Source index](sources.json) resolves the 18 paper identifiers to full-text
  findings and related sources. [Acquisition record](acquisition.json)
  records the exact PDF digest and extracted-text size for each entry.
- [Measured local baseline](../../../../experiments/inkling-relation-memory/CHAT-RESULTS.md)
  records the native adapter and benchmark smoke results that motivated this study.

| Topic | Findings |
| --- | --- |
| Small explicit execution state and supervision | [CLRS](../../findings/REF-201-clrs.md) · [Discrete reasoning](../../findings/REF-202-discrete-reasoning.md) · [ExeDec](../../findings/REF-204-exedec.md) · [TRM](../../findings/REF-215-tiny-recursive-model.md) |
| Coding, evidence and diagnosis | [debug-gym](../../findings/REF-205-debug-gym.md) · [SWE-Gym](../../findings/REF-206-swe-gym.md) · [CausalPrism](../../findings/REF-213-causalprism.md) |
| Static and interactive abstraction | [Induction and transduction](../../findings/REF-207-induction-transduction.md) · [Latent programs](../../findings/REF-208-latent-program-networks.md) · [Test-time training](../../findings/REF-209-arc-test-time-training.md) · [ARC-AGI-3](../../findings/REF-214-arc-agi-3.md) |
| Action prediction and continual learning | [DreamCoder](../../findings/REF-210-dreamcoder.md) · [V-JEPA 2](../../findings/REF-211-v-jepa-2.md) · [Replay](../../findings/REF-212-experience-replay.md) · [H-JEPA](../../findings/REF-216-h-jepa.md) |
| Causal readout and interference | [RAVEL](../../findings/REF-203-ravel.md) · [ReFT](../../findings/REF-217-reft.md) · [Causal probing reliability](../../findings/REF-218-causal-probing-reliability.md) |

The local corpus keeps PDFs and extracted text under
`.aiwg/research/sources/inkling-adapter-reasoning/`. The repository carries
the findings, provenance, design, and experiment specification.
