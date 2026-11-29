# Matched stock and adapted Inkling benchmarks

The named endpoint reader now runs on the normal XR chat path. It applies to
requests with a unique, identifiable endpoint and leaves other prompts
to the backbone. The [first matched development runs](CHAT-RESULTS.md)
measure named answers, coding, public ARC grids, and terminal behavior.
The full matrix below can test broader gains as the learned route expands.

## Evaluation matrix

| Suite | Setup | Score |
| --- | --- | --- |
| [EvalPlus](https://github.com/evalplus/evalplus) | HumanEval+ and MBPP+ with sealed unit tests | pass@1, execution errors, time |
| [LiveCodeBench](https://github.com/LiveCodeBench/LiveCodeBench) | Assign a problem release window before inspecting outputs | pass@1, with code generation and repair shown separately |
| [Terminal-Bench 2.0](https://github.com/harbor-framework/terminal-bench-2) | Same Harbor container images, scaffold, tools, and limits across arms | Task success, retries, tool calls, wall time |
| [SWE-bench](https://www.swebench.com/) | Pinned repository tasks and official patch test harness | Resolved tasks and changed-file test outcomes |
| [ARC-AGI-2](https://github.com/arcprize/ARC-AGI-2) | Official public evaluation grids, with the same allowed submissions per puzzle | Exact grid accuracy and compute per solved task |
| [ARC-AGI-3](https://arcprize.org/media/ARC_AGI_3_Technical_Report.pdf) | Official interactive conditions, fixed exploration budget and matched observations | Official aggregate score and actions per solved level |
| [GPQA Diamond](https://github.com/idavidrein/gpqa) and [IFEval](https://huggingface.co/datasets/google/IFEval) | Exact answer extraction and deterministic instruction verifiers | Accuracy and strict prompt-level adherence |
| Relation transfer | Paraphrases, real held-out dependency graphs, missing links, named answers, unrelated requests | Coverage, conditional accuracy, overall accuracy, latency, negative activation rate |

## Comparison protocol

- Compare three-pass stock with the same checkpoint and quantization on XR,
  first with the adapter off, then with a frozen adapter snapshot, then with a
  snapshot promoted from verified feedback. Use a separate stock executable run
  to check runtime parity.
- Pin the model, tokenizer, template, adapter, benchmark revision, task seed,
  scaffold, tool schemas, context, decoding settings, execution image,
  token budget, and wall-time limit before scoring. Start every arm from the
  same workspace and state. Use a matched output budget and report a separate
  matched-compute comparison.
- Run an offline learning arm with a sealed evaluation set and disjoint feedback
  and promotion data. For interactive adaptation, keep weights request-local and
  reset between independent tasks. Use task-level documented observations as
  evidence in that arm. Score persistent updates across tasks in a separate
  learning experiment.
- Keep hidden tests, known answers, private ARC data, and failed held-out
  completions out of the training and checkpoint-promotion path. Record every
  timeout, crash, and abstention. Score all admitted benchmark tasks and
  distinguish official complete runs from development subsets.
- Report paired wins and losses, task-level confidence intervals, digest and
  generation settings, p50/p95 first-token and completion latency, generated
  and reasoning tokens, tool calls, peak memory, and adapter activation. Score
  errors and abstentions in the overall denominator. Include public
  reproducibility commands and the rules for any verified evaluation claims.
  [ARC Prize evaluation policy](https://arcprize.org/policy)

Use the A100 for the full matrix. The Egg comparison adds a smaller pinned
subset with the same prompts and measures edge-device performance. Keep the
Orin subsets and their denominators explicit.

The [next experiment specification](../../.aiwg/testing/inkling-evidence-state-adapter.md)
defines paired evidence-update tasks and the conditions for subsequent
stock versus adapted comparisons on standard benchmarks.
