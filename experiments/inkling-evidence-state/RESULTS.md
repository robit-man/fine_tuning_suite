# Evidence and skill pilot results

The pilot used frozen three-pass Inkling 2 Mini IQ3_XS on Basilisk. The
backbone blob SHA-256 was
`95cd9a6ced624e157246447ed905858106515f94051ca0c78d539ebcbad4723b`.
The pre-coda capture used the native XR bridge and the tokenizer from
the original checkpoint revision `c9d028302cd0f035fdf8e7e91f089a4ce94d2195`.
The code and reproduction commands are in the [pilot README](README.md).
The experiments use small development subsets and do not change a
production model, voice path, or service configuration.

## Learned evidence updates

Training used 336 episodes across six operation families. The development
set used 56 episodes across two other families to choose checkpoints and
abstention thresholds. The original test used 112 episodes from four new
families. Every supported pair had the same symptom and opposing
execution evidence. Later revision-audit cases came from six additional
families and a new receipt format. The audit reports all evaluated cases.

| Original held-out diagnosis | Cases with support, correct / 96 | Both members correct / 48 | Unwanted choices / 16 |
| --- | ---: | ---: | ---: |
| Last-token classifier | 36 | 0 | 2 |
| Recurrent, final-answer supervision | 68 | 21 | 1 |
| Recurrent, intermediate and final supervision | 72 | 27 | 11 |

The 177,543-parameter recurrent head was trained against decisions
and observation roles from the executable teacher. Trace supervision
gave a 4.2-point gain on supported decisions and more complete pairs.
It also substantially increased unwanted choices on incomplete current
evidence. Its intermediate-state accuracy was 300/432 and receipt-role
accuracy was 339/432. It did not pass the retention of abstention behavior.
The frozen A100 activation pass for the original test took 224 ms median
per prompt. This is a standalone prefill measurement.

| New-family revision audit | Cases with support, correct / 96 | Both members correct / 48 | Unwanted choices / 16 |
| --- | ---: | ---: | ---: |
| Original learned trace | 64 | 19 | 15 |
| Original trace with current-failure eligibility | 64 | 19 | 0 |
| Refit trace with current-only recurrence | 82 | 34 | 0 |
| Current-only trace with current-failure eligibility | 82 | 34 | 0 |
| Exact rule using typed receipts | 96 | 48 | 0 |

Revision is an execution-attached fact in the refit. Historical text
remains visible in the prompt. The recurrent module updates only when
the execution receipt belongs to the current revision. A separate gate
can require a failed assertion in that revision. Gating alone removed
the unwanted choices and preserved the 64 supported successes. Scoping the
recurrence improved supported decisions by 18.75 percentage points and
complete-pair accuracy by 31.25 points, on the same 112 audit prompts.
Where a structured receipt already names the component and contains an
exact assertion outcome, the exact rule fully solves this fixture.
The learned path needs evidence on inputs that require semantic binding
or resolution of genuinely competing explanations.

## Normal chat and tool-call repair

The API smoke used the existing scoped XR service, version 0.40.19-xr.
All arms used the same model and 480 tokens per call with low thinking.
The model chose a component with a structured inspection call and
received that file as a tool response. A separate process verified the
replacement against undisclosed test inputs. An inspection is an action
for this experiment, including when the correct disposition is to wait
for a current observation.

| Original cohort | First inspection correct / 8 | Verified repairs / 8 | Both repairs correct / 4 pairs | Inspections without current support / 2 |
| --- | ---: | ---: | ---: | ---: |
| Stock | 8 | 8 | 4 | 2 |
| Procedural coaching | 7 | 7 | 3 | 2 |
| Learned trace as an advisory note | 8 | 7 | 3 | 2 |
| Exact receipt as an advisory note | 8 | 7 | 3 | 2 |

The stock arm was already at the ceiling on those supported tasks.
The audit then exercised the first pair from each of six untouched
operation families, using the revision-scoped and assertion-gated head.

| Revision audit | First inspection correct / 12 | Verified repairs / 12 | Both repairs correct / 6 pairs | Inspections without current support / 2 |
| --- | ---: | ---: | ---: | ---: |
| Stock | 11 | 11 | 5 | 2 |
| Revision-scoped learned trace | 11 | 11 | 5 | 2 |
| Exact receipt | 11 | 11 | 5 | 2 |

The learned decision reached the ordinary model as a suggestion. This experiment
shows that even accurate state can fail to improve downstream repair, and
the model can still choose to act after the adapter abstains. Explicit
evidence prerequisites belong in the tool boundary for actions that
require them. An earlier public API smoke used explicit no thinking.
It frequently exhausted the token cap with empty visible output, so the
qualified comparison uses matched low thinking. The discarded smoke
receipts remain in the local run directory.

## Execution feedback on standard coding tasks

This used 12 EvalPlus tasks disjoint from the fixed-procedure comparison.
Every task shared an initial draft. Both revision arms received the same
544-token cap and low thinking. The feedback arm received the outcome
of executing examples present in the task statement. Hidden tests were
used exclusively to score the committed completions.

| EvalPlus both Base and Plus | Passes / 12 | Generation-length stops |
| --- | ---: | ---: |
| Initial draft | 10 | 1 |
| Always revise with no execution feedback | 3 | 9 |
| Always revise with visible execution feedback | 5 | 7 |
| Select a revision only after it fixes a visible failure | 10 | — |

The seven tasks with supported executable examples provided eight checks.
Every initial draft passed its visible checks. The selection rule kept
all initial drafts. This cohort measures the cost of unnecessary
rewriting and shows that the available visible cases were insufficient
to expose either hidden failure. It provides no estimate of how often a
revision can fix a demonstrated failure.

The two revision arms were comparable in model calls and token caps.
Actual token use and achieved coverage matter when comparing a practical
gated revision policy against a single generation. The pass counts above
are descriptive for this split.

## Fixed coding procedure on EvalPlus

The public Ollama endpoint ran 16 HumanEval+ and 16 MBPP+ tasks with
EvalPlus 0.3.1. The three arms each had one generation, a 640-token
limit, 8,192 context requested, low thinking, temperature zero and
seed 42. The same fixed study guide was used across both suites. The
generic control used a similarly sized coaching paragraph. Base and
Plus tests jointly determined whether each generated answer passed.

| One-call comparison | HumanEval+ / 16 | MBPP+ / 16 | All / 32 | Complete triplets / 30 |
| --- | ---: | ---: | ---: | ---: |
| Stock | 11 | 13 | 24 | 24 |
| Generic coaching | 13 | 14 | 27 | 25 |
| Contract and boundary-check procedure | 14 | 14 | 28 | 26 |

The full cohort improved by 12.5 percentage points versus stock. Two
stock requests failed at the infrastructure layer, one client timeout
and one broker capacity rejection. Excluding both entire triplets,
the gain was 6.7 points over stock and 3.3 points over generic coaching.
In the 30 complete comparisons the procedure fixed three tasks and
lost one versus stock. The paired exact two-sided test gave `p = 0.625`.
A complete warm retry ran all three arms on both infrastructure-affected
tasks. All six responses passed. Substituting those two matched triplets
for their original triplets gives 26/32 stock, 27/32 generic and 28/32 for
the procedure. This is a gain of 6.25 percentage points over stock and
one additional solve over the generic control. The primary records and
retry are preserved. The estimate remains uncertain.
Task IDs, decoding metadata, per-case outputs and accounting for
infrastructure errors are in [evidence](evidence/).

## Implications for the adapter

Trainable state is beneficial in the isolated diagnostic classification
test when its revision scope is known. The structured comparator establishes
what exact evidence already provides, and the end-to-end repair tests
establish that the learned state has yet to improve execution.
The next discrimination is on unstructured tool results from real
repository tasks with several plausible causes and a useful test that can
separate them. In that setting, compare the learned state with the same
evidence rendered as text, train a causal pre-coda readout only after the
prototype improves actual decisions, and score the final patch on sealed
tests. The present module and procedural guides remain experimental.

The run directory is
`/work/fine_tuning_suite/runs/inkling-evidence-pilot-20261129`.
The [local artifact digests](evidence/local-artifact-digests.txt)
identify the captures and weights. Benchmark receipts accompany this
report. The Python verification tests, Ruff and Python compile checks
passed.
