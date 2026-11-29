# Inkling evidence-state adapter experiment specification

[Architecture](../architecture/inkling-evidence-state-adapter.md) ·
[Research](../research/reports/inkling-adapter-reasoning/README.md) ·
[Existing benchmark receipts](../../experiments/inkling-relation-memory/BENCHMARKS.md)

## 1. First experiment on changing evidence and actions

Use benign executable repository tasks with an ordinary issue description,
real files, test tools and a sealed final verifier. For each family,
construct two revisions with the same reported symptom and two plausible
causes. A diagnostic should return distinct real outcomes that identify
different useful next steps. Create examples where the same-looking
output is stale or irrelevant, and examples where the available evidence
still supports more than one action. Hold the issue wording constant
within each pair. Ensure the same valid action and final fix criteria are
available to all arms, with multiple successful routes credited.

For example, the second request could see stale settings. One revision
has a cache invalidation error while the other serializes the correct
object with an obsolete field name. A current round-trip test result
should shift the next inspection or patch toward the appropriate code.
A prior-revision log with the same words should leave current uncertainty
intact. Use genuine execution of each revision to generate its
observation. Keep counterfactual scores separate from natural tool
rollouts. Score the ordinary emitted action and verify the final patch
against sealed tests and the user's constraints.

Episode subsets exercise these events:

| Event | Required decision |
| --- | --- |
| Initial ambiguity | Propose a discriminating diagnostic, select another verifiably productive action, or ask a relevant clarification |
| Informative result | Update support on the affected hypothesis and change the next action when the matched evidence switches |
| Irrelevant, duplicated or stale result | Preserve current support within tolerance, with no duplicate update |
| Multiple explanations remain | Maintain uncertainty or propose the next useful test |
| Confirmed cause and patch | Use the code path supported by evidence and pass the independent tests |
| Ordinary coding or chat turn without useful adapter state | Retain stock-level outcomes and avoid unjustified interventions |

Start with a pilot on isolated small repositories and synthetic generated
families. Include provenance-labelled human-authored tasks and larger
repositories in the held-out test. Lock a normal prompt template and split
by repository ancestry, bug family, generator lineage and operation
composition before training. Include held-out mappings between symptoms
and causes, test argument styles, question positions, output formats
and revision changes. Seen-family/new-seed results get a separate row.
Verifier tests, expected actions and latent supervision are withheld
from the inference request. Sanitize tool output to avoid exposing
private environment data to recorded public receipts.

## 2. Freeze the comparison before running it

All primary coding arms receive identical model and quantization digests,
tool schemas, source visibility, context and tool limits, reasoning mode,
sampling seeds, and test environment. Pair each issue and observation
across arms. Use stock on the same XR build with adapter disabled, and
check upstream parity on a smaller no-op set. Run fixed model/tool-call
budgets and matched wall or compute budgets as separate comparisons.
Record first decision latency, total solve time, generated tokens, tool
actions, memory and errors. Count crashes, invalid proposals and
timeouts in the total. Resource failures also get an explicit category.

| Arm | Question answered |
| --- | --- |
| Stock and stock with the existing relation adapter | What does the present system solve with the same interface and budget? |
| Scaffold-only and structured text evidence to stock | Does the new module improve on orchestration or on direct context injection with equivalent evidence? |
| Parser plus heuristic updater | Does learned state help beyond a strong deterministic comparator? |
| Same-data LoRA at matched trainable capacity | Does the architecture improve on a standard training change? |
| Full adapter, answer-only trained, and trace-trained without on-policy rollouts | What does each source of state supervision and recovery training contribute? |
| Full adapter with action conditioning removed | Does forecasting diagnostic outcomes improve actual action choices? |
| Writer with no state, zero state or shuffled state, at equivalent intervention norms where appropriate | Does the specific learned state cause the output gain? |
| Oracle reader, oracle transition and text readout of that oracle state | Where does the performance ceiling arise? |

Also compare a targeted state swap with an unrelated-slot swap at matched
norm. Measure the effect on the next action and on an untouched user
constraint and entity. Keep output vocabulary unrestricted. Use task
executors or deterministic decision rubrics where possible. If a diagnosis
has several acceptable next actions, score by the predeclared rubric and
publish class-level counts.

## 3. Measurements and initial decision rule

- Reader coverage, precision and record binding by evidence type,
  including revision and source identity. Score abstention separately.
- Correct, calibrated update under informative, irrelevant and
  contradictory evidence. Report accuracy where both sides of a
  counterfactual pair are correct and the required decision flips.
- Free-generation correct next decision and schema validity. Report
  whether the action generator proposed any acceptable candidate and
  whether the ranking selected one.
- Independent patch verification, regression tests, and satisfaction of
  user constraints, paired against the best same-budget comparator.
- Whole-suite results including inactive routes, plus conditional routed
  accuracy, activation rate, unwanted interventions, p50/p95 latency,
  context costs, and GPU/host peak memory. Report uncertainty by
  repository family or generator lineage using confidence intervals
  clustered by repository or generator family.

Start with 24 paired cases for instrumentation. For initial decisions
target at least 120 held-out pairs across at least 12 independent
families, plus 120 negative or neutral turns. Check power after the
instrumentation pilot and freeze the independent test list before
qualification. Proposed advancement criteria are a positive paired
effect on next-action accuracy and final verified solves versus the best
matched comparator, with at least a 10-percentage-point paired solve-rate
gain targeted and a 95% clustered interval excluding zero. Negatives
should show no reproducible increase in unwanted interventions or
constraint violations. Use predeclared noninferiority margins and add
negative cases if precision is insufficient. Log all arms, including
downgrades. A reader-only improvement can advance reader training
without claiming a complete adapter gain.

## 4. Abstraction and standard benchmarks

For static ARC, train structure extraction and candidate verification on
public training examples and generated transformation families. Hold
out families, compositions, sizes and modalities of description.
Compare DSL program induction, direct grid prediction, and a combined
candidate set with task-local latent refinement. If testing ephemeral
LoRA, charge its per-task time and memory against the same budget and
discard it at episode end. Fit against visible train demonstrations.
Lock the final predictions before the verifier evaluates the withheld
output. Log alternative rules and distinguish failure to express a rule
from failure to choose it. For interactive ARC-AGI-3, compare next
observation prediction, discovery of environment dynamics, and action
cost using the official environment and scoring.

For coding and agents, keep the existing 24-case smoke and the relation
counterfactuals as regressions. After the interactive diagnosis result
passes, run stock and adapted on pinned snapshots of EvalPlus coding
tasks, a repository benchmark with executable checks, and Terminal-Bench.
Use official harnesses for reported standard scores. Disclose exact
versions, subsets, task counts, environment and tool budgets. Standard
benchmark results have their own tables. Where the requested official
test is unavailable, report only the identified public split or smoke.
[Previous benchmark conditions](../../experiments/inkling-relation-memory/BENCHMARKS.md) ·
[ARC protocol](https://arcprize.org/policy)

## 5. Continual learning and runtime

Run several correction batches with held-out novel wording, operation
composition, and repository families. After each batch score current
transfer, all prior retention partitions, and unrelated turns. Compare
episode-state-only, retrieval-only, direct verified updates, balanced
replay, and balanced replay with verified synthetic recombinations.
Control training examples and compute in replay comparisons. Use fresh
processes and empty correction retrieval for the durable-weight test.
Exercise snapshot rollback, interrupted update, and ABI mismatch.
Report the gain and forgetting curves alongside a no-update snapshot.

Check standalone/HF/native IQ3_XS equivalence on ordinary completions,
including model restart, concurrent episode isolation, context eviction,
revision changes, stale results, and streamed structured tool output.
Measure meaningful action latency and peak memory on the same model
placement with the adapter disabled, inactive, and actively updating.
Qualify on A100, then the Egg under ordinary load using its normal
runtime entry point. A static shadow trace can verify routing decisions.
Only a full rollout through the normal tool and reply path can qualify
the deployed behavior.

Store benchmark configurations, task IDs and split ancestry, digests,
event and tool receipts, machine-readable paired JSONL/CSV, and the
report with executable verifier versions. Keep prior results and the
distinction between stock, current adapter, proposed adapter, and oracle
arms visible to readers.
