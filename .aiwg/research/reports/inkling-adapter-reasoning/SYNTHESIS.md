# From relation lookup to evidence-guided reasoning

**Proposed direction.** Grow the adapter into a small recurrent module that
forms, tests, and revises working hypotheses. Keep Inkling's pretrained
three-pass backbone responsible for language understanding and generation.
Use a typed record for evidence and a learned latent state for choosing what
to inspect, predict, or revise. Start with interactive repository debugging
where a single test result should change the next action. Then test whether
the same update operation helps infer grid rules and interactive dynamics.
[Architecture](../../../architecture/inkling-evidence-state-adapter.md)

## What the local evidence establishes

The 88/88 single-token result allowed the adapter to read aligned fields.
The open-endpoint successor learned the fields from prompt activations,
followed three fixed relation types with deterministic traversal, and biased
the sampler toward a selected name. In ordinary chat it returned 12/36 exact
names compared with 0/36 with the adapter disabled. The one false activation
among 60 inputs without a unique endpoint was caused by a dropped branch.
In the later correction study it learned new wording with held-out gains after
restart, and familiar positive coverage fell from 19/30 to 17/30. The coding
smoke tied at 15/24 with complete adapter abstention. The ARC subset yielded
zero solves and the adapted Terminal-Bench smoke timed out. Each finding
concerns its measured path and budget. [Local trials and provenance](../../../../experiments/inkling-relation-memory/CHAT-RESULTS.md)

A new adapter has to solve three separately measurable problems.

| Problem | Direct check | What failure means |
| --- | --- | --- |
| Grounding | Read the relevant file, rule, entity, assertion, execution revision, or tool result and bind it to the right state | A better processor cannot recover evidence the reader discarded |
| Updating | Select a useful diagnostic and revise the supported hypothesis when its outcome changes | A good span probe can coexist with poor decisions |
| Readout | Change the actual free-generation answer, code, or proposed tool call and satisfy an independent verifier | The state may be available to a probe without influencing inference |

Inkling's publisher describes 24 physical layers, with the central 12 applied
three times and six final layers read out once. It reports improvements from
depth experiments on a separately trained variable-loop checkpoint. The local
fixed-depth adapter should keep this distinction and compare extra computation
inside a small trainable processor. Compare at equal network calls and at equal
wall or compute budgets. [Publisher architecture](https://thinkingmachines.ai/news/inkling-2-mini/#looping-design) · [TRM finding](../../findings/REF-215-tiny-recursive-model.md)

## Learn a transition that transfers

CLRS makes intermediate execution state observable and tests larger inputs.
Its labels are provided by the benchmark. Discrete neural algorithmic
reasoning demonstrates how separating learned state from exact pointers and
scalars can aid extrapolation when the supplied operation and graph are right.
In Inkling, learn which record to update and how to propagate support.
Keep file revision, test identity, symbol location, shape, and exact scalar
values in the underlying task record. Exercise the processor on its own
imperfect predictions during training and measure recovery from them.
[CLRS](../../findings/REF-201-clrs.md) · [Discrete reasoning](../../findings/REF-202-discrete-reasoning.md)

ExeDec predicts intermediate program outcomes and executes candidate
subprograms against the examples. For repository work, train comparable
subgoals such as reproducing an observed failure, eliminating a competing
cause, or showing that a patch satisfies a named requirement. Train the
processor on intervals whose outcomes can be checked. Multiple valid
diagnostics and repair paths should receive credit. Leave final-only
supervision and an equal-compute direct generator in the experiment.
[ExeDec](../../findings/REF-204-exedec.md) · [SWE-Gym](../../findings/REF-206-swe-gym.md)

## Make tool observations change the plan

debug-gym demonstrates tools as deliberate sources of information in a
partially observed repository. Its improvements vary with task and model.
CausalPrism separately finds low belief-updating accuracy even among models
that trace a specified intervention well. A useful task state therefore
needs an explicit difference between a hypothesis, a predicted observation,
and recorded execution evidence. A candidate diagnostic is useful when
plausible hypotheses predict meaningfully different outcomes and the
difference would alter the next choice. A contradictory outcome should
change belief on its referenced hypothesis. An irrelevant one should leave
the unrelated state stable. [debug-gym](../../findings/REF-205-debug-gym.md) · [CausalPrism](../../findings/REF-213-causalprism.md)

SWE-Gym's oracle-versus-learned-ranking comparison suggests a practical
diagnostic. Report whether any proposal was correct separately from whether
the adapter chose it. Verifiers can provide ranking supervision from
executable traces. A verifier's optimism about a patch has lower authority
than a genuine held-out execution outcome. In the first experiment use
curated benign repositories with normal unit tests and pair them with
matched observations. [SWE-Gym](../../findings/REF-206-swe-gym.md)

## Two ways to form an abstract rule

For a static ARC task, convert grids into object, mask, coordinate, color,
adjacency and shape evidence. Propose a short set of executable rules.
Check each against the visible examples and retain distinct surviving
output predictions. A direct grid generator is a useful comparison and
second proposal source. Li and colleagues find that induction and direct
prediction solve different categories. When two rules fit every example
but imply different test outputs, that ambiguity remains part of the task.
A two-attempt report should only allocate attempts under the official
protocol. [Induction and transduction](../../findings/REF-207-induction-transduction.md) · [ARC Prize policy](https://arcprize.org/policy)

Latent Program Networks motivate refining a small per-task latent so it
explains demonstration pairs. Akyürek and colleagues show a second route
using temporary LoRA and augmented leave-one-out tasks. Both improve
some results by spending additional computation, and both depend on how
models were taught related tasks. Compare symbolic proposals, direct grid
prediction, latent refinement and task-local LoRA at explicit budgets.
The last test output is held by the verifier. [Latent programs](../../findings/REF-208-latent-program-networks.md) · [Test-time training](../../findings/REF-209-arc-test-time-training.md)

Interactive ARC-AGI-3 tests a different problem. The module must learn
dynamics from actions and observations, explore to distinguish rules,
then execute an efficient plan. The tool-result loop is the nearer
analogue. Track an action hypothesis separately from the inferred goal,
and use the official human-normalized scoring only for the official
environment/harness. [ARC-AGI-3 report](../../findings/REF-214-arc-agi-3.md)

## H-JEPA connection

V-JEPA 2 provides evidence for predicting future representations
conditioned on actions in visual environments. H-JEPA extends that idea so
higher levels predict at coarser strides and suggest subgoals to lower
levels. Its reported benefit depends in part on meaningful differences in
timescale. For Inkling, a fast state would track line/test observations
and candidate patch consequences. A slower state would track subgoal
progress and constraints that survive successive actions. After the
flat predictor works, compare a two-level predictor with the same
total capacity and action budget. [V-JEPA 2](../../findings/REF-211-v-jepa-2.md) · [H-JEPA](../../findings/REF-216-h-jepa.md)

Cross-domain alignment is a separate hypothesis. Equivalent observations
from a test transcript, a structured result, and a short human description
can be paired and tested for similar *action consequences*. Exact version,
origin and identity stay in the typed records. Use same-looking but
opposite-outcome pairs to check that a shared representation retains the
difference that matters. If a common processor works across code and grid
evidence, test whether it learned shared update operations with held-out
domains and state interventions. Visual JEPA evidence alone speaks to
visual dynamics. [H-JEPA findings and limits](../../findings/REF-216-h-jepa.md) · [Causal readout controls](../../findings/REF-218-causal-probing-reliability.md)

## Put a learned state back into generation

ReFT offers a frozen-backbone comparison using low-rank interventions at
selected hidden states. For Inkling, first check whether a relevant slot is
actually readable at the current pre-coda boundary. Then train a bounded
state-conditioned residual on normal continuations with the name-copy
prior set to zero. For tool decisions use exactly the same tool schemas
and normal response parser as stock. Compare the latent intervention,
text rendering of the same evidence, same-data LoRA, and an adapter with
shuffled state. If text injection is equally effective, the representation
work has not yet earned its integration cost. [ReFT](../../findings/REF-217-reft.md)

RAVEL supplies a precedent for swapping one represented fact or attribute
and measuring what changes and what stays stable. Add the stronger
completeness/selectivity checks from causal-probing reliability work.
One example is to substitute a verified diagnostic outcome whose cause is
known to differ. The next tool proposal should change while an unaffected
user constraint and the repository revision stay grounded. A probe that
merely classifies the right cause leaves this claim open. [RAVEL](../../findings/REF-203-ravel.md) · [Causal probing reliability](../../findings/REF-218-causal-probing-reliability.md)

## Make learning survive a process restart

During an episode the state evolves as new results arrive. An optional
task-local latent or LoRA can learn from the episode's demonstrations and
expire with it. Durable adaptation is a separate checked publication of
reader, updater, or writer weights. Keep verified trajectories and
counterfactual tests in a bounded replay store. Measure retention over
repeated updates, and test on fresh tasks and restart. Include a
retrieval-only arm to establish whether the new gains survive without
the exact correction record available at inference. [Test-time training](../../findings/REF-209-arc-test-time-training.md) · [Experience replay](../../findings/REF-212-experience-replay.md)

DreamCoder proposes reusable programs and samples tasks from learned
libraries during consolidation. The corresponding experimental structure
here is to recombine verified operations into fresh testable episodes and
check the generated outcomes with an independent executor. Retain
provenance for observed and generated experiences, and evaluate whether
adding generated replay improves retention and transfer. The mechanism
depends on executable verification in the chosen domain. [DreamCoder](../../findings/REF-210-dreamcoder.md)
