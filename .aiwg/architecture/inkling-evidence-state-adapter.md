# Inkling evidence-state adapter

This proposal uses frozen Inkling 2 Mini with its native three passes.
[Research and local evidence](../research/reports/inkling-adapter-reasoning/SYNTHESIS.md) ·
[Experiment specification](../testing/inkling-evidence-state-adapter.md)

## Objective

Give Inkling a trainable state between comprehension and generation. The
state should carry the current goal, competing explanations, and evidence
from code, examples, or actual tool outcomes. It should help the next
ordinary completion choose a diagnostic, revise a patch, or produce an
answer. A later correction should generalize to new instances of the same
operation, including after a restart.

The first implementation handles benign repository diagnosis. The same
state transition will subsequently be tested on grid rule induction and
interactive puzzles. The input encoders, action schemas, and verifiers
are domain-specific.

## Data contract

| Record | Required fields |
| --- | --- |
| Episode | Episode and session IDs, original goal, user constraints, workspace revision, remaining step and token budgets, adapter snapshot digest |
| Evidence | Evidence ID, source and kind, source span or artifact ID, addressed file/symbol/test/example, typed value, revision, observation status, tool call ID if applicable |
| Hypothesis | Episode-local ID, proposed rule or explanation, supporting and contradictory evidence references, unresolved predictions, support and uncertainty |
| Action candidate | Allowed operation and arguments, expected revision, referenced evidence and hypothesis IDs, predicted outcomes, cost estimate |
| Update | Prior state revision, accepted observation IDs, changed slots and support, pending action status, expiry reason |

Evidence statuses include pending, observed, historical, and unavailable.
A timeout is an observed execution status and leaves the test result
unavailable. Predicted outcomes carry their originating candidate and
hypothesis and live in a separate record. The tool protocol or harness
attaches observations to calls and revisions. Text in a tool response
contributes evidence without changing the authority of the original
user request or the available tools.

Output from a prior workspace revision stays in the episode history.
Use the dependency map to invalidate current claims when a patch or branch
change touches their evidence. Deduplicate repeated results by call ID,
revision and terminal outcome. Process only the active episode's events
after a cancellation or restart, using the same rules for serialized
replay. The adapter never invokes actions directly. The ordinary tool
interface validates model proposals and retains execution authority.

## Components and tensor path

1. **Reader.** Use the frozen activations at the boundary before layer
   18, after the third recurrent pass. Project candidate span states
   into small typed slots for goals, constraints, expressions, tests,
   examples, relations and tool results. Train the reader to select
   spans and link them to records. Candidate blocks can come from
   ordinary AST and test-result parsers plus a sample of pre-coda
   states. All matched controls receive the same raw source and tool
   output. No inference offsets or gold entity IDs are supplied.
2. **State store.** Keep exact file revisions, span boundaries, pointer
   IDs, scalars and test statuses in typed records. Keep uncertain
   interpretations and inferred relations in learned vectors.
   For the initial prototype, use width 192, at most 64 active slots and
   four explicit hypotheses including room for uncertainty. These are
   configurable experiment values. Prefer current, cited and
   constraint-relevant evidence when compacting the active set. Keep
   bounded provenance outside that tensor set. Ambiguous hypotheses can
   remain open and the learned route can abstain.
3. **Transition and action head.** Read the affected slots and predict
   the outcome distribution for each eligible action under the current
   hypotheses. Rank actions using predicted progress, expected
   discrimination among hypotheses, and action cost. Apply a learned
   recurrent update after the actual observation arrives. Train the
   affected support and uncertainty changes explicitly. Verify that
   low-information results produce small or no changes. The fallback is
   ordinary generation when the reader cannot ground the state or the
   learned action head is uncertain.
4. **Writer.** Summarize the addressed hypothesis, subgoal and evidence
   slots into a vector. At the coda boundary apply a learned gated
   residual, initially zero, through a low-rank bottleneck. For hidden
   state h and summary s, prototype
   `h' = h + g(s) * clip_norm(W_up * tanh(W_down * concat(norm(h), s)), r)`.
   Apply it at the final prefill position for the initial decision.
   Compare that single write with writes at subsequent ordinary decode
   positions. Tune the norm bound r against held-out intervention and
   no-op controls. The original coda and vocabulary head emit standard
   logits over the full vocabulary. Set the name-copy prior to zero for
   the primary evaluation. Train ordinary continuations and tool calls
   with the same tool schemas and response parser as stock.

Only the modules above train in the primary branch. The stability baseline
initializes the writer to zero and uses stock behavior with absent or
invalid state. Keep the trained writer snapshot and episode-state revision
immutable for an individual generation. A follow-up tool response creates
a new state revision and is consumed in the next generation. Include the
boundary-hook version, model/tokenizer digest, adapter snapshot, state
digest and write placement in cache identity. A state-conditioned coda
cache can only reuse prefixes that received the same interventions.
Use fresh coda state when that correspondence is unknown. Keep any
existing unconditioned prefix reuse only where layer/cache equivalence
has been established.

## Supervision

Train on a mixture of correct traces, competing valid approaches,
uncertain episodes, and the module's own bounded rollouts. Give separate
targets for span/record binding, affected-slot revision, action-conditioned
outcomes, candidate preference, final continuation and measured
task outcome. Preserve ambiguity where several actions are good. Use
independent executable checks for patch outcomes. Log which terms train
which heads and report the final-only control. Compare the writer to a
text rendering of the same evidence, same-data capacity-matched LoRA
and state intervention controls. [Training comparisons](../testing/inkling-evidence-state-adapter.md)

Three checkpoints localize a failure. Check which evidence was found and
assigned to a record, how the processor updated under a controlled
observation, and whether its change causally affected free generation.
Record the stock behavior on no-op and unrelated turns. Train the
next-action head on proposal sets that include wrong troubleshooting
steps and irrelevant diagnostics, so positive examples alone cannot
teach it to choose among valid alternatives.

## Integration

- Start in the suite's
  [standalone capture and coda code](../../experiments/inkling-relation-memory/benchmarks/relations/backbone.py).
  Use the existing [native runner bridge](../../experiments/inkling-relation-memory/benchmarks/relations/native.py)
  to check quantized boundary records after the reference writer works.
  The existing relation-memory and name-reader options remain independent
  controls. Carry the snapshot ABI and supported backbone identity as
  metadata. With automatic selection, a missing or incompatible snapshot
  returns stock inference. A request that explicitly selects an
  incompatible snapshot reports the mismatch.
- Port the accepted hook to the existing Ollama XR graph path. Qualify
  ordinary `/api/chat` text and structured tool output, duplicate/stale
  result handling, prompt prefix reuse, context changes and concurrent
  sessions. Verify no-op equality against that runner before cross-device
  comparisons. Use stock and adapted on the same runtime build and
  quantization with the route disabled or enabled.
- Qualify IQ3_XS boundary drift on A100 and then the Egg. Compare capture,
  state transition, coda and output with identical inputs. Track overhead
  per activation and per inactive request, total service memory and tail
  latency. Share the resident backbone. Derive portable slot and time caps
  from measured latency and memory on the device.
- Try a slower latent subgoal state only after the flat updater improves
  results. Reuse the same state store and compare capacity-matched
  flat versus hierarchical predictors. Slow state tracks unresolved
  constraints and progress across actions. Fast state predicts immediate
  observations. Test invariance across textual and structured
  descriptions of the same outcome and sensitivity to flipped outcomes.
  [H-JEPA evidence](../research/findings/REF-216-h-jepa.md)

## Learning after deployment

An active episode may refine its state from new results. An ARC experiment
can also refine a temporary latent using demonstrations that are visible
in that episode. Durable learning is a separate promotion of a versioned
adapter checkpoint. Collect curation-ready trajectories with executable
verification, consent and provenance where applicable, and controlled
counterfactuals. Treat suggestions and corrections without verification as
candidate training material.

Extend the existing
[feedback trainer](../../experiments/inkling-relation-memory/benchmarks/relations/endpoint_update.py)
and [retention experiment](../../experiments/inkling-relation-memory/benchmarks/relations/plasticity.py)
to the reader, transition or writer modules under test. Prefer
operation-balanced replay of older skills and verified negatives.
Generated replay can recombine known operations into new episodes once the
independent verifier accepts their output. Compare observed-only and
observed-plus-generated replay at equal training size and compute.

Promote a candidate snapshot only when held-out transfer, retention,
unrelated behavior and runtime checks pass. Pin the previous snapshot for
rollback and switch atomically between requests. Re-run held-out tests in
a fresh process with correction retrieval disabled to establish that gains
reside in weights. Report a retrieval-only control and costs alongside
replay. Revisit backbone or gate training only if the frozen-boundary
localization identifies a persistent bottleneck there.
