# Inkling transient working memory

## Behavior

Inkling can ask a question over the evidence assembled for its current task.
The tool returns a typed path with source references, an ambiguity, or the
first step for which it lacks evidence. When a trusted receipt supersedes an
edge, the next query sees the new revision. Closing or expiring a task drops
its evidence. Concurrent tasks have independent state, even when they refer
to the same entities.

## Runtime contract

The task host owns one in-process `TaskMemory` object per task. It supplies
structured edges with a stable evidence ID, source, relation, target, and
source reference. It replaces the current snapshot atomically using an
expected revision. Revisions start at zero and advance once per replacement.
The host supplies trusted receipts and maps textual display names to stable
entity identifiers. A model-supplied claim requires host verification before
it can become an edge.

The model sees one native chat tool, `lookup_working_memory`. It supplies a
starting entity identifier and an ordered list of relation identifiers. The
dispatcher binds the call to the task instance. A result identifies its
revision and, on success, includes the endpoint and each supporting edge.
Multiple complete paths yield `ambiguous`, even when they converge on the
same endpoint. A path with no completing branch yields `missing` with its
one-based blocked step. Exact-depth traversal permits cycles. `closed` and
`invalid_request` are explicit tool outcomes.

`complete_turn` runs the native chat call and its tool continuation. It
checks the revision of every tool result before returning an answer and
discards a superseded turn. `ChatTurn.current_evidence` checks the original
task again and supplies typed receipts, including when the model produces an
empty explanation. An action that commits against a dependency must also honor its
resource's own revision or transaction guard. The host scopes the transcript
to the same task and drops its tool messages on task teardown. Ordinary
conversation storage follows its own policy.

Defaults allow 128 edges, 12 requested steps, and a fixed 15-minute task
lifetime. Host code can pick a shorter lifetime. Each step keeps at most
two distinct evidence paths to each reachable entity, enough to distinguish
a unique path from multiple paths without enumerating the combinations.

## Role of the learned adapter

Structured receipts already identify the edges, and exact traversal gives
the tool independently checkable behavior. The implementation also exposes
the original learned relation module through a read-only native callback.
It proposes edges with source ranges, a hop budget, and a trajectory from
frozen pre-coda states. The proposal path uses the checkpoint's qualified
26-letter prompt grammar and returns without a residual write. A trusted
source verifies a proposal before it enters working memory. Broader prompt
reading requires its own tests for unseen wording, conflicting evidence and
abstention. The tool result flows in an ordinary model tool message and stays
available to the host as a typed receipt. Inkling composes the reply.

## Qualification

- Run deterministic tests for ordered traversal, missing links, conflicting
  paths, cycles, corrections, a stale revision, concurrent writers, task
  isolation, resource bounds, expiry and close.
- Use the same stock Inkling checkpoint and ordinary Ollama chat for both
  arms of a live comparison. Give each arm the same evidence and correction
  turns. The tool arm must issue a native call and ground the final endpoint
  and evidence IDs in its result. Keep the model's own answer and errors in
  the denominator.
- Exercise changed-edge pairs, a branch that fails to complete, genuinely
  ambiguous evidence, missing evidence, and an unrelated prompt. Track false
  calls, final answer correctness, cache-free graph time and whole chat turn
  wall time. Compare against ordinary chat on the same tasks. Report any
  accuracy or latency difference within the measured sample.
- Run the original frozen learned adapter in read-only mode on fresh
  aligned graphs and paired edge edits. Score the learned endpoint and every
  trajectory step before the verifier runs. Admit only complete proposals
  whose edges and query match the trusted fixture. Score both revisions of
  each edited pair independently.

## Integration boundary

`training_suite.working_memory` implements the task object, dispatcher, and
chat turn wrapper. `working_memory_bench.py` drives the ordinary chat loop.
`benchmarks/relations/working_memory_reader.py` exposes and tests the frozen
adapter in the separate native path. Callers can create a fresh task alongside
their existing agent lifecycle. Any write to a durable memory store uses a
separate application policy.

The measured tool path supports revisioned decisions. Consumers that require
machine-readable results use the verified receipt directly. An agent with an
already typed query can call `lookup` immediately. A conversational agent
that discovers the query through a model tool call adds the measured routing
and continuation time. Voice qualification requires its own latency gate.
