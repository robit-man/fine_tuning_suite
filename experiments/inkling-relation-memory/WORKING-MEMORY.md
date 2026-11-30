# Transient working memory

[Behavioral specification](../../.aiwg/architecture/inkling-transient-working-memory.md)

[Follow-up on medium-horizon software tasks](MEDIUM-HORIZON.md)

Inkling queries a task-local graph through `lookup_working_memory`. A graph
lookup returns an exact endpoint with supporting edges, a block, or an
ambiguity. The host loads trusted evidence, replaces it at a revision
boundary, and closes the graph at task teardown. `complete_turn` carries
the native assistant call and tool result through the ordinary chat API.
It yields `stale` and discards the turn if an evidence revision changes
before the final answer. A caller can repeat the turn with the new graph.

```python
from training_suite.working_memory import Edge, TaskMemory, complete_turn

memory = TaskMemory(ttl_seconds=300)
try:
    revision = memory.replace([
        Edge("e1", "camera", "feeds", "bridge", "probe/audio-visual-routing/19"),
        Edge("e2", "bridge", "requires", "encoder", "probe/process-inventory/41"),
    ], expected_revision=0)
    history = [{"role": "user", "content": "What does the bridge require downstream of the camera?"}]
    # chat.complete accepts the native messages and tool schemas.
    turn = complete_turn(chat.complete, history, memory)
    if turn.status == "complete":
        history.extend(turn.messages)
finally:
    memory.close()
```

Use `turn.current_evidence()` when consuming a verified path. It checks
the owning task's current revision. The host can use this typed receipt
when composing a decision, and use the model reply for explanation. The
receipt remains readable when the model produces an empty explanation.

## Reproduce

Run from the suite root with the already installed stock IQ3_XS model.

```sh
python -m unittest discover -s tests -p test_working_memory.py -v
python experiments/inkling-relation-memory/working_memory_bench.py "$RUN/native.jsonl"
python experiments/inkling-relation-memory/working_memory_bench.py \
  "$RUN/revision-race.json" --tokens 256 --race-only
```

The bench alternates stock-first and tool-first cases, preserves both
correction turns, and scores exact structured answers and native lookup
receipts independently. Its default Ollama endpoint is port 11434.

For the read-only learned proposer, use the existing native bridge and
the tokenizer and libraries from the [relation experiment](README.md).
Run the following through the host's scoped CUDA worker.

```sh
python experiments/inkling-relation-memory/benchmarks/relations/working_memory_reader.py \
  --library "$NATIVE_BRIDGE" --gguf "$IQ3_GGUF" --cpu "$CPU_BACKEND" --cuda "$CUDA_BACKEND" \
  --tokenizer "$TOKENIZER_JSON" \
  --weights experiments/inkling-relation-memory/weights/inkling-relation-memory.safetensors \
  --output "$RUN/learned-reader.jsonl" --ready "$RUN/reader-ready"
```

## Read-only learned adapter

The original checkpoint proposed endpoints and complete trajectories correctly
on 70/70 fresh aligned graph prompts. Both versions of all 24 single-edge
edit pairs were correct. The independent fixture verifier admitted 68/70
proposals on each of two runs. Two had an incorrect edge elsewhere in the
graph even though their requested path was correct. Median proposal time,
including native IQ3_XS prompt evaluation on one A100, was 136 and 243 ms
across the two runs. This measurement uses the checkpoint's original
26-letter input grammar.

## Native chat results

Both arms used stock `robit/inkling-2-mini:iq3-xs`, the same receipts and
corrections, and a 1,024-token cap per request. The tool arm could use a
second model request to compose its final answer.

| Measurement | Stock | With working memory |
| --- | ---: | ---: |
| Exact final JSON | 9/9 | 6/9 |
| Current, correct typed lookup receipts | — | 8/8 relation turns |
| Correct final JSON after an edge correction | 2/2 | 2/2 |
| Tool calls on an unrelated question | — | 0/1 |
| Median wall time for a complete turn | 18.7 s | 36.0 s |

The three tool-assisted replies that missed the JSON criterion correctly
stated the unique endpoint, the ambiguity, and the blocked second step in
plain language. This is a manual reading of those three replies. The typed
results contained the expected definitive status or path in all eight
relation turns. Median graph execution itself took 0.034 ms. Median time
from starting chat to the first valid lookup receipt was 13.8 s. The bulk of
the measured wait was model processing around the lookup.

In a separate native race test, the host advanced from revision 1 to 2
while the model was responding to the old tool result. The wrapper discarded
the answer and hid the stale receipt from the consumption interface. A fresh
lookup returned the corrected endpoint and edge IDs at revision 2. The final
model response stated the new endpoint in plain text.

The exploratory 256-token run had several budget-exhausted stock turns. A
schema-constrained pilot suppressed native tool calls on this runtime. The
matched results above use the longer cap and the standard chat parser. They
support a task-scoped evidence path and revision guard. Stock chat produced
more exact JSON at lower latency on this sample. [Measured receipts](evidence/working-memory/)
