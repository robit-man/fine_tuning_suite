# Learned span discovery and durable correction updates

The initial experiment used ground-truth token positions at inference. The
reader here learns those positions from the frozen state after Inkling's third
core pass. A token-wise projection and a five-token depthwise convolution
predict source, destination, starting entity, and hop-count roles. Ground-truth
spans supervise training and score diagnostics. Inference receives the prompt
alone. The serial traversal and pre-coda write remain the original mechanism.
The value-read projections are recalibrated for the broader prompt distribution.

## First held-out tests

| IQ3_XS on A100 | Stock | Original value heads, oracle spans | Recalibrated heads, oracle spans | Learned spans |
| --- | ---: | ---: | ---: | ---: |
| Fresh graphs, familiar wording | 5/88 | 38/88 | 85/88 | 85/88 |
| Held-out wording | 5/88 | 36/88 | 70/88 | 5/88 |
| Held-out wording with more distractors, question last | 8/88 | 22/88 | 71/88 | 4/88 |

Training uses 576 graph prompts plus a separate 96-prompt development set.
Rows are shuffled and distractors are interleaved. Questions occur before and
after facts. All 88 familiar-wording test prompts had their fields identified
exactly. None of the 176 prompts in the two new-wording test sets did. The oracle
controls also establish a remaining value-projection gap on the unseen wording.

[Per-case data and summary](evidence/generalization/)

## Durable correction experiment

A separate process applied 96 verified examples covering the unfamiliar
wording. Each example uses generated relations and exact traversal as the
verifier. The update also rehearsed 48 examples drawn from the original training
split. It changed the reader and value projections while freezing the backbone
and coda write. A separate validation set determined promotion. The candidate
had to improve on new wording and stay within one answer of the parent on the
retention gate. The chosen candidate scored 32/32 on both gates, up from 3/32 on
the new wording.

Promotion uses a locked writer, content-addressed safetensors, a verified
manifest, and a synced atomic current-checkpoint pointer. A fresh process
reloaded the saved weights and evaluated fresh graphs whose outcomes never
participated in update or promotion.

| Test after reload | Initial adapter | Reloaded update |
| --- | ---: | ---: |
| A100 new wording | 3/72 | 71/72 |
| A100 familiar wording retention | 71/72 | 70/72 |
| Orin IQ3_XS new wording subset | 2/16 | 16/16 |
| Orin IQ3_XS familiar wording subset | 16/16 | 16/16 |

On the complete A100 set, the restored reader located every field exactly.
These are task-specific changes to saved adapter parameters. The correction
experiment uses trusted span supervision and can repeat from an existing
snapshot. Ordinary inference is read-only and user chat is outside the update
path. The learned evidence generalizes to fresh graphs within the updated
wording family. Further distribution shifts require separate evaluation.

The restored reader and memory have a combined file size of about 10.3 MiB.
Their exact identities and parent checkpoint digests are in the
[snapshot manifest](weights/plasticity/restored/snapshot.json).

## Named entities and typed branching

The experimental entity reader predicts span starts and ends for variable-length
names and typed relations. It assigns entities to slots by matching normalized
names inside the current request. It learns extraction and uses explicit set
traversal for branching. Its graph decision is written to the frozen Inkling coda
as an A/B classification. The training relation labels are requires, feeds, and
notifies. Tests include missing links and held-out orderings of those relation
types. Aliases and entity names can exceed one token. Normalized exact spelling
is needed to merge repeated names.

| Held-out set | Cases | Reader admitted | Correct relation decisions | Stock coda | Adapted coda, initial gain |
| --- | ---: | ---: | ---: | ---: | ---: |
| Fresh names under familiar wording | 32 | 18 | 18 | 16 | 9 |
| New type compositions under familiar wording | 32 | 18 | 18 | 16 | 8 |
| Longer 6–8-step queries | 48 | 30 | 26 | 24 | 15 |
| Unseen phrasing only | 32 | 0 | 0 | 16 | 0 |
| Both unseen phrasing and new type compositions | 48 | 0 | 0 | 24 | 0 |

The reader abstained on all 48 unrelated inputs in the named-slot test. Cases
with abstentions count against overall task accuracy. For the longer queries,
the graph decision was correct on 26 of the 30 admitted prompts while the
original binary coda readout reproduced only 19 of 30 graph decisions. This
isolates a second failure beyond span detection. A separate 24-case development sweep selected a 2× write gain. With the
extractor frozen, the coda then reproduced all 66 admitted graph decisions
on the three familiar-wording sets in the table. Correct answer counts rose
to 18/32, 18/32, and 26/48 respectively. The remaining errors were from
extraction, composition, or abstention. Selection of reachable named
slots is tracked in the per-case data. Emitting the selected name through the
autoregressive vocabulary head remains unqualified.

## Native XR

The original position-aligned checkpoint yielded 352/352 through Ollama XR.
The new native path uses a learned reader, the restored checkpoint pair, and a
head-score gate. It runs pre-coda inside the same managed native runner. It
matched the standalone answer on 144/144 IQ3_XS A100 requests, with 141 correct
and 49/49 layers on the GPU. It declined 48/48 unrelated requests with HTTP 400.
Median wall time was 291 ms for unfamiliar wording and 257 ms for retention.

The restored reader also ran on all 12 published base quantizations on A100.
Each variant used the same 24 relation cases and eight unrelated prompts. Ten
variants got 24/24, and IQ1-S and Q2-K-XL got 23/24. All requests offloaded 49/49
layers. All 96 unrelated calls were declined, with the same eight prompts
repeated by variant. Warm median relation latency ranged from 252 to 323 ms.
These small comparison sets cannot resolve near-tied quantization accuracy.

A separately built ARM64 XR ran the same snapshot on the Egg with CUDA SM87.
IQ3_XS matched the standalone answer on 32/32 and abstained on all 16 unrelated
inputs. Orin IQ4_XS answered 16/16 correctly and abstained on all eight unrelated
inputs. Both offloaded 49/49 layers. Warm median wall time across the two
positive groups was approximately 1.25–1.58 seconds. The ARM64 test used an
isolated temporary service.

[Quantization matrix](evidence/generalization/xr-a100-quant-matrix.json) ·
[XR fork and API](https://github.com/robit-man/ollama/blob/inkling-xr/docs/API.md)

## Reproduce

Build the native test library using the [native GGUF instructions](README.md).
Put the same IQ3_XS GGUF, pinned tokenizer, and CPU/CUDA backends on disk. Run with
a scoped GPU reservation on a broker-managed host. Example commands from this
experiment directory follow.

```bash
export PYTHONPATH="$PWD/benchmarks:$PWD/benchmarks/relations"
common=(--library "$NATIVE_LIB" --gguf "$GGUF" --cpu "$GGML_CPU" \
        --cuda "$GGML_CUDA" --tokenizer "$TOKENIZER")
weights=weights/inkling-relation-memory.safetensors

python benchmarks/relations/learned_reader.py "${common[@]}" \
    --weights "$weights" --output "$RUNS/learned-reader"
python benchmarks/relations/entity_slots.py "${common[@]}" \
    --weights "$weights" --span-reader "$RUNS/learned-reader/reader.safetensors" \
    --output "$RUNS/named-slots"
python benchmarks/relations/entity_slots.py "${common[@]}" \
    --weights "$weights" --reader "$RUNS/named-slots/entity-reader.safetensors" \
    --output "$RUNS/named-controls"
python benchmarks/relations/coda_gain.py "${common[@]}" \
    --weights "$weights" --reader "$RUNS/named-slots/entity-reader.safetensors" \
    --output "$RUNS/coda-gain"

update=(--reader "$RUNS/learned-reader/reader.safetensors" \
        --memory "$RUNS/learned-reader/adapted-memory.safetensors" \
        --output "$RUNS/plasticity")
python benchmarks/relations/plasticity.py adapt "${common[@]}" "${update[@]}"
python benchmarks/relations/plasticity.py evaluate "${common[@]}" "${update[@]}"
```

After starting a new XR process with the matching memory and reader snapshot,
compare through its real API. The same command accepts `--model` to select
another locally available quantization and `--limit` for device subsets.

```bash
python benchmarks/relations/xr_span_eval.py --url http://127.0.0.1:11479 \
    --standalone "$RUNS/plasticity/restarted-trials.jsonl" \
    --output "$RUNS/xr-iq3-trials.jsonl"
```

## General capability qualification

The validated native route runs a one-token relation task. Named spans still
need better coverage across vocabulary and sentence structures, calibrated
route selection, longer free generation, and an autoregressive readout for
arbitrary names. A continuous learning deployment also needs verified
correction intake from real tasks, retention across repeated updates, and
promotion against executable outcome tests.

The [matched benchmark matrix](BENCHMARKS.md) specifies the stock comparison
for real coding tasks, terminal agents, ARC-AGI, and general reasoning when
the adapter is active on the normal generation path.
