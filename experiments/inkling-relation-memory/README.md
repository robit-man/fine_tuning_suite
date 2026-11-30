# Inkling relation-memory experiment

[Transient working memory implementation and results](WORKING-MEMORY.md)

The experiment adds a small learned recurrent module at the boundary
between Inkling's third core pass and its six coda layers. PyTorch training
uses the original Thinking Machines checkpoint. The separate native
evaluate command reads the same boundary in a pinned XR-backed GGUF and
injects the learned residual before the real coda. Both paths use
Inkling's vocabulary projection for the single-token decision.

## Relation state

The input aligner selects token positions for source and destination
fields and for the query's starting entity and hop count. It supplies
positions to the module. The values come from Inkling's hidden states.
Parsed graph values are used to produce training labels and evaluate the
result. This is a structured-input experiment with a predefined lookup
prompt grammar.

Four small projections learn source addresses, destinations, the
initial entity state, and the hop budget. Attention over the learned
source slots gives a transition for each candidate entity. The current
entity distribution reads that learned relation memory and updates
itself while consuming the estimated hop budget. A learned projection
adds the final state at the answer position before the coda.

Serial execution applies the transition once per step. Pointer doubling
composes the learned transition in 2-, 4-, and 8-hop blocks, then applies
the blocks selected by the budget. Both paths use the same learned
parameters and one expensive Inkling prompt pass. The pointer-doubling
control isolates the execution schedule without changing the
relation extractor.

## Training and comparisons

- Stock three-pass Inkling and depth-matched stock controls at 2–5.
- Frozen Inkling with the relation module. Train with start, budget,
  edge and per-hop supervision. Gradually remove teacher forcing, then
  freeze the learned relation extractor and calibrate its coda write
  using the final answer loss.
- The same relation module trained only through the final answer.
- A same-data rank-12 LoRA on the coda's Q, K, V and output projections.
- Rank-12 adapters in each existing message gate's bottleneck. The
  adapter receives pass index, depth budget, relative progress and
  remaining depth. Stock weights stay frozen. Every sampled depth
  trains on the final answer produced by the normal readout.

The HF runtime pins Thinking Machines checkpoint revision
`c9d028302cd0f035fdf8e7e91f089a4ce94d2195` and Transformers revision
`539b6c4e16c3dc36a4cb26509269a22a96163029`. Transformers dequantizes the
original packed experts for BF16 computation. PyTorch and the existing
CUDA driver must match. Install a current SciPy alongside the pinned
Transformers environment.

```bash
export PYTHONPATH="$PWD/benchmarks:$PWD/benchmarks/relations"
python benchmarks/relations/train.py --checkpoint /path/to/pinned/Inkling-2-Mini \
    --output /path/to/relation-run --count 576 --batch-size 8 --epochs 3 \
    --arm stock --arm memory --arm final-only --arm lora \
    --holdouts 9131 12517 16979 --cuda-budget-mib 59500 \
    --write-lr 0.045 --write-init-rms 2.5
python benchmarks/relations/train.py --checkpoint /path/to/pinned/Inkling-2-Mini \
    --output /path/to/gate-run --count 576 --batch-size 8 --gate-batch-size 2 \
    --epochs 2 --arm gates --holdouts 9131 12517 16979 --cuda-budget-mib 59500
```

On a broker-managed CUDA host, run the training command within an exact
GPU reservation and leave headroom for the CUDA runtime. Prefer
`--smoke` for the first execution on a new stack. It requires matching
stock/replayed coda logits and a nonzero gradient through the memory
write. The full run saves split digests, per-case JSONL, summarized
per-hop results, training checkpoints, and reusable pre-coda caches.

## Native GGUF check

Compile the standalone library against the pinned backend used by XR.
Use the installed ARM64 CUDA libraries on the Egg. The native harness
uses one unpadded prompt microbatch. To prove that the callback reaches
the normal coda it checks baseline logits, a read-only tap, a zero
residual, and a nonzero residual before scoring. The model-loading log
gives actual GPU offload. Run each mode on the same GGUF.

```bash
export XR_LLAMA_SOURCE=/path/to/pinned/llama.cpp
export XR_LLAMA_LIB=/path/to/xr/lib/ollama
export PYTHONPATH="$PWD/benchmarks:$PWD/benchmarks/relations"
benchmarks/relations/build-native.sh "$PWD/native-relations.so"
python benchmarks/relations/native.py --library "$PWD/native-relations.so" \
    --gguf /path/to/inkling-IQ3_XS.gguf --cuda /path/to/libggml-cuda.so \
    --cpu /path/to/libggml-cpu.so --tokenizer /path/to/tokenizer.json \
    --head memory /path/to/relation-run/memory.pt --output /path/to/native.jsonl \
    --holdouts 9131 12517 16979
```

The evaluation uses the unchanged seed-42 benchmark, three fresh
seeded 88-case draws, a new table format and graph topology, and 44
paired single-edge edits. Report each graph seed and the 8–12-hop
subset. Reporting both answers correct on an edge-edit pair requires
a correct response before and after the intervention. The GGUF harness
measures complete text prefill through the one-token decision and also
times the memory callback. These measurements cover the native text
path. Cloned speech and interactive voice playback use separate paths.

## Measured A100 results

The revised run used 576 training graphs and 96 separate development
graphs. After correcting the query-preamble coverage and calibrating
the coda projection independently, the development selector chose a
checkpoint that scored 95/96. The original set and the three new graph
seeds used the same one-letter answer protocol.

| BF16 computation | Original | Seed 9131 | Seed 12517 | Seed 16979 | Original 8–12 hops | Held-out table syntax | Both sides of edge edits |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Stock, three passes | 9/88 | 9/88 | 10/88 | 6/88 | 2/40 | 15/88 | 1/44 |
| Relation memory, serial | 88/88 | 88/88 | 88/88 | 88/88 | 40/40 | 88/88 | 43/44 |
| Relation memory, pointer doubling | 88/88 | 88/88 | 88/88 | 88/88 | 40/40 | 88/88 | 43/44 |
| Relation memory, final answer only | 8/88 | 8/88 | 6/88 | 5/88 | 1/40 | 16/88 | 0/44 |
| Coda Q/K/V/O LoRA | 3/88 | 3/88 | 2/88 | 2/88 | 2/40 | 8/88 | 0/44 |

The first pilot captured the input positions correctly but its trained
start readout saw the original leading instruction too rarely. On the
original prompts it recovered the starting entity in 5/88 trials.
The input distribution was expanded and the three final holdout graph
seeds were changed before the rerun. Stronger initialization and
separate calibration of the residual write gave the coda a usable
signal from the already-trained relation state. The reported comparisons
cover the complete training recipes. The extra auxiliary stage gives
the supervised arm additional updates and supervision.

The compiled backend experiment is standalone. It reuses the installed
GGUF and the XR CPU/CUDA libraries. The only injected data is the
trained residual at the final prompt token. The A100 and Orin probes
both observed exactly zero logit difference for a zero write and
nonzero differences for a strong residual. The HF coda replay also
matched stock logits exactly and passed the gradient smoke test.

Work data root is
`/work/Projects/ollama-inkling-xr-data/relations`. The native-ready
checkpoint is `qualification/memory-deploy.pt` with SHA-256
`099c59b5cc121ba226634c90cfea238eb517f109afbd3c3dac9a968a7f881705`.
It combines the frozen relation module from the auxiliary phase and
the selected learned coda projection.

## Native IQ3_XS results

Basilisk and the Egg both used the IQ3_XS model blob
`95cd9a6ced624e157246447ed905858106515f94051ca0c78d539ebcbad4723b`
with 49/49 layers offloaded. The native runner used 8,192 allocated
context tokens and a single 512-token-capacity prompt microbatch. Trial
order rotated between stock, serial and jump modes. Each trial cleared
its cache and performed a complete prompt prefill.

| Native IQ3_XS, seed 42 | Score | 8–12 hops | Median end-to-end | p95 | Median memory callback |
| --- | ---: | ---: | ---: | ---: | ---: |
| A100 stock | 8/88 | 1/40 | 141.45 ms | 141.97 ms | — |
| A100 serial memory | 88/88 | 40/40 | 142.32 ms | 142.92 ms | 1.92 ms |
| A100 pointer doubling | 88/88 | 40/40 | 135.29 ms | 142.79 ms | 2.02 ms |
| Egg stock | 8/88 | 1/40 | 734.38 ms | 745.05 ms | — |
| Egg serial memory | 88/88 | 40/40 | 746.00 ms | 755.86 ms | 9.84 ms |
| Egg pointer doubling | 88/88 | 40/40 | 733.40 ms | 752.00 ms | 10.71 ms |

The A100 native learned-memory modes also got 88/88 on each of the
three fresh seeds, 87/88 on the unseen format/topology, and both
answers right on all 44 single-edge edits. On the Egg, both modes got
88/88 on fresh seed 9131, including 40/40 at 8–12 hops. Egg stock got
7/88 on that fresh seed. The graph callback copies the frozen pre-coda
tensor to host memory and returns one residual row. The isolated
callback took slightly longer with pointer doubling on both devices.
End-to-end timing includes GGML graph scheduling and varied by
microbatch and execution order, so the observed total medians do not
establish a pointer-doubling speed advantage.

The report covers learned traversal of structured relations and the
original A–Z constrained answer protocol. It provides no general
reasoning or open-ended dialogue accuracy measurement. Per-case
artifacts are `a100-native-iq3.jsonl` (1,584 trials) and
`egg-qualified-iq3.jsonl` (528 trials), with adjacent summaries.

## Pass-conditioned gate comparison

The gate control used the same 576 training graphs with a separate
stock forward comparison at each depth. The rank-12 adaptations added
2,693,376 trainable parameters across the 48 existing message gates.
Two checkpointed epochs balanced minibatches over passes 2–5. The
development checkpoint was selected across all four depths. Its
development accuracy was 12/384. The second epoch scored 11/384.

| Core passes | Layer visits | Stock original | Trained gates original | Stock fresh aggregate | Trained gates fresh aggregate | Stock median | Trained gates median |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2 | 36 | 1/88 | 2/88 | 1/264 | 7/264 | 35.39 ms | 35.96 ms |
| 3 | 48 | 9/88 | 1/88 | 25/264 | 15/264 | 49.30 ms | 49.67 ms |
| 4 | 60 | 2/88 | 1/88 | 6/264 | 14/264 | 62.27 ms | 63.24 ms |
| 5 | 72 | 0/88 | 6/88 | 0/264 | 8/264 | 75.86 ms | 76.13 ms |

Times here are A100 BF16 full forward per case within eight-item
batches, including the constrained model readout. They use a different
runtime and batching regime from the standalone native text timings.
All 4,224 stock/gate trials were checked against the same expected
graph IDs. The adapter improved some depths over their weak stock
controls while the standard three-pass quality declined. Two-pass
reasoning stayed far below the learned memory target. This tests the
specified two-epoch gate-training recipe.

The two-item training batches with checkpoint recomputation peaked at
52,282 MiB allocated, within a 62,000 MiB scoped reservation. An
earlier uncheckpointed pilot exhausted device memory before producing
a gate result. The final checkpoint and per-case BF16 metrics are
under `gate-qualification/`.

## Package verification

Run these commands from this experiment directory. The native source
patch applies to exact upstream Ollama v0.40.19. Set
`XR_BUILD_NATIVE=1` to compile the adapted runtime libraries on a
CUDA host.

```bash
sha256sum -c SHA256SUMS
export PYTHONPATH="$PWD/benchmarks:$PWD/benchmarks/relations"
python -m unittest discover -s benchmarks/relations
runtime/prepare.sh /path/to/new/ollama-xr-checkout
```

`weights/inkling-relation-memory.safetensors` is a tensor-for-tensor
export of the selected 9.4 MiB memory checkpoint. Pass it to the native
runner with `--head memory weights/inkling-relation-memory.safetensors`.
The earlier host-local artifact path above identifies the run that
produced it. The official backbone weights and pre-coda caches are
regenerated from the pinned checkpoint and seeds. The base IQ3_XS
GGUF is the blob for `robit/inkling-2-mini:iq3-xs` with the SHA-256
shown above. `evidence/` contains compressed per-case records and the
published summaries.

The experimental memory changes the forward graph. Stock Ollama can
load the base Inkling GGUF. Executing the learned memory requires a
runtime that recognizes its tensor file and calls it before the coda;
the pinned standalone native harness above provides that path.
[Research notes](RESEARCH.md)

[Held-out prose and historical route transfer](TRANSFER.md)

## Generalized field discovery and durable updates

The [follow-up experiments](GENERALIZATION.md) cover learned field positions,
request-local named entities, verified correction updates across restarts,
and qualification through the native XR API. The [matched benchmark
protocol](BENCHMARKS.md) covers coding, Terminal-Bench, ARC-AGI, and
general-reasoning comparisons once the adapter can serve those workloads.

The [normal chat follow-up](CHAT-RESULTS.md) tests multi-token named
endpoints, verified corrections, and matched standard benchmark subsets.
