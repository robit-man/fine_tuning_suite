# Inkling named relation memory in normal chat

The open-endpoint reader handles a typed relation route whose destination is
absent from the question. It learns to identify the question, starting entity,
ordered relation types, and fact spans from the frozen pre-coda states. It
carries a request-local set of reachable names through the typed edges. When
the final set has a single element, the ordinary Inkling sampler receives a
finite token prior for the endpoint spelling. The prior starts only in a
visible text frame and follows the sampled prefix. The native vocabulary head
still supplies the model's logits. The contribution that copies the name is
explicit in the sampler. Training the coda to emit that name from a learned
residual alone is a different experiment.

Uncertain spans, missing links, and multiple endpoints leave generation
to the backbone. The reader consumes only the latest user message. The
512-token budget applies to the entire rendered prompt. Tool calls use the
ordinary Inkling call format with no endpoint bias on their arguments.
The request option is `loop_relation_names`. Both arms use the same
three-pass IQ3_XS model.

## Learned extraction before generation

The first model used 1,080 training prompts and a 120-case development set.
Training examples included three sets of relation words, six request templates,
different fact orderings, distractors, and missing or ambiguous routes.
The checkpoint selected on development was correct on 116 of 120.

| Frozen A100 backbone, extractor only | Correct |
| --- | ---: |
| Familiar phrasing with fresh graphs and names | 70/90 |
| Longer 5–6-hop routes | 76/90 |
| New phrasing, relation words, and service nouns | 46/90 |
| Unrelated, ambiguous, and missing endpoint controls | 48/48 |

A correct decision includes abstention when an input has no unique requested
endpoint. The unseen split contains 45 such controls. The initial result
therefore indicates poor transfer to a completely new wording combination.

## Protocol controls for the comparison

With the publisher's effort-zero prompt, the baseline quietly spent the
generation budget on thought frames. The previous parser hid those frames,
so several otherwise successful HTTP requests returned empty visible text.
When thinking was then disabled at the sampler, both arms sometimes attempted
tool frames in requests that declared no tools. This could return a tool JSON
parser failure instead of a text answer.

The matched comparison uses the final XR runtime for both arms. It disables
the thinking-frame token for explicit `think: false` and makes tool frames
available only when tools are declared in ordinary chat. The same 8,192-token
context, greedy sampling, and per-suite generation limit apply in both arms.
The two A100s ran under separate GPU reservations. Scores use executable tests
or exact comparisons. Wall times on the live host are descriptive.

## Named answers through the API

Each split contributed 12 prompts with a unique endpoint. Exactly matching
the requested name counts as correct. Repeating a name elsewhere in the
response is tracked separately by the per-case evidence.

| A100 chat | Adapter off | Named reader |
| --- | ---: | ---: |
| Familiar, fresh facts | 0/12 | 4/12 |
| Longer, fresh facts | 0/12 | 8/12 |
| Previously unseen language | 0/12 | 0/12 |

The stock response mentioned the expected name on 5/36 and the adapted
response mentioned it on 15/36. Several stock responses used all 64 tokens
without emitting a visible name. The 60 prompts with no unique requested
endpoint had one incorrect named activation, on a six-hop branching example
where the reader dropped an alternative path. The 24 dedicated negative
controls had no activations. All 192 requests completed over HTTP without an
error. Streaming, the OpenAI-compatible route, and a later unrelated user
message after a positive prompt were checked separately.

## Verified wording update

A second experiment updated the small named reader with 168 verified examples
in the new wording and 108 replay examples. It promoted the candidate only if
it improved on independent new-wording cases, stayed within two retained
answers, and passed the false-activation gate. The update reached 49/60
from 31/60 on the promotion set and retained 54/60. The adapter weights
and manifest were committed to a versioned directory with an atomic pointer.

After restarting the inference process, decisions on separate fresh prompts
went from 30/60 to 52/60 in the newly learned wording and from 49/60 to 47/60
in familiar wording. On the fresh cases with a unique endpoint, the named
readout itself went from 0/30 to 22/30 under the new wording and from 19/30
to 17/30 in familiar wording. All 30 negative cases in each split remained
unselected. The restored artifact also loaded through native XR and emitted
five correct exact names across an 18-case subset with unique endpoints.
It applied no prior on the 18 negative cases in that subset. The original
one-token XR route still produced its expected result after a runner reload.

The correction study changes adapter parameters. Its feedback covers the
new wording family and is disjoint from the test graphs. The benchmark on
standard tasks uses the original endpoint checkpoint.

## Standard benchmark development subsets

| A100 test | Adapter off | Named reader |
| --- | ---: | ---: |
| HumanEval+ executable pass@1 | 6/12 | 7/12 |
| MBPP+ executable pass@1 | 9/12 | 8/12 |
| ARC-AGI-2 public, numeric JSON grids | 0/16 | 0/16 |
| ARC-AGI-2 public, compact digit rows | 0/8 | 0/8 |
| Structured read-only tool proposals | 2/4 | 2/4 |
| Terminal-Bench 2.0, async task cancellation | 0/1 | 0/1 (agent timed out) |

Terminal-Bench used the official cancel-async-tasks task and verifier through
Harbor Terminus-2, with up to eight agent turns, 512 tokens per call, and a
225-second agent timeout. The stock verifier returned zero and the adapted
agent hit the timeout, with the verifier also returning zero.
The adapter abstained on all 24 coding prompts. Both arms passed 15/24 coding
tasks after the additional EvalPlus tests. In the numeric JSON ARC run, two
large prompts exceeded 8,192 tokens in each arm. They are included in the
denominator as context failures. Compact row strings eliminated those
failures in an eight-puzzle follow-up, including with a larger output budget.
Neither arm solved a puzzle in that subset. The reader never copied a name
on the ARC prompts. Tool proposals were checked for the declared name and
arguments without invoking the tool.

A separate ARM64 run on the Egg completed 48 chat requests without a
transport or parser error. It emitted eight copied names and passed three
of four structured tool proposals. These were temporary qualification
services, with 49/49 layers offloaded.

The final runtime stops the endpoint route when a thought or tool frame
begins, including when arguments contain a literal text marker. Its graph
scheduler keeps the usual asynchronous path on splits with no inspected
tensors. A same-GPU follow-up on one warm coding prompt measured median
wall times of 3.73 seconds with the adapter off and 3.79 seconds with it
enabled and abstaining. It did not reproduce identical text between arms.
This is a four-repeat smoke test per arm. It also reproduced two correct
copied endpoints and the original one-token answer.

## Reproduce

From this directory, with the pinned native library, tokenizer, and GGUF
described in the [experiment README](README.md):

```bash
export PYTHONPATH="$PWD/benchmarks:$PWD/benchmarks/relations"
common=(--library "$NATIVE_LIB" --gguf "$GGUF" --cpu "$GGML_CPU" \
        --cuda "$GGML_CUDA" --tokenizer "$TOKENIZER")
python benchmarks/relations/endpoint.py "${common[@]}" \
    --initializer weights/plasticity/entity-reader.safetensors \
    --output "$RUNS/open-endpoints"

initial=weights/open-endpoints/endpoint-reader.safetensors
python benchmarks/relations/endpoint_update.py adapt "${common[@]}" \
    --initial "$initial" --output "$RUNS/endpoint-update"
python benchmarks/relations/endpoint_update.py evaluate "${common[@]}" \
    --initial "$initial" --output "$RUNS/endpoint-update"
```

Build the [XR fork](https://github.com/robit-man/ollama/tree/inkling-xr)
and pass it the checkpoint using `OLLAMA_INKLING_ENDPOINT_READER_FILE`.
The harness can toggle the option on each request. In this run the arms
used separate temporary servers so the runner didn't reload between trials.

```bash
python benchmarks/relations/chat_evaluate.py names --limit 24 --budget 64 \
    --output "$RUNS/names.jsonl"
python benchmarks/relations/chat_evaluate.py tools --budget 96 \
    --output "$RUNS/tools.jsonl"
python benchmarks/relations/chat_evaluate.py arc --dataset "$ARC_AGI_2" \
    --arc-encoding json --limit 16 --budget 512 --output "$RUNS/arc.jsonl"
python benchmarks/relations/chat_evaluate.py arc --dataset "$ARC_AGI_2" \
    --arc-encoding digits --limit 8 --budget 1024 --output "$RUNS/arc-compact.jsonl"
python benchmarks/relations/chat_evaluate.py evalplus --limit 12 \
    --budget 320 --output "$RUNS/evalplus.jsonl"

benchmarks/relations/terminal_smoke.sh stock "$XR_URL" \
    "$TERMINAL_BENCH_2/cancel-async-tasks" "$RUNS/jobs" robit/inkling-2-mini:iq3-xs
benchmarks/relations/terminal_smoke.sh adapted "$XR_URL" \
    "$TERMINAL_BENCH_2/cancel-async-tasks" "$RUNS/jobs" robit/inkling-2-mini:iq3-xs
```

The ARC input uses only the official public evaluation examples and input
grids. It asks for one attempt under a fixed budget. EvalPlus uses version
0.3.1 and the official HumanEval+ 0.1.10 and MBPP+ 0.2.0 test data.
Run its execution script in the CPU-only container from
[runtime/evalplus.Dockerfile](runtime/evalplus.Dockerfile), with no network
and read-only mounted transcripts and test fixtures. Mount the downloaded
fixtures and transcripts in `/evidence`, and set
`HUMANEVAL_OVERRIDE_PATH` and `MBPP_OVERRIDE_PATH` to the corresponding
JSONL files there. The scorer accepts one or more transcript filenames.
Harbor uses the
official Terminal-Bench task and verifier with one attempt per arm.
These are development subsets.

[ARC-AGI-2](https://github.com/arcprize/ARC-AGI-2) ·
[EvalPlus](https://github.com/evalplus/evalplus) ·
[Terminal-Bench 2](https://github.com/harbor-framework/terminal-bench-2)
