# Inkling evidence and skill pilot

This prototype tests an adapter that can read diagnostic results and carry
a decision across evidence updates. It also tests portable coding procedures
and execution feedback on independent EvalPlus development subsets. See
[the architecture](../../.aiwg/architecture/inkling-evidence-state-adapter.md)
and [experiment protocol](../../.aiwg/testing/inkling-evidence-state-adapter.md).
[Measured results](RESULTS.md)

## Learned update and verification

Pairs use the same issue, names, specification and observation order.
The defective stage changes between the two versions. The generator runs
reference and mutated operations to produce current and historical receipts.
Controls omit the decisive current observation. Train, development, test
and revision-audit partitions use disjoint operation families. Each generator
is deterministic. Data fingerprints cover the exact prompts.

The existing native three-pass IQ3_XS bridge captures activations, using
a fixed four-region pool over each diagnostic message. It receives message
boundaries from the fixture. The learned head receives neither the correct
field token positions nor the expected action. A GRU learns to carry its
decision across evidence. The supervision comes from a deterministic teacher
executing the fixture and checking revision and outcomes. The trace arm
learns every intermediate decision and observation category. The same
head also trains with only the final decision. A last-token classifier
tests how much a similar-size static probe can learn.

The revision audit supplies execution-attached revision metadata to one
variant while preserving the original messages. A separate eligibility gate
checks whether a failed assertion was observed on the current revision.
The exact typed control shows what can already be inferred when trustworthy
structured receipts identify both the component and assertion verdict.

The repair test runs normal chat and tool calls. Each arm may open one
file. The first proposed inspection uses that budget. Extra proposals
are recorded. A separate verifier exercises the proposed replacement on
held-out inputs, including values from the pipeline composition. The
learned route in this pilot renders its state as a text suggestion in the
normal API. The module does not change Inkling's coda or vocabulary logits
in this experiment. The observed-versus-predicted distinction is maintained
in the prompt by asking the model to verify the suggestion against the
original receipts. The evaluation never feeds the final verifier's results
back into a repair.

## Coding skill and execution feedback

The one-call study uses a single fixed procedure based on manually distilled
testing practice. The same brief applies to every task in that arm. A
generic coaching control uses the same prompt position and comparable length.
All three arms share a model, task order, decoding options, and one-generation
budget. The guide carries no task names, implementations or acceptance
tests. This comparison measures inference guidance. The learned GRU is the
separate weights-distillation experiment.

The feedback study takes one ordinary draft. It compares a plain revision
with a revision that sees outcomes of executing examples already in the
user's prompt. Both receive the same generation cap and the same draft.
The probe extracts literal direct calls and simple equality checks.
If there are no supported examples, both revision prompts are identical.
A replay checks a conservative selection rule. It keeps the original draft
unless the revision fixes at least one visible failure without breaking a
passing visible example.
The hidden EvalPlus tests are used only as a verifier. Report pass counts
on executable Base and Plus checks, task IDs, errors and token budgets.
The standard coding results are development subsets, with the selected
tasks and hashes in the receipts.

## Reproduction

Run from the suite root. Set `RUN` to a new experiment directory where
model captures, logs and checkpoint files fit. Reuse the existing model
blob and tokenizers. Use the host's GPU lease instructions for native
capture and the normal Ollama API for completion tests. Install PyTorch,
Tokenizers and EvalPlus 0.3.1 in the pilot environment. The native bridge
build is described in the [relation experiment](../inkling-relation-memory/README.md).

```sh
PILOT=experiments/inkling-evidence-state
python "$PILOT/test_pilot.py"
python "$PILOT/capture.py" --library "$NATIVE_BRIDGE" --gguf "$IQ3_GGUF" \
    --cuda "$CUDA_BACKEND" --cpu "$CPU_BACKEND" --tokenizer "$TOKENIZER_JSON" \
    --output "$RUN/activations" --ready "$RUN/activations/ready"
python "$PILOT/train.py" "$RUN/activations" "$RUN/fit"
python "$PILOT/capture.py" --library "$NATIVE_BRIDGE" --gguf "$IQ3_GGUF" \
    --cuda "$CUDA_BACKEND" --cpu "$CPU_BACKEND" --tokenizer "$TOKENIZER_JSON" \
    --output "$RUN/audit" --ready "$RUN/audit/ready" --splits audit --pairs 48
python "$PILOT/provenance_bench.py" "$RUN/activations" "$RUN/audit/audit.pt" "$RUN/fit" "$RUN/audit"
python "$PILOT/coding_bench.py" --per-suite 16 --tokens 640 --think low --output "$RUN/evalplus.jsonl"
python "$PILOT/repair_bench.py" "$RUN/fit/trace.jsonl" "$RUN/repair.jsonl" \
    --url "$REPAIR_API" --think low --pairs 4
python "$PILOT/repair_bench.py" "$RUN/audit/provenance.jsonl" "$RUN/repair-audit.jsonl" \
    --url "$REPAIR_API" --think low --split audit --pairs 6 \
    --prediction-arm typed-trace+assertion-gate --arms stock trace receipt
python "$PILOT/feedback_bench.py" --excluded "$RUN/evalplus.jsonl" \
    --per-suite 6 --seed 64379 --tokens 544 --think low --output "$RUN/feedback.jsonl"
python "$PILOT/visible_selection.py" "$RUN/feedback.jsonl"
```

Create the output directories before the commands. For the repair test, set
`REPAIR_API` to the isolated XR research server. The standard coding tests
use the public broker. Run all arms of an experiment on the same endpoint. Save the data and model
identities with the measured summaries.
