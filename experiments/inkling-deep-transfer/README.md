# Inkling deep transfer qualification

This is a new training and qualification run after the
[evidence and skill pilot](../inkling-evidence-state/RESULTS.md).
The pilot separated diagnosis quality from task success. This run
trains the native generator to emit useful code and tool actions under
its normal output protocol. [First-fit results](RESULTS.md)

## Training

Freeze the complete Inkling 2 Mini three-pass model. Fit rank-24
attention adapters on the last six physical layers. The trainer captures
the pre-coda input without gradients, trains on full-vocabulary
continuations, and checkpoints the coda forward to bound CUDA memory.
Teacher forcing supervises only the final assistant completion or
action in the training window. Two epochs use the same fixed corpus.
Select the checkpoint by macro-average loss across the three
development domains and record its digest before candidate evaluation.

- APPS train problems supply direct programming completions. Run the
  chosen Python solution through the provided fixture with an isolated
  filesystem, no network and bounded computation. Some fixtures bundle
  multiple cases into one input. Retain the number of fixtures and
  solution hash per accepted example. [APPS source](https://github.com/hendrycks/apps)
- Publisher-verified successful SWE-smith trajectories supply local
  development actions and their observations. Preserve the issue and
  recent tool exchanges, with development split by repository. These
  imported outcomes are publisher receipts. The corpus builder does
  not execute the imported commands. A subset of verified bash windows
  is rendered in the terminal harness's published action schema, with
  the same observed outcomes and command strings. [SWE-smith](https://github.com/SWE-bench/SWE-smith)
- Public ARC-AGI-2 training puzzles supply reasoning from demonstrations.
  Only the official training directory is an optimizer input. Use the
  public evaluation split separately. [ARC-AGI-2](https://github.com/arcprize/ARC-AGI-2)

Filter direct and agent training candidates for prompt overlap with the
evaluation suite. Split the corpus by source problem or repository
before training. Exact identities and word-shingle overlap can be
checked mechanically. This screening has limited ability to detect
semantically equivalent prompts with different wording.

## Locked result requirements

The [sealed cohort](cohort-2026-11-29.json) was written before the
first training job. A subsequent candidate requires an independent
confirmation cohort if findings from this one inform its development.

- Score HumanEval+ and MBPP+ separately through EvalPlus executable Base
  and Plus checks. The sealed initial cohorts have 96 tasks each.
- Score the separately frozen ARC set independently. Each task needs
  the correct output for every test input.
- Use Harbor Terminus 2 on the sealed 36-task Terminal-Bench 2 development
  subset. Both arms have the same shell interface, collaboration policy,
  context and generation caps, turn budget and verifier.
- For each suite require at least five absolute percentage points over
  the same IQ3_XS stock backbone and a two-sided exact paired test of
  directional improvement at 0.05. Require both the all-attempt and
  infrastructure-complete estimates to clear the gate. With 36 tasks,
  a small genuine effect can remain unconfirmed. Report discordant
  pairs and uncertainty with the measured scores.
- Keep the assembled holdouts out of checkpoint and parameter selection.
  Pre-execution infrastructure failures can be rerun under the same
  protocol for both arms. The original records remain available.

The Go runner reads the trained adapter on the exact existing IQ3_XS
weights from an isolated local manifest. A zero perturbation probes
the transfer route. The benchmark does not require publication of a
new model tag or modification of the underlying weights.

## Reproduction

Run the experiment from the suite root. Use the local pinned Inkling
Transformers environment with Jinja2 3.1.6 or later, the existing native
XR build, and the host GPU reservation mechanism. Run the tokenizer
preflight before loading the full model.

```sh
EXPERIMENT=experiments/inkling-deep-transfer
python "$EXPERIMENT/eval.py" freeze "$RUN/cohort.json" --arc "$ARC"
python "$EXPERIMENT/corpus.py" --apps "$APPS_TRAIN" --smith "$SWE_SMITH" \
  --arc "$ARC" --overlap "$EVAL_PROMPTS" --output "$RUN/corpus"
python "$EXPERIMENT/train.py" --checkpoint "$ORIGINAL_CHECKPOINT" \
  --corpus "$RUN/corpus" --agent-receipts "$SWE_SMITH" --output "$RUN/fit" --ready "$RUN/fit/ready" --context 1536
python "$EXPERIMENT/select_checkpoint.py" "$RUN/fit" "$RUN/cohort.json" "$RUN/selection.json"
python "$LLAMA_SOURCE/convert_lora_to_gguf.py" --base "$ORIGINAL_CHECKPOINT" \
  --outfile "$RUN/adapter.gguf" --outtype f16 "$SELECTED_CHECKPOINT"
python "$EXPERIMENT/import_checkpoint.py" "$BASE_STORE" "$RUN/test-store" "$RUN/adapter.gguf"
python "$EXPERIMENT/eval.py" run "$RUN/cohort.json" "$RUN/stock-coding.jsonl"
python "$EXPERIMENT/eval.py" run "$RUN/cohort.json" "$RUN/adapter-coding.jsonl" \
  --url "$ADAPTER_API" --model robit/inkling-2-mini:deep-coda
python "$EXPERIMENT/eval.py" compare "$RUN/cohort.json" "$RUN/stock-coding.jsonl" "$RUN/adapter-coding.jsonl"
```

Use `eval.py run --suite arc --arc "$ARC"` for the corresponding grid
comparison. Run `terminal.sh` for each model and convert the official
verifier records for `eval.py compare` with `terminal_receipts.py`.
On this host the default Docker subnet pools were exhausted. The optional
`INKLING_HARBOR_SUBNET` uses a dedicated trial bridge without changing
the harness, task content, or verifier. Assign each simultaneous job a
distinct verified-unoccupied subnet.

For the matching long run, the repository's `qualify.sh` selects from two
checkpoints, starts the experimental runner under its GPU lease, checks
zero-delta parity, and scores the chosen adapter. A small APPS and ARC
development comparison runs first. It is tracked separately from the
sealed EvalPlus and ARC cohorts. After the Terminal-Bench runs finish,
the script writes one paired report per benchmark and a promotion result.

## Reasoning-preservation follow-up

Run `reasoning_replay.py` against the stock baseline on APPS training
examples. The Python completion must pass its existing executable
fixture before the solver's reasoning is retained. The training sample
and base digest are recorded in the replay receipt. The optional second
teacher can retry missed training fixtures. Only independently passing
programs contribute, and long reasoning is shortened with the verified
program intact. The follow-up trains the same coda adapters starting from
the frozen base, masks hard
routing targets, and adds a KL term against the stock coda around entry
and reasoning tokens. `fit_retention.sh` runs the reserved training job.
The native runtime executes both epoch checkpoints on eight code fixtures
and eight grid fixtures. Verified code solves determine the checkpoint,
with grid solves and then the earlier epoch breaking ties. The independent
development gate then uses the next code and grid fixtures. It requires
a coding gain of at least five percentage points and no grid regression.
Reasoning length is recorded as a diagnostic. If the executable checks pass, the
[fresh confirmation cohort](confirmation-cohort-2026-11-29.json)
runs on the same native baseline. It excludes the sealed first-fit
coding and grid tasks, along with the preceding skill-pilot coding tasks.
The existing Terminal-Bench stock cohort stays eligible because the
first adapter did not run those tasks. Failure on any sealed one-shot
gate ends confirmation before the extended candidate agent run, since
the joint promotion target is already out of reach.

## Execution feedback for repair training

The first corpus contained 313 coding source examples before tokenization.
Of those, 312 had one recorded test input. The original loader accepted
direct function returns only. APPS also encodes some expected values with
a list wrapper. The repair loader accepts either encoding across the whole
fixture and runs the reference implementation before using the expected
values. [APPS callable verifier](https://github.com/hendrycks/apps/blob/main/eval/testing_util.py#L235-L255)

`repair_examples.py` draws from the APPS training partition,
screens prompt overlap with development and evaluation, and picks only
callable problems with at least three recorded input cases. It introduces
a comparison, arithmetic, Boolean, or integer mutation in a verified
implementation and runs it in the existing
sandbox. A repair example shows one actual failing input. The mutation must
fail on another distinct input and pass at least one. The repair must pass
every reference test. The remaining test inputs stay outside the prompt.
The reasoning target describes the observed mismatch and the edited
expression. It records a synthetic repair with real execution evidence.

```sh
python "$EXPERIMENT/repair_examples.py" "$RUN/corpus/train.jsonl" \
  "$RUN/corpus/development.jsonl" "$APPS_TRAIN" "$EVAL_PROMPTS" \
  "$RUN/repair-examples.jsonl" > "$RUN/repair-receipt.json"
```

Set `INKLING_REPAIR_DATA` and `INKLING_REPAIR_RECEIPT` to those two outputs
to use the repair arm in `fit_retention.sh`. That arm starts with the stock
backbone. It retains the one-shot coding traces with verified reasoning,
adds the verified repair rows, and keeps the same grid and tool-action
mixture. Both epoch checkpoints go through the executable selection and
development gate under distinct model tags.

This approach draws on work that trains code models to reason about what a
program does before choosing a correction. For Inkling the hypothesis is
that execution-grounded repair can improve inference on unseen cases.
The generator and repair arm run independently of the preceding fits.
[Self-Execution Simulation Improves Coding Models](https://arxiv.org/abs/2604.03253)
