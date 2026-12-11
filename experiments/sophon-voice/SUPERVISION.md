# FT-VOICE-001 training supervision

The supervisor coordinates one seed and one immutable recipe in a private run directory on the experiment volume. Use human and open-reference evaluation under the voice runbook. Dataset, model, audited target, recipe, and held-out manifest revisions remain pinned through resume. No segment changes a production speech asset.

## Training and review intervals

| Boundary | Enforcement |
|---|---|
| Before native fitting | The pinned preflight records the native forward, target reconstruction, stock baseline, and dataset admission gates. The target branch is A or B. Actual evidence files are verified. |
| Before long training | Three distinct, successful pilot seeds with the same model, data, targets, and held-out evaluation. Combined charged execution fits within 72 GPU-hours. |
| During fitting | Checkpoint after the recipe's interval of 100–500 optimizer updates or 30 minutes, whichever comes first, and at a cooperative stop. Retain weight and training-state files for the latest resumable checkpoint. |
| At each segment | Allow up to 100 elapsed training hours between successful reviews. Include wall time since the previous review in retries. On two GPUs, a 100-hour segment requires up to 200 GPU-hours. |
| Before continuation | Verify the terminal job, checkpoint hashes, and held-out evidence against the registered gates. A failure blocks the next segment. A terminal failed job may be explicitly retried from a verified saved state or the preceding verified state. |

Start with the runbook's 16–32-clip overfit sanity check and bounded pilot. Measure training throughput over 100 steady-state updates before budgeting a long segment. Use the measured audio seconds per wall second, peak memory, and actual GPU count to size the run. Routine checkpoint or audit churn is independent of the longer review interval.

## Submit and resume through the suite

Use an existing persistent `JobRunner` (such as one held by the suite service) and a dedicated `SegmentSupervisor` rooted outside production. Initialize it once with this plan structure. File references use an absolute local path and a lowercase SHA-256, produced by `artifact_ref(path)`.

- `schema` is `robit.sophon-voice-supervision.v1`. Include `run_id`, `phase` (`pilot` or `long`), `seed`, and `checkpoint_every_updates`.
- `inputs` is a mapping with `model`, `dataset`, `targets`, `evaluation`, `recipe`, and `preflight` file references. The preflight is a JSON object with `kind: preflight`, `target_branch: A` or `B`, and an `inputs` mapping of the other named pins to their SHA-256 values. Include a boolean `gates` map with `native_forward`, `target_reconstruction`, `stock_baseline`, and `dataset_admission`, plus an `evidence` list of file references produced by those checks.
- `quality_gates` lists the evaluator's named requirements. Freeze the suite and numeric thresholds behind the evaluation manifest before selecting checkpoints. The supervisor verifies the evaluator's signed-off boolean decisions and evidence pins. Actual biometric identity, audio fidelity, naturalness, latency, and tool measurements come from the evaluator.
- A long plan includes `pilot_reviews`, three file pins to supervisor-generated passing review receipts. Its seed selects the corresponding pilot checkpoint for initial resume. An optional `max_gpu_seconds` limits cumulative training cost for the run. The shared campaign should also allocate the 72 GPU-hour pilot envelope across the individual seed plans.

`submit(runner, command=..., cwd=..., gpu_uuids=..., vram_mib=..., elapsed_seconds=...)` obtains current broker discovery and records relevant lease warnings and commitments. An occupied multi-GPU scope waits until the affected leases release or are lawfully relocated through the broker. A compatible positively budgeted single-GPU scope can share. The broker remains the final capacity authority. The module supplies exact GPU UUIDs through the existing broker wrapper. The trainer reports readiness through the suite's `DISTILL_READY_FILE` after CUDA residency. The launcher wraps the trainer in a timeout whose TERM grace fits inside the approved interval.

The trainer obtains its unique output directory and admission from `SOPHON_VOICE_SEGMENT_OUT` and `SOPHON_VOICE_ADMISSION`. Verify the pinned graph and data files before fitting. Restore the exact `resume` checkpoint pin when present. Keep original planner and voice snapshots outside the run directory. The trainer writes immutable JSON records under the segment output directory.

| Receipt | Required values |
|---|---|
| Checkpoint manifest | `schema`, `kind: checkpoint`, `admission_sha256`, cumulative optimizer `step`, segment `elapsed_seconds`, `state_has` containing `optimizer`, `scheduler`, `rng`, and `sampler`, and `files.weights` and `files.trainer_state` as file pins. |
| Worker completion | `schema`, `kind: training`, `admission_sha256`, `resumed_from` equal to the admission's `resume` pin or null, measured training `elapsed_seconds` rounded up to seconds, final `step`, and ordered `checkpoints` as manifest pins. The final checkpoint records the segment's final state. |
| Evaluation | `kind: evaluation`, exact `checkpoint` pin, held-out `evaluation_manifest_sha256`, explicit boolean `gates`, and pinned `evidence` from the registered evaluation. |

A monitor reopens the run directory and uses the recorded job ID and live suite job state. A turn timeout or missing status update is insufficient to mark a job terminal. If killed before the job receipt was persisted, recover the database job by its `sophon_voice_admission_sha256` metadata before retrying any launch.

Call `finish(runner, index, job_id, worker_receipt=...)` once the job registry reports terminal. Intermediate checkpoint manifests establish cadence. Terminal and resume manifests additionally verify weight and private state content. Call `review(index, evaluation=...)` with held-out evidence bound to that checkpoint. On an interrupted job, a verified trainer receipt can preserve a complete checkpoint. Use `review(index, retry_failed_job=True)` for an intentional retry after the failed job has been recorded and diagnosed. If the crashed trainer left no valid receipt, the registry interval up to the segment cap supplies a conservative cost charge, and restart uses the preceding pinned checkpoint when available.

## Unattended boundary execution

Run `python -m training_suite.training.sophon_voice.cycles /private/cycle-inbox/launch.json` from a persistent service. The launch file names a pinned `plan`, a `run_directory`, the `working_directory`, `gpu_uuids`, `vram_mib`, `segment_seconds` and `max_segments`. `trainer` and `evaluator` each have a pinned `entry` and the exact `argv` containing that entry. The evaluator receives `--completion` and `--output` and writes the registered evaluation receipt. An independent convergence decision can set `converged` in that receipt. The usual quality gates still apply.

The controller reserves CUDA through the suite's broker wrapper and advances after a passed checkpoint review. It exits at convergence, a failed gate, or the registered segment limit. A restart can reuse a terminal registry job and its receipts. A prior job with an unresolved registry state requires reconciliation before starting another process. The workstation path unit waits for the admitted `launch.json`. The pronunciation diagnostic and the Prism receipt preference fit have independent job records. Voice training admission still requires the human-audio reconstruction gate and three passing pilot seeds before any long run.

For agent supervision, assign one coordinator to the scoped job and review ledger, one reviewer to audio and retention evidence, and one engineer to diagnosis or repair. Independent evidence can run in parallel within broker capacity. Only reviewed checkpoint lineage enters the next interval. A runtime lease, transcript, or fixture test does not establish voice qualification or permission to publish.

## Current scope

The code verifies receipt mechanics through CPU fixtures and the suite's persistent job store. End-to-end training admission still depends on measured preflight evidence, a trainer that writes the defined manifests, and actual broker admission. The initial supervisor tests create no CUDA process or model checkpoint.

## Automated fixed-voice campaign

`VOICE_CAMPAIGN.json` queues latent-only, codec-supervised, and codec-supervised with matched expressive and neutral replay. Each uses the same three registered seeds. The controller splits the 72 GPU-hour pilot cap equally across the nine jobs. The two control recipes measure the effects of codec supervision and native replay. The replay recipe must pass all three seeds before it advances. The highest held-out blind preference among its passing seeds selects the starting optimizer checkpoint. Exact ties use registered seed order.

Run `python -m training_suite.training.sophon_voice.campaign /private/voice-campaign/campaign.json` from a systemd user timer. Keep its spool on the evaluation volume. It locks the campaign, writes a live `campaign-status.json`, and pins each realized plan in the spool. The workstation spool resides at `/eval/fine-tuning-suite/sophon-voice/voice-campaign`. A variant enters the queue when the measured admission process publishes its `<variant>/admitted.json` atomically. Status remains `waiting_for_admitted_inputs` while prerequisite results are missing.

Each binding names its `variant`, the same `inputs`, `quality_gates`, and `checkpoint_every_updates` used by the segment supervisor, and an absolute `working_directory`. Its `trainer`, `sanity`, and `evaluator` entries use the same pinned entry point and argument-vector contract as the segment launcher. The sanity command accepts `--output`. It returns `kind: sanity`, exact input digests, evidence pins and boolean `small_fit`, `trainable_gradient`, `frozen_weights`, and `checkpoint_resume` results. The pilot and long profiles name `gpu_uuids`, `vram_mib`, `segment_seconds`, and `max_segments`. Apply measured throughput to size the long profile. Native checks are run in scoped broker workloads, driven by CUDA-disabled review commands. A selection gate expects `metrics.native_blind_preference` from the independent evaluator.

The existing shared native Talker fit accepts `train --supervised-arm` with the audited model, split and aligned target pins. Its recipe binds `arm`, `rank`, `learning_rate`, `rehearsal_sha256` if applicable, and integer `updates_per_segment` for `pilot` and `long`. The worker takes the seed, output path, exact broker assignment, and resume checkpoint from its supervisor ticket. It saves the low-rank output weights, optimizer, schedule, RNG state and deterministic sampler position during fitting. The supervised path currently supports a single leased GPU and the existing shared-output-projection experiments. Scale-out, downstream decoder and conditioner variants, and larger-corpus loading need separate qualification.

For a retention diagnostic, `--diagnostic-arm latent-and-codec-rehearsal` runs the replay arm by itself. `--rehearsal-loss distill` matches the frozen native codec distribution and keeps the existing frame loss. The `acoustics` mode also matches the E2 mel conditioning and residual, each scaled by `--rehearsal-acoustic-weight`. The default `codes` matches the archived hard labels. Set the shared replay multiplier with `--rehearsal-weight`. Use `--human-latent-weight 0` on a named codec-supervised arm to learn from human codec targets while continuing to preserve native frames with replay. The supervised recipe pins the training settings. Stage a fractional learned update with `stage --delta-scale`, which records the scale alongside the original delta and merged weight hashes. Evaluate scaled updates on development audio and confirm the selected scale on a separate panel.

Use `--rehearsal-pool-weight NAME=MULTIPLIER` to change the replay loss for a registered pool while keeping its sampling cadence. For a supervised run, pin these multipliers in the `rehearsal_pool_weights` recipe map.

The `spectral` mode extends `acoustics` with a comparison of the original and predicted E2 conditioning across the full utterance. It matches activity-weighted spectral means, variation, and frame transitions. Score the rendered waveforms independently for speaker identity, wording, and timing.

An acoustic replay fit can load an optional `--rehearsal-speaker-probe` summary and `--rehearsal-speaker-probe-sha256`. The summary must bind a speaker readout trained and validated on the same registered rehearsal. The fit matches the readout of the stock utterance. Use `--rehearsal-speaker-probe-pool` to apply the identity loss only on a named replay pool. Include the summary pin and any pool selection in the supervised recipe, and retain decoded, whole-waveform verification with the independent speaker encoder.

For recorded conversation targets, bind the original capture's text memory through `compiled_text_file` and `compiled_text_sha256` in the paired target. Preserve any global condition from the same capture. A neutral replay source can cover a subset of the wider supervised dataset while preserving its registered speaker assignments and sample order.

After each reviewed segment the controller resumes from its sealed optimizer checkpoint. A confirmed host reboot with a valid saved optimizer can also resume within the remaining review budget. An uncertain job ownership state or a failed quality gate records its status and stops that continuation. Human listening decisions and physical-route evidence remain actual inputs to the release gates.

The independent December 10 panel passed the offline word-error allowance on code-only reconstruction with the shared weights frozen. The three bundled recordings remain enrollment material. Pilot admission still needs approved same-voice supervision or a verified compatible corpus, plus checkpoint-bound scoring evidence. The campaign timer waits for measured admission before launching any pilot.

## Review a voice component before promotion

1. Identify the last trained checkpoint for the component being replaced. Record whether its run changed shared weights, fitted per-utterance targets, or generated evaluation audio. A per-utterance fit supplies reconstruction evidence without a replacement weight file.
2. Resolve both Hub repositories to commit hashes and record the target path, byte count and SHA-256. For the Talker output projection the deployed path is `speech/talker220/model.safetensors` in both Phosphor and Phosphor Prism. The default voice conditioning has its own file under `speech/voices/`.
3. Use `fit_shared_talker.py stage` with the pinned audit, fit summary, base model directory, and trained arm. Stage the merged safetensors file under the same relative path in a review directory. Keep the training delta and its optimizer checkpoint separately. Verify complete tensor names, shapes, dtypes and byte hashes against the exact Hub base, and list which tensors changed.
4. Freeze a matched panel with plain speech, questions, narrow emphasis, the opening breath before a short acknowledgment, and the other native cues relevant to the change. Run `fit_shared_talker.py capture` for stock and candidate with the same original Talker, pinned clone, seed, locale, decoder and cue settings. Record the model hashes, panel digest, generated WAV hashes and exact replay checks. Keep the staged package and generation outputs in distinct directories.
5. Use `score_shared_talker.py` on the paired outputs to retain the transcribed words, word edits, voice similarity and duration. Inspect missing openings, trailing words, cue placement and unusually long playback. Play the original output audio at unity stream gain. For formal review use `prepare_talker_blind_review.py` with the order key kept outside the listening page.
6. Record the operator's promotion decision and check the deployed microphone, response, selected voice and speaker when applying a candidate. On approval, publish only the chosen file against the recorded base revisions. Read the resulting revisions and download both files again to check their checksums. A component audition and a live deployment measurement have different scopes.

The December 10 review staged the December 6 word-aligned projection as a full Talker file. It changed only `out.weight` and matched the stock byte size. The stock revisions, package, and eight-pair test are retained in the [review receipt](/eval/fine-tuning-suite/sophon-voice/receipts/voice-release-review.hic11vag/package-comparison.json). Promotion is pending operator review.
