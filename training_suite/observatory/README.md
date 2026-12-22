# Fine-tuning observatory

An isolated observation layer for this machine: curricula, workflow progress with time estimates, and GPU, lease
and port use, in a desktop window. Workflows never depend on it. It only reads logs, files and system probes, and
accepts small JSON states. Starting it, stopping it, or losing it changes nothing about a run.

```
python -m training_suite.observatory launch          # daemon + window (idempotent)
python -m training_suite.observatory status          # text summary
```

The daemon listens on `127.0.0.1:7870` (`FTS_OBSERVATORY_PORT`). It keeps its state in
`~/.local/state/fine-tuning-observatory/`, and its MCP server is registered in the repo's `.mcp.json`.

## Plugging a workflow in

There are three ways, and none needs a restart:

1. **Attach to a running job from outside.** Use this for anything already running, or anything you don't want to edit:
   ```
   python -m training_suite.observatory attach '{"workflow": "fit-r1", "type": "regex",
     "path": "/x/fit.log", "pattern": "step (?P<done>\\d+)/(?P<total>\\d+).*loss (?P<loss>[\\d.]+)",
     "process": "[f]it_adapter", "on_exit": "done", "kind": "train", "curriculum": "phosphor-prism-computer-use",
     "stage": "train", "resources": ["gpu:0", "lease:my-lease-owner"]}'
   ```
   Source types:
   - `jsonl`: counts JSON lines. `require` names a key a line must have; `pass_field` counts pass and fail.
   - `regex`: named groups `done`, `total`, `passed`, `failed`, `stage` and `message`; any other group becomes a metric.
   - `glob`: counts the files matching a pattern.
   - `process`: follows liveness only. A matching process refreshes its status once a minute. Progress feeds still age from their last reported progress.

   Set `"complete_on_total": false` when validation or finalization follows the last counted step. The runner should
   report the terminal status after the checks finish. A matching process keeps the workflow active between file updates.
   JSONL and file-count feeds with automatic completion report `done` when they reach their configured total.
   If the process exits before the feed completes, the source reports its configured exit status.
   New count increments from a file source start a pending workflow. Attaching to existing rows backfills the count.
   Give each retry its own workflow ID and log path. When a runner explicitly reports `done` or `failed`, include
   its final counts and resources. The terminal report takes precedence over attached inputs even if a log is later
   reused. A runner resuming that workflow can explicitly report a nonterminal status to accept new source updates.
   Files are read from the start, so the counts include history. In a `process` pattern, bracket one character
   (`[f]it_adapter`) so the pattern doesn't match shells that merely mention it.
2. **Push states.** From Python, use `from training_suite.observatory.client import report`, then
   `report("fit-r1", done=step, total=n, metrics={"loss": x})`. From a shell, use
   `python -m training_suite.observatory push fit-r1 done=12 total=300 metric.loss=0.4`. Either one is a no-op
   when the daemon is down.
3. **Use the MCP tools:** `observe_launch`, `observe_state`, `observe_report`, `observe_attach`,
   `observe_detach`, `observe_stage`, `observe_curriculum` and `observe_forget`.

The first current workflow with visible resources has a thread to its accelerators and listeners. Hover over or focus another
workflow to trace its resources. Broker-backed GPU links appear once the matching lease is in the resource sample.
The live indicator reports delays in resource sampling.

## Curricula

Curricula live in `curricula/*.json`: `id`, `revision`, `title`, `goal`, `targets`, `stages`
(`id`, `title`, `status`, `workflows`, `estimate_minutes`, `note`) and `sources`. A stage's status and ETA come
from its linked workflows. Planned estimates fill in where nothing has been measured yet, and the window labels
them as estimates. The daemon reloads changed definitions on its next 15-second check, including additions at the same
revision. It retains live edits for stages whose definitions did not change. Increase `revision` when publishing a new
curriculum edition. An older revision cannot replace the live edition.
Live stage edits go through
`observe_stage` or `python -m training_suite.observatory stage CURRICULUM STAGE status=done note=...`.
Use `remaining_minutes=12` to revise a running stage's remaining time from now. Set it to zero to clear the revision.
Pair that value with `remaining_workflow=WORKFLOW` when it covers a single workflow. The estimate applies while
that workflow is running and the stage uses live timing again when the estimate expires or the next workflow starts.
If the revision includes an active phase measured from live progress and a later planned phase, report
`measured_remaining_seconds` for the active part. The run count consumes that part before the later estimate.
A curriculum reload preserves that countdown and its note for the same unfinished stage. The note travels with
the estimate while it applies. When the estimate stops applying, the stage shows its own note again.
Use `status=waiting` for an open review or admission gate. Active work still appears under that stage, and
the stage returns to waiting when its workflows finish until a stage report records the gate decision.
When the only unfinished workflow is waiting, the stage retains its full planned duration until a workflow reports running. Unknown admission time makes the curriculum estimate partial.
Use a JSON stage report with `remaining_includes_wait: true` and `remaining_minutes` when the estimate includes both the wait from now and the work that follows. This countdown starts at the time of the report and overlaps other active stages instead of adding their time twice.

Run the placement probe from the Observatory checkout after sourcing a workload's environment. A pinned
environment can change the working directory and cause Python to load an older copy of `training_suite`.
For example, the following command keeps the module lookup on the intended checkout.

```bash
placement=$(cd "$observatory_repo" && python3 -m training_suite.observatory fit --want 63000 --floor 50000 --gpus 2 --shell)
```

Exit status `3` means the budget does not fit. Treat an import failure or another unexpected probe exit as a
supervisor failure and keep its stderr with the run receipt.

Measured ETAs come from a smoothed rate of live increments. The active workflow cards display their measured ETA or the planned revision scoped to that workflow. The run header shows all active curriculum stages. Concurrent stages contribute the longest active estimate to the curriculum clock. When a longer stage estimate covers pending work, the header counts the measured active portion and labels the balance as planned. Estimates for later stages are added separately, and pending work without timing leaves the total partial.

When the first optimizer step follows a long initial validation, record the startup and validation time and start the update clock when steps begin. If a fit already shows the initialization in its update rate, reporting its optimizer unit as `updates` starts a fresh rate while preserving the logged history and update count. Use a workflow-scoped remaining estimate when periodic full validation adds time beyond the measured step rate.

The Prism receipt fit emits separate validation progress in its worker log. The initial validation has `update` equal to zero. Later validation events carry the optimizer update that triggered them. For future validation, report its workflow as `pending` before attaching a regex source to the worker log. Match the relevant update with a pattern such as `^\{"phase": "validation", "update": 0, "done": (?P<done>[0-9]+), "total": (?P<total>[0-9]+)\}`. Keep the optimizer card attached to `steps.jsonl` so validation samples and optimizer updates have separate clocks.

For a fit whose startup or validation can exceed the stale interval, also give the optimizer JSONL source a `process` pattern. Match the exact worker command for that run and verify the match while the process is live. The process heartbeat keeps the workflow active during validation. Use `complete_on_total: false` when the supervisor still needs to seal results after the last update and report the final outcome from the supervisor.

Set `"start_on_progress": true` on phase-specific log attachments that share the fit worker. The phase remains pending until its own first matching entry, then uses the same process heartbeat until it reaches its total or the worker exits. Keep the optimizer attachment active during startup so its loading time stays visible.

Run [the Whisper word audit](../../experiments/sophon-voice/audit_playback_words.py) with `--progress` and attach its log with `^Whisper recordings (?P<done>\d+)/(?P<total>\d+)$`. Add a process pattern for the exact audit worker and set `complete_on_total` to `false` when the workflow also seals the admission receipt. Report `done` after checking the written report and admission. The progress measure uses completed recordings, so it follows the audit even when a recording yields an empty transcript.

For a native Whisper comparison that scores voices in sequence, run [the word-clock observer](../../experiments/sophon-voice/observe_whisper_comparison.py) with `PYTHONPATH="$PWD"` from the suite checkout. Give it the exact supervising unit, the voice bank names in execution order and comparable sealed CPU receipts. It follows CTC and Whisper individually, uses the longer active clock for each voice and adds the queued voice and acoustic sealing estimates. The aggregate count is useful for coverage while the separate clocks determine the forecast.

When the final validation log confirms the optimizer endpoint before the last optimizer row is written, report the verified update count on the running fit. Process heartbeats preserve that report until the source sees new progress.

For a Prism fit with one final validation, use [the forecast observer](../../experiments/sophon-voice/observe_prism_fit_remaining.py) with the fit workflow, final validation workflow and supervisor unit. Give it the forecast journal from a previous matched run as the validation timing reference. It keeps the optimizer estimate until the validation log supplies a case count, then switches to live validation timing once enough cases have finished. Save its journal alongside the worker receipt.

The window shows one curriculum and its workflows at a time. It follows active training and GPU-backed qualification before other ongoing work, then idle curricula. The arrows and run selector navigate the individual runs; **Live run** resumes automatic selection. Unlinked activity is accessible under Other workflows. Current work, waiting work, stages, workflow history and feeds are individually paged, with search for the large archives. Current work receives a fixed-size fading status dot. Estimated durations include seconds, and measured and planned time remain separately identified.

The desktop view uses `GET /api/dashboard`, which accepts `run`, zero-based page numbers (`current`, `waiting`, `stages`, `history`, `feeds`), and section search strings (`stages_q`, `history_q`, `feeds_q`). Only the selected run's bounded pages and resource claims are needed for rendering. The complete `/api/state` and `/api/stream` interfaces remain available for agents and integrations. The public evaluation mirror supports the same paged view after filtering its shareable state. The page makes one bounded request at a time, automatically retries failures, and keeps the last received data visible with an explicit connection notice. The desktop window reloads if the embedded web process terminates.

On December 21, 2026, the archive had more than 6,300 workflows and 1,400 voice stages. Repeatedly creating every historical card, including those in collapsed sections, caused WebKit memory exhaustion. History and stage pagination, lazy section rendering, and a compact live response now keep that archive navigable without recreating it in the desktop browser.

On December 10, 2026, the completed Prism computer-use curriculum appeared above active Phosphor voice training. The first fix put the active run first and left the completed block visible. Run pagination now gives each campaign its own page.

## GPU memory, the broker and Ollama

The Accelerators panel splits each GPU's memory into broker leases (colored by the workflow that holds them),
Ollama models loaded without a lease (purple hatching), and other unleased use (gray hatching). It also shows
**left for new work**, the estimate after accounting for physical free memory, outstanding lease and Ollama lane
reservations, live broker limits, and a 1 GiB margin. The Broker & Ollama panel
lists handoff requests, the resume queue, quarantine, holds, and a log of models loading and leases changing.

Size each new lease to that room to preserve resident Ollama lanes and existing reservations:

```bash
eval "$(python -m training_suite.observatory fit --want 60000 --floor 32000 --gpus 0,1 --shell)"
# FIT_INDEX, FIT_UUID, FIT_MIB; exit 3 when no GPU reaches the floor
```

The `observe_fit` MCP tool does the same. Neither needs the daemon.

## How the time to goal is computed

- **Measured**: a stage with a running workflow that reports `done` and `total` gets an ETA from its timed increments,
  after two of them. Until five, the window marks it *early*. Feed attachments backfill completed work without counting
  it toward the rate. A workflow starts fresh samples when it leaves a queue or pause, or when its progress unit changes.
  Reattaching a finished feed preserves its last activity time so earlier work stays in its place in history.
  Reattaching the same live source at the same count preserves its progress history and ETA.
  When some concurrent workflows have no rate yet, the measured ETA is partial. A longer planned stage estimate
  still applies until the rest of its work supplies timing.
- **Planned**: a stage with no measured rate counts its `estimate_minutes`. While it runs, the time it has already
  run is subtracted, and it shows *over estimate* once that runs out. Stages that haven't started don't shrink.
  A failed stage needs a recovery plan before contributing to the remaining time.
- **Revised**: a running stage with a reported `remaining_minutes` counts down from the time of that report. A waiting stage with a queue-inclusive revision does the same.
  Use it to cover the whole stage when measured workflow ETAs cover only individual steps.
- The hero shows both parts. When nothing in the curriculum is running, it says **clock stopped**, because only running stages and explicit queue-inclusive revisions move it. A `server` workflow (a decoder, a site) doesn't count as progress.
- A stage links the workflows it lists, plus every workflow that reports its `curriculum` and `stage`.

## Feeds

The Feeds table lists every workflow, how it reaches the window (`attached jsonl PATH · while PATTERN`, or `push`),
its curriculum and stage, and how long ago its last state arrived. A running workflow that has been quiet for 10 minutes
is flagged. A report's log line is `message` (`log` and `note` also work). Keys the store doesn't know come back as
`ignored`, and the CLI prints a warning, so nothing is dropped silently.

## Local voice checkpoint audition

The Phosphor voice run includes **Checkpoint audition** immediately below current work. Use the Audition button in the run navigation to open it. The panel finds the most recent evidence-sealed native HiFT correction fit or actual interim optimizer snapshot in `/eval/fine-tuning-suite/sophon-voice/receipts` (override with `FTS_VOICE_RECEIPTS`). Its original model and audit, correction SHA-256, recorded update count, allowed strengths and available fitting decision are resolved from the fit receipts. New compatible sealed fits and interim snapshots appear automatically. A final fit supersedes its own interim snapshots. A candidate that misses qualification is labeled accordingly, and sample playback does not change its release status.

Enter short text, choose the native delivery control and intensity, select the registered correction strength (zero requests the original uncorrected native decoder), and optionally enter a seed to repeat the request. Native point and span markup can also be placed directly in the text. Each request runs `experiments/sophon-voice/generate_checkpoint_audition.py` in the original audited Sophon environment, with the pinned default voice and optional existing learned affect controls. The trained native correction is installed at the HiFT convolution, and its invocation count is captured. The generated 24 kHz mono PCM16 WAV retains its original level; the browser player uses unity gain and current system volume. Sample requests and receipts are private in the Observatory state directory under `auditions/` and retain the exact original WAV digest, seed, conditioning pin, selected strength and checkpoint SHA-256.

A detached, on-demand worker obtains a bounded scope on GPU1 using the broker and Observatory fit helpers, makes admission and generation visible in Current work, then verifies release before reporting the sample ready. No model remains loaded for audition playback. The standard native interpreter can be overridden with `FTS_VOICE_NATIVE_PYTHON`; the pinned source checkout can be selected with `FTS_SOPHON_SOURCE`. This renderer accepts sealed native HiFT context-correction checkpoints with the registered geometry and audit; other acoustic architectures require their corresponding audited inference adapter. The local panel retains recent samples for playback. It is hidden in the public training mirror, which continues to show the filtered training state.
