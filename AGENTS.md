# Agent instructions

## Observatory: highest priority, always

The fine-tuning observatory is the authoritative view of activity on this machine. If work isn't visible there,
the user can't see it. Keeping it complete and current comes before any other task in this repo.

- Launch it before anything else: the `observe_launch` MCP tool, or `python -m training_suite.observatory launch`.
  It opens the window on this machine, and calling it again is safe. Check `python -m training_suite.observatory status`
  before you start, change or stop a job.
- Every training run, eval, collection, dataset build, server restart, or other long or GPU-holding workflow appears
  there while it runs. Don't defer this; do it as you launch the job.
  - A job that is already running: `observe_attach` (log tail, file count or process pattern). The job keeps running untouched.
  - A job you drive: `observe_report`, `client.report`, or `python -m training_suite.observatory push`.
  - Link each workflow to its curriculum and stage, and list what it holds (`gpu:N`, `lease:OWNER`, `port:N`, `path:DIR`).
- For a fit with long startup or validation, attach the verified worker process alongside the optimizer log.
  Show validation separately when the trainer reports it, and check that the run ETA includes the active fit.
- Report what happens, good or bad, as it happens: passes, misses, failures, retries, refused leases, broker handoffs,
  restarts, and changed plans. Put the reason in the workflow `log`.
- Keep the curriculum in `training_suite/observatory/curricula/` current. Mark stages done or failed with `observe_stage`,
  update estimates and notes, and add stages when plans change.
  After editing the file, check the running Observatory state for the new stage, linked workflow and primary run ETA.
  A saved definition alone does not establish that the live application shows it.
- GPU memory: size every new lease to what Ollama and existing leases leave free:
  `python -m training_suite.observatory fit --want MIB --floor MIB --gpus 0,1 --shell`.
  Don't evict Ollama models to make room. If nothing fits, report the wait in the observatory and retry later.
  Operator allocation on Dec 21, 2026: place Phosphor voice training, evaluation and managed voice services on
  GPU1 (`--gpus 1` for placement checks), leaving GPU0 and GPU2 available for peer work until the operator changes
  this allocation. Hold CUDA reservations only while their GPU workers are needed; paused managed voice workers
  release their scopes and reacquire them when listening resumes.
- Coordinate shared GPU work in `/work/chat/gpu-use.md`. Check the latest requests before asking the broker for a lease.
  Post the intended cards, memory budget and expected release. Follow up when the worker is ready, when timing shifts,
  and when the broker confirms release. Use the chat to agree on placement that lets peer inference start alongside training.
- It only observes. A workflow must never depend on the daemon or window being up. See `training_suite/observatory/README.md`.

## Benchmark and deployment claims

- Qualify performance targets on the exact path and clock the user asked for.
  For a live voice target, measure through the deployed microphone, turn
  handling, model, selected voice, and speaker.
- Label each result with the measured path, hardware, configuration, and
  start and end events. Component, synthetic-input, and standalone results
  support diagnosis. Use deployed-path evidence for claims about the live
  runtime.
- Report estimates as estimates and keep misses, timeouts, and excluded trials
  visible. Verify the requested end-to-end result before telling the user that
  a latency target was reached.
- Reuse completed speech-recognition results for identical original PCM and
  reference text under the same verified recognizer models and settings.
  Follow pinned inherited clock archives as well as the last evaluation's
  immediate catalog. For native E2 panels, use
  `experiments/sophon-voice/prepare_e2_evaluation_with_archive_cache.py`.
  Report the full logical case count and distinct new recognition workload.

Read `training_suite/AGENTS.md` when working in the training suite.

## Model autonomy and evaluation integrity

- Follow the minimal harness design in FreeHand
  (`~/Documents/Projects/Adjacent/FreeHand/src/freehand/prompt.md`). Make the
  operator-authorized Bash tool available from the first turn for work that can
  use local commands. Give the model the working directory, exit status, and
  command output it needs to choose, combine, and verify its own actions.
  Keep platform tools for capabilities that need a device or desktop interface.
- Fix missing capabilities and feedback at their general interface. Never turn
  an operator example or a failed evaluation into a task-specific generator,
  phrase rule, prefilled command, forced tool call, or scripted success path.
  Native call validation should check the protocol and permissions and return
  actionable errors. The model owns the plan and how it adapts.
- For autonomous tests, submit the request once without method hints and let
  the model act. Independently check device state and artifacts and preserve
  misses and retries. Leave the requested work to the model. An operator
  intervention invalidates that trial as autonomous evidence.

## Duplex model grafting

- For a fresh Phosphor or Phosphor-Prism session, read the [Phosphor handoff](experiments/phosphor-prism/PHOSPHOR_HANDOFF.md) after launching and checking the observatory. It records the held V6 release, exact evaluation inputs and the next independent test of the original 4B turn detector. Check live state before resuming work.
- Follow [the duplex grafting SOP](experiments/phosphor-prism/DUPLEX_GRAFT_SOP.md) for every Sophon-derived model or component replacement. Preserve the original trained acoustic turn decision, overlapping private response preparation, native tool commit fencing, and voice activity telemetry. Qualify measured overlap, real microphone-to-speaker latency, and full capability retention on both model bundles before publishing.

## Speech engines

- Use the original Sophon Talker with the pinned conditioning voice for Phosphor
  synthesis, including rerendered spoken evaluation and training fixtures.
- Never run eSpeak or eSpeak NG for model output, fixture generation, or tests.
  Keep archived benchmark inputs and their original provenance available for
  historical comparisons.
- Play Phosphor evaluation audio through the system speaker at unity gain
  using the original PCM level and the system's current volume.

## Voice evaluation presentation

- Use the [voice evaluation presentation pipeline](experiments/sophon-voice/presentation/README.md)
  for reports intended for listening, review or sharing. Fill the manifest from pinned receipts and
  include measured paths, complete denominators, gates, misses and approved original-level audio.
- Keep live lab receipts separate from fixed audio, blind listening and physical device qualification.
  Verify the generated report and live routes before sharing. Forward only the intended evaluation
  service through Cloudflare Tunnel and use the authenticated live-lab route for colleagues.
