# Agent instructions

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

## Observatory

- At the start of any work in this repo, launch the observatory with the `observe_launch` MCP tool or
  `python -m training_suite.observatory launch`. It opens a window on this machine and is safe to call again.
- Make every training, eval, collection, dataset build or other long workflow visible there:
  - For a job that is already running, use `observe_attach` (a log tail, file count or process pattern), so it
    keeps running untouched.
  - Otherwise, report states with `observe_report`, `client.report` or `python -m training_suite.observatory push`.
  - Link each workflow to its curriculum and stage, and list what it holds (`gpu:N`, `lease:OWNER`, `port:N`).
- Keep the curriculum in `training_suite/observatory/curricula/` current: mark stages done or failed with
  `observe_stage`, and add new stages as plans change. Report misses and failures as they happen.
- The observatory only observes. Never make a workflow depend on it. See `training_suite/observatory/README.md`.

Read `training_suite/AGENTS.md` when working in the training suite.

## Speech engines

- Use the original Sophon Talker with the pinned conditioning voice for Phosphor
  synthesis, including rerendered spoken evaluation and training fixtures.
- Never run eSpeak or eSpeak NG for model output, fixture generation, or tests.
  Keep archived benchmark inputs and their original provenance available for
  historical comparisons.
- Play Phosphor evaluation audio through the system speaker at unity gain
  using the original PCM level and the system's current volume.
