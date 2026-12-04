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

Read `training_suite/AGENTS.md` when working in the training suite.
