# Claude instructions

Read and follow `AGENTS.md`. Its first section, **Observatory: highest priority, always**, applies to every session
in this repo:

1. Launch the fine-tuning observatory first, with `observe_launch` or `python -m training_suite.observatory launch`.
2. Make every workflow you start, attach to, restart or stop visible there, linked to its curriculum stage and the
   resources it holds. Report failures and changed plans as they happen.
3. Size GPU leases with `python -m training_suite.observatory fit` to what Ollama and other leases leave free.
4. Keep the observatory observe-only. No workflow may depend on it.

@AGENTS.md
