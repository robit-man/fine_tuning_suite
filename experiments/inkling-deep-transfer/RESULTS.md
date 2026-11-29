# First deep-transfer fit

The first adapter failed the coding acceptance gate on the sealed cohort.
All 384 requests completed and were scored through EvalPlus 0.3.1. Both
arms used the same three-pass IQ3_XS weights, model settings, and output
budget.

| Suite | Stock | Adapted | Paired delta | Discordant wins / losses | Exact two-sided p |
| --- | ---: | ---: | ---: | ---: | ---: |
| HumanEval+ | 74/96 | 61/96 | −13.54 pp | 7 / 20 | 0.0192 |
| MBPP+ | 74/96 | 60/96 | −14.58 pp | 2 / 16 | 0.00131 |

The first fit completed two epochs of verified completions and actions.
It used 311 code, 194 agent and 185 training-grid examples, with 230
optimizer updates. The independently split development loss went from
0.894 stock to 0.344 after epoch 1 and 0.338 after epoch 2. The selection
was frozen before native evaluation. A100 zero-delta chat matched stock
on both controls, and the final LoRA exported all 24 coda projections.
Stock and adapted executable development scores were both 6/8 code and
0/8 grids.

## Generation behavior

| Suite | Median generated tokens stock | Adapted | Median tokens outside visible content stock | Adapted |
| --- | ---: | ---: | ---: | ---: |
| HumanEval+ | 485 | 59.5 | 300.5 | 4 |
| MBPP+ | 230.5 | 36.5 | 181.5 | 4 |

Outside-visible counts subtract tokenized API content from generated
channel totals. They include reasoning and protocol overhead. The large
drop is consistent with the assistant-target loss teaching a shortcut
into the final answer. The visible answers also became shorter on
HumanEval+. This accounting does not establish a causal explanation
for each failure.

On the 20 HumanEval+ tasks stock passed and the adapter missed, the median
generation fell from 495 to 49 tokens. All 20 adapted responses ended with
`done_reason=stop`. On `HumanEval/1`, which asks for separation of groups
of nested parentheses, the adapted function returned a constant list
without reading its argument. This failure is visible in the paired raw
responses and was caught by the executable tests.

Qualification of the first adapter stopped after the decisive coding
regression. The ARC run is partial, and the adapted Terminal-Bench
cohort was not run. The comparison cannot be treated as an ARC or
agentic result.

The continuation experiment learns from reasoning attached to stock
completions that pass their training fixtures. It masks hard routing
targets and uses stock-distribution matching at the response entrance
and selected reasoning positions. These changes target preservation of
useful computation while learning executable outputs and actions.
Separate development results will determine whether the second
candidate is fit for a fresh confirmation cohort.

[Paired scores](evidence/first-fit/coding-stage-paired.json) ·
[Token accounting](evidence/first-fit/token-accounting.json) ·
[Checkpoint selection](evidence/first-fit/selected.json)

## Reasoning-retention checkpoints

The retention fit started from stock and completed 230 updates. It used
55 accepted stock reasoning replays and two accepted alternate-teacher
replays from APPS training examples. The native XR runner loaded both
epochs against the same IQ3_XS backbone. Executed development fixtures
determined selection before the independent gate.

| Arm | Coding screen | Grid screen | Median coding reasoning characters |
| --- | ---: | ---: | ---: |
| Stock | 6/8 | 0/8 | 1,136 |
| Retention epoch 1 | 5/8 | 0/8 | 1,168 |
| Retention epoch 2 | 5/8 | 0/8 | 835 |

An exact tie on execution scores selected epoch 1 by the predeclared
rule. Its checkpoint hash is
`a736f6d4300f7754d0a4e09b3563b7a7aff55bb8a0bd8c7220570ba19adda01a`.
In that screen, all three coding failures for epoch 1 and both stock coding
failures used the full generation limit without returning parseable Python.
This behavior differs from the first fit's normal early stops. These screens
are development measurements.

The independent gate completed all 40 native requests. Both models solved
8/15 code fixtures and 0/5 grid fixtures. One stock coding solve became a
miss, and one stock miss became a solve. Median coding reasoning moved from
1,233 to 2,413 characters. The candidate failed the required five-point
development gain and did not enter sealed confirmation.
[Matched development receipts](evidence/retention/development.json)

The repair arm uses 120 training-only feedback examples balanced across
four mutations. A median of eight test inputs verified each repaired
program, and 119 examples fit the training context. It starts from stock
with the verified one-shot reasoning replays and the same grid and tool
mixture. Both epochs matched the stock screen at 6/8 code and 0/8 grid.
Epoch 1 won the score tie-break. In the independent check it solved 5/15
code fixtures against stock's 8/15, with zero paired wins and three paired
losses. Both arms solved 0/5 grid fixtures and all 40 requests completed.
Stock used its generation cap on seven coding misses. The repair arm used
the cap on eight and stopped normally on two. The repair arm failed the
development gate. The candidate confirmation cohort stayed unopened.
[Matched repair-arm receipts](evidence/retention/repair-development.json)

The full first-fit coding scores are the only completed sealed candidate
comparison in this experiment. The stock Terminal-Bench job had completed
9 of 36 trials when the repair gate closed. Neither follow-up entered
sealed evaluation or the longer-horizon candidate harness. The requested
five-point improvement remains unproven.
