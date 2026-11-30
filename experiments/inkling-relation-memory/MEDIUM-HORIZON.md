# Working memory on software tasks

This pilot tests whether offering task-local graph lookup changes how stock
Inkling handles a software task. The graph holds deployment facts supplied
to both arms. The memory arm can query those facts as a typed tool. Source
inspection, file edits, and visible checks are available to both arms.

| Task | Deliverable | Independent acceptance |
| --- | --- | --- |
| Next.js dashboard | Interactive sales chart showing paid totals by day and region | Build a static Next.js export, load it in Chromium, change regions with Playwright, and check the data and visible bar widths against a fresh sales dataset |
| Inventory ETL | Deduplicated stock balances with posted, pending, and void events | Execute the real entry point against six input batches, including duplicate IDs, cancellations, and empty input |
| SQLite reporting | One row per team with device and current alert counts | Run the SQL against four databases including timestamp ties, teams without devices, and devices without readings |

After the first edit in either routed task, the harness changes the actual
entry point and issues the same platform correction in both arms. The
working memory snapshot advances with that correction. Subsequent decisions
are scored only after the model has received the correction. The SQLite task
has a stable entry point and supplies a control for unnecessary memory calls.
Edits to the inactive implementation are rejected in both arms.

Both arms use the same stock model, seed, ten native chat rounds, and
8,500 generated tokens per project. A request can spend up to 2,400 tokens.
Each arm runs alone against a warm model. The first arm alternates by task.
Candidate code runs in a separate unprivileged filesystem and network
namespace. The harness exposes neither the reference implementations nor
the held-out acceptance checks as tools. Correctness uses the final project
and a fresh verifier. The report also records the first edit after a route
change, time to that edit, inactive edits, and actual memory calls. The
sample estimates behavior on the three fixtures.

## Reproduce

Prepare a directory with the pinned dependencies and a compatible Chromium
headless executable. The run uses the existing broker on port 11434.

```sh
mkdir "$RUN/node"
printf '%s\n' '{"private":true,"dependencies":{"next":"14.2.35","react":"18.3.1","react-dom":"18.3.1","playwright-core":"1.65.1"}}' > "$RUN/node/package.json"
npm --prefix "$RUN/node" install --offline --ignore-scripts --no-audit --no-fund
BENCH=experiments/inkling-relation-memory/medium_horizon.py
python "$BENCH" "$RUN/fixture-check" --node-env "$RUN/node" --browser "$CHROMIUM" --verify-fixtures
python "$BENCH" "$RUN/matched" --node-env "$RUN/node" --browser "$CHROMIUM"
```

The fixture preflight requires the scaffold to fail and the independent
reference solution to pass for every evaluated project.

## Measured results

The scored run used an isolated, warm A100 runner with Ollama 0.40.19-xr
after the public broker timed out before either agent received a reply.
Both arms ran the same IQ3_XS base and the same project briefs. The lower
1,024-token pilot terminated both dashboard implementations partway through
generation. Its inventory agents also wrote both implementations before the
route change. The scored run raised the matched cap and enforced active-file
edits. These two changes apply to both arms.

| Task | Stock acceptance | Memory offered | Stock time | Memory offered time |
| --- | --- | --- | ---: | ---: |
| Next.js dashboard | Failed browser chart check | Failed browser chart check | 79.6 s | 78.8 s |
| Inventory ETL | 6/6 input batches | 6/6 input batches | 40.1 s | 41.8 s |
| SQLite report | 4/4 input databases | 4/4 input databases | 30.4 s | 38.1 s |

Both dashboard builds rendered labels and totals, but their empty bar
elements had width and zero height. Both repeated the visible browser
check without repairing that failure. Both arms initially tried to edit
an inactive file after each route change. The first correct dashboard
edit after the correction came at 20.4 s stock and 26.2 s with memory
offered. The inventory equivalents were 16.6 s and 17.9 s.

Each arm passed 2/3 projects. The memory-offered arm made zero lookup
calls in the entire run. This tests the effect of exposing working memory
to a coding agent. Improvement when an agent actually uses a lookup
remains unmeasured. [Manifests and measured receipts](evidence/medium-horizon/)
