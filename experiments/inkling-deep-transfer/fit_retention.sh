#!/usr/bin/env bash
# Fit the separately specified reasoning-preservation objective on verified replay.
set -euo pipefail
if [[ $# != 7 ]]; then
  printf 'Usage: %s RUN BASE_STORE ORIGINAL_CHECKPOINT LLAMA_SOURCE RELATION_PYTHON BENCHMARK_ROOT XR_BINARY\n' "$0" >&2
  exit 2
fi
run=$(realpath "$1")
experiment=$(dirname -- "$(realpath "$0")")
fit="$run/retention/fit"
replay="$run/retention/stock-replay.jsonl"
scope=${INKLING_DEEP_EVAL_GPU:?Set the broker-managed GPU UUID}
mkdir -p "$fit" "$run/retention/qualification"
test -s "$replay"
jq -e -s '([.[1:][]|select(.accepted)]|length)>=12 and (length==113)' "$replay" > /dev/null
docker gpu discover | jq -c '{warnings,leases:[.active_leases[]|{owner,gpu_uuids,requested_mib}],gpu_health}' > "$fit/gpu.json"
jq -e '.gpu_health.admission_blocked == false' "$fit/gpu.json" >/dev/null
export PYTHONPATH="$run/python-overlay${PYTHONPATH:+:$PYTHONPATH}"
export PYTORCH_ALLOC_CONF=expandable_segments:True
export INKLING_RETENTION_READY="$fit/ready"
broker=/usr/local/libexec/ollama-unify-gpu-negotiator
"$broker" run --owner inkling-deep-retention-fit --gpu "$scope" --vram-mib 55000 \
  --expected-duration 5400 --justification 'Preserve stock reasoning while learning independently verified completions' \
  --ready-timeout 260 --ready-command 'test -f "$INKLING_RETENTION_READY"' \
  -- "$5" -u "$experiment/train.py" --checkpoint "$3" --corpus "$run/corpus" \
  --agent-receipts "$run/sources/swesmith-tool-0.parquet" --reasoning-replay "$replay" --retention-weight 2.0 \
  --output "$fit" --ready "$fit/ready" --context 1536 --lr 0.00012 > "$fit/train.log" 2>&1
export INKLING_DEEP_FIT_PATH="$fit" INKLING_DEEP_OUTPUT="$run/retention/qualification"
export INKLING_DEEP_TAG=deep-reasoning INKLING_DEEP_DEV_ONLY=1 INKLING_DEEP_DEV_LIMIT=23
exec "$experiment/qualify.sh" "$@"
