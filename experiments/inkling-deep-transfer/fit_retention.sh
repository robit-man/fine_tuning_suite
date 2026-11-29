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
extra=()
if [[ -s "$run/retention/qwen-training-rescue-extended.jsonl" ]] &&
   jq -e -s '([.[1:][]|select(.accepted)]|length)>0' "$run/retention/qwen-training-rescue-extended.jsonl" >/dev/null; then
  python3 - "$run/retention/qwen-training-rescue-extended.jsonl" "$fit/qwen-replay-frozen.jsonl" <<'PYFREEZE'
import json
from pathlib import Path
import sys
source, destination = map(Path, sys.argv[1:])
rows = [line for line in source.read_bytes().splitlines(keepends=True) if line.endswith(b"\n")]
for row in rows:
    json.loads(row)
destination.write_bytes(b"".join(rows))
PYFREEZE
  extra+=(--additional-replay "$fit/qwen-replay-frozen.jsonl")
fi
broker=/usr/local/libexec/ollama-unify-gpu-negotiator
for attempt in $(seq 1 10); do
  if "$broker" run --owner inkling-deep-retention-fit --gpu "$scope" --vram-mib 55000 \
  --expected-duration 5400 --justification 'Preserve stock reasoning while learning independently verified completions' \
  --ready-timeout 260 --ready-command 'test -f "$INKLING_RETENTION_READY"' \
  -- "$5" -u "$experiment/train.py" --checkpoint "$3" --corpus "$run/corpus" \
  --agent-receipts "$run/sources/swesmith-tool-0.parquet" --reasoning-replay "$replay" --retention-weight 2.0 "${extra[@]}" \
  --output "$fit" --ready "$fit/ready" --context 1536 --lr 0.00012 > "$fit/attempt-$attempt.log" 2>&1; then
    cp -- "$fit/attempt-$attempt.log" "$fit/train.log"
    break
  fi
  if [[ -e "$fit/ready" ]] ||
     ! rg -qi 'insufficient VRAM|scope.*(waiting|reserved)|temporar' "$fit/attempt-$attempt.log"; then
    cp -- "$fit/attempt-$attempt.log" "$fit/train.log"
    exit 1
  fi
  sleep 20
done
test -s "$fit/epoch-02/receipt.json"
export INKLING_DEEP_FIT_PATH="$fit" INKLING_DEEP_OUTPUT="$run/retention/qualification"
export INKLING_DEEP_TAG=deep-reasoning INKLING_DEEP_DEV_ONLY=1 INKLING_DEEP_DEV_LIMIT=23
export INKLING_DEEP_EXEC_SELECTION=1
exec "$experiment/qualify.sh" "$@"
