#!/usr/bin/env bash
# Run a development-selected native adapter against the locked benchmark cohorts.
set -euo pipefail
if [[ $# != 7 ]]; then
  printf 'Usage: %s RUN BASE_STORE ORIGINAL_CHECKPOINT LLAMA_SOURCE RELATION_PYTHON BENCHMARK_ROOT XR_BINARY\n' "$0" >&2
  exit 2
fi
run=$(realpath "$1")
base_store=$(realpath "$2")
original=$(realpath "$3")
llama=$(realpath "$4")
rel_python=$(realpath "$5")
standard=$(realpath "$6")
binary=$(realpath "$7")
experiment=$(dirname -- "$(realpath "$0")")
eval_python="$standard/venv/bin/python"
fit="$run/fit/phase1"
cohort="$run/cohort.json"
output="$run/qualification"
test_store="$run/test-store"
candidate=robit/inkling-2-mini:deep-coda
host="${INKLING_DEEP_API_HOST:-127.0.0.1:11476}"
stock_host="${INKLING_DEEP_STOCK_HOST:-127.0.0.1:11469}"
scope=${INKLING_DEEP_EVAL_GPU:?Set the negotiated GPU UUID for candidate inference}
mkdir -p "$output"
test -s "$fit/epoch-02/receipt.json"

# Freeze the chosen checkpoint and its manifest before any held-out candidate call.
python3 "$experiment/select_checkpoint.py" "$fit" "$cohort" "$output/selected.json"
selected=$(jq -er '.checkpoint' "$output/selected.json")
"$rel_python" "$llama/convert_lora_to_gguf.py" --base "$original" \
  --outtype f16 --outfile "$output/deep-coda.gguf" "$selected" > "$output/conversion.log" 2>&1
python3 "$experiment/import_checkpoint.py" "$base_store" "$test_store" "$output/deep-coda.gguf" > "$output/staged.json"

docker gpu discover | jq -c '{warnings,leases:[.active_leases[]|{owner,gpu_uuids,requested_mib}],gpu_health}' > "$output/reservation.json"
jq -e '.gpu_health.admission_blocked == false' "$output/reservation.json" >/dev/null
export OLLAMA_HOST="$host" OLLAMA_MODELS="$test_store" OLLAMA_NOPRUNE=1 OLLAMA_NO_CLOUD=1
export OLLAMA_NUM_PARALLEL=1 OLLAMA_MAX_LOADED_MODELS=1
export INKLING_DEEP_READINESS_MODEL=robit/inkling-2-mini:deep-zero

# Use the broker executable directly so process-group termination reaches the wrapper.
broker=/usr/local/libexec/ollama-unify-gpu-negotiator
"$broker" run --owner inkling-deep-native-qualification --gpu "$scope" --vram-mib 18500 \
  --justification "Matched coding, grid and Harbor inference on the frozen IQ3_XS model" \
  --expected-duration 14400 --ready-timeout 200 \
  --ready-command 'curl --retry 12 --retry-connrefused -fsS --max-time 120 -H "Content-Type: application/json" -d "{\"model\":\"$INKLING_DEEP_READINESS_MODEL\",\"keep_alive\":\"5m\",\"options\":{\"num_ctx\":8192}}" "http://$OLLAMA_HOST/api/generate" | jq -e ".done_reason == \"load\""' \
  -- "$binary" serve > "$output/runner.log" 2>&1 &
owned=$!
cleanup() {
  if kill -0 "$owned" 2>/dev/null; then
    kill -TERM "$owned"
    wait "$owned" || true
  fi
}
trap cleanup EXIT
trap 'exit 130' INT TERM
for attempt in $(seq 1 55); do
  if curl -fsS --max-time 3 "http://$host/api/tags" >/dev/null 2>&1; then break; fi
  kill -0 "$owned"
  sleep 3
done
"$eval_python" "$experiment/smoke.py" "http://$stock_host" "http://$host" "$candidate" "$output/smoke.json"

"$eval_python" "$experiment/eval.py" run "$cohort" "$output/coding.jsonl" \
  --url "http://$host" --model "$candidate" > "$output/coding.log" 2>&1
"$eval_python" "$experiment/eval.py" run "$cohort" "$output/arc.jsonl" \
  --suite arc --arc "$standard/ARC-AGI-2" --url "http://$host" --model "$candidate" > "$output/arc.log" 2>&1
export INKLING_HARBOR_SUBNET=${INKLING_HARBOR_SUBNET:-198.19.120.16/28}
"$experiment/terminal.sh" "$cohort" "$standard/terminal-bench-2" "$output/harbor" inkling-adapted \
  "http://$host" "$candidate" > "$output/terminal.log" 2>&1
