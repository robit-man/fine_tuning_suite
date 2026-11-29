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
fit="${INKLING_DEEP_FIT_PATH:-$run/fit/phase1}"
cohort="${INKLING_DEEP_COHORT:-$run/cohort.json}"
baseline="${INKLING_DEEP_BASELINE:-$run/baseline}"
stock_harbor="${INKLING_DEEP_STOCK_HARBOR:-$run/baseline/harbor/inkling-stock-ipam}"
output="${INKLING_DEEP_OUTPUT:-$run/qualification}"
test_store="$run/test-store"
tag=${INKLING_DEEP_TAG:-deep-coda}
candidate="robit/inkling-2-mini:$tag"
host="${INKLING_DEEP_API_HOST:-127.0.0.1:11476}"
stock_host="${INKLING_DEEP_STOCK_HOST:-127.0.0.1:11469}"
scope=${INKLING_DEEP_EVAL_GPU:?Set the negotiated GPU UUID for candidate inference}
mkdir -p "$output"
test -s "$fit/epoch-02/receipt.json"

selection_default=0
if [[ "$tag" == deep-reasoning ]]; then selection_default=1; fi
exec_selection=${INKLING_DEEP_EXEC_SELECTION:-$selection_default}
resume_dev=${INKLING_DEEP_RESUME_DEVELOPMENT:-0}
suffix_log=""
if [[ "$resume_dev" == 1 ]]; then
  test "$exec_selection" == 1
  test "${INKLING_DEEP_DEV_ONLY:-0}" == 1
  test ! -e "$output/dev-executable.json"
  winner=$(jq -er '.selected_epoch | select(.==1 or .==2)' "$output/selected.json")
  printf -v suffix '%02d' "$winner"
  expected=$(jq -er '.screen_candidate_digest' "$output/selected.json")
  staged_manifest="$test_store/manifests-v2/ollama.com/robit/inkling-2-mini/$tag-e$suffix"
  test "$(sha256sum "$staged_manifest" | cut -d' ' -f1)" == "$expected"
  candidate="robit/inkling-2-mini:$tag-e$suffix"
  suffix_log="-resume"
elif [[ "$exec_selection" == 1 ]]; then
  for epoch in 01 02; do
    "$rel_python" "$llama/convert_lora_to_gguf.py" --base "$original" \
      --outtype f16 --outfile "$output/epoch-$epoch.gguf" "$fit/epoch-$epoch" \
      > "$output/conversion-$epoch.log" 2>&1
    python3 "$experiment/import_checkpoint.py" "$base_store" "$test_store" "$output/epoch-$epoch.gguf" \
      --tag "$tag-e$epoch" > "$output/staged-$epoch.json"
  done
  candidate="robit/inkling-2-mini:$tag-e01"
else
  # A follow-up confirmation reuses the development-selected identity.
  selected_artifact="$run/retention/qualification/selected.json"
  if [[ "$tag" == deep-repair-confirm ]]; then selected_artifact="$run/repair-transfer/qualification/selected.json"; fi
  if [[ "$tag" == deep-reasoning-confirm || "$tag" == deep-repair-confirm ]]; then
    test -s "$selected_artifact"
    selected=$(jq -er '.checkpoint' "$selected_artifact")
    expected=$(jq -er '.checkpoint_sha256' "$selected_artifact")
    test "$(sha256sum "$selected/adapter_model.safetensors" | cut -d' ' -f1)" == "$expected"
    cp -- "$selected_artifact" "$output/selected.json"
  else
    python3 "$experiment/select_checkpoint.py" "$fit" "$cohort" "$output/selected.json"
    selected=$(jq -er '.checkpoint' "$output/selected.json")
  fi
  "$rel_python" "$llama/convert_lora_to_gguf.py" --base "$original" \
    --outtype f16 --outfile "$output/deep-coda.gguf" "$selected" > "$output/conversion.log" 2>&1
  python3 "$experiment/import_checkpoint.py" "$base_store" "$test_store" "$output/deep-coda.gguf" \
    --tag "$tag" > "$output/staged.json"
fi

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
  -- "$binary" serve > "$output/runner$suffix_log.log" 2>&1 &
owned=$!
cleanup() {
  if ! kill -0 "$owned" 2>/dev/null; then return; fi
  # Let the broker observe its workload's exit so it can release cleanly.
  local daemon child executable
  while read -r daemon; do
    [[ -n "$daemon" ]] || continue
    executable=$(readlink -f "/proc/$daemon/exe" 2>/dev/null || true)
    [[ "$executable" == "$binary" ]] || continue
    while read -r child; do
      [[ -n "$child" ]] || continue
      executable=$(readlink -f "/proc/$child/exe" 2>/dev/null || true)
      if [[ "${executable##*/}" == llama-server ]]; then
        kill -TERM "$child" 2>/dev/null || true
      fi
    done < <(pgrep -P "$daemon" || true)
    kill -TERM "$daemon" 2>/dev/null || true
    wait "$owned" || true
    return
  done < <(pgrep -P "$owned" || true)
  kill -TERM "$owned" 2>/dev/null || true
  wait "$owned" || true
}
trap cleanup EXIT
trap 'exit 130' INT TERM
for attempt in $(seq 1 55); do
  if curl -fsS --max-time 3 "http://$host/api/tags" >/dev/null 2>&1; then break; fi
  kill -0 "$owned"
  sleep 3
done
"$eval_python" "$experiment/smoke.py" "http://$stock_host" "http://$host" "$candidate" "$output/smoke$suffix_log.json"
if [[ "$exec_selection" == 1 && "$resume_dev" == 0 ]]; then
  for epoch in 01 02; do
    reuse=()
    if [[ "$tag" == deep-repair && -s "$run/retention/qualification/screen-01.json" ]]; then
      reuse+=(--reuse-stock "$run/retention/qualification/screen-01.json")
    elif [[ "$epoch" == 02 ]]; then
      reuse+=(--reuse-stock "$output/screen-01.json")
    fi
    "$rel_python" "$experiment/dev_compare.py" "$run/corpus/development.jsonl" "$run/sources/apps-train.jsonl" \
      "http://$stock_host" "http://$host" "robit/inkling-2-mini:$tag-e$epoch" \
      "$output/screen-$epoch.json" --limit 8 "${reuse[@]}"
  done
  python3 "$experiment/select_executable.py" "$fit" "$output" "$output/selected.json"
  winning_epoch=$(jq -er '.selected_epoch' "$output/selected.json")
  printf -v suffix '%02d' "$winning_epoch"
  candidate="robit/inkling-2-mini:$tag-e$suffix"
fi
if [[ "${INKLING_DEEP_SKIP_DEV:-0}" != 1 ]]; then
  dev_skip=0
  reuse=()
  if [[ "$exec_selection" == 1 ]]; then dev_skip=8; fi
  if [[ "$tag" == deep-repair && -s "$run/retention/qualification/dev-executable.json" ]]; then
    reuse+=(--reuse-stock "$run/retention/qualification/dev-executable.json")
  fi
  "$rel_python" "$experiment/dev_compare.py" "$run/corpus/development.jsonl" "$run/sources/apps-train.jsonl" \
    "http://$stock_host" "http://$host" "$candidate" "$output/dev-executable.json" \
    --limit "${INKLING_DEEP_DEV_LIMIT:-8}" --skip-per-domain "$dev_skip" "${reuse[@]}"
fi
if [[ "${INKLING_DEEP_DEV_ONLY:-0}" == 1 ]]; then exit 0; fi

"$eval_python" "$experiment/eval.py" run "$cohort" "$output/coding.jsonl" \
  --url "http://$host" --model "$candidate" > "$output/coding.log" 2>&1
"$eval_python" "$experiment/eval.py" run "$cohort" "$output/arc.jsonl" \
  --suite arc --arc "$standard/ARC-AGI-2" --url "http://$host" --model "$candidate" > "$output/arc.log" 2>&1
# The sealed direct results can rule out promotion before the long job starts.
early_default=0
if [[ "$tag" == deep-reasoning-confirm || "$tag" == deep-repair-confirm ]]; then early_default=1; fi
if [[ "${INKLING_DEEP_EARLY_REJECT:-$early_default}" == 1 ]]; then
  stock_coding_lines=$(jq -r '1+(.cohorts.humaneval|length)+(.cohorts.mbpp|length)' "$cohort")
  stock_arc_lines=$(jq -r '1+(.cohorts.arc|length)' "$cohort")
  for attempt in $(seq 1 720); do
    if [[ -s "$baseline/coding.jsonl" && -s "$baseline/arc.jsonl" ]] &&
       [[ $(wc -l < "$baseline/coding.jsonl") -eq "$stock_coding_lines" ]] &&
       [[ $(wc -l < "$baseline/arc.jsonl") -eq "$stock_arc_lines" ]]; then
      break
    fi
    sleep 8
  done
  "$eval_python" "$experiment/eval.py" compare "$cohort" "$baseline/coding.jsonl" \
    "$output/coding.jsonl" > "$output/coding-paired.json"
  "$eval_python" "$experiment/eval.py" compare "$cohort" "$baseline/arc.jsonl" \
    "$output/arc.jsonl" > "$output/arc-paired.json"
  jq -s add "$output/coding-paired.json" "$output/arc-paired.json" > "$output/direct-gate.json"
  if ! jq -e '[.humaneval.gate,.mbpp.gate,.arc.gate]|all(.==true)' "$output/direct-gate.json" >/dev/null; then
    jq '{qualifies:false,reason:"one or more sealed one-shot acceptance gates failed",suites:.}' \
      "$output/direct-gate.json" > "$output/promotion.json"
    exit 0
  fi
fi

export INKLING_HARBOR_SUBNET=${INKLING_HARBOR_SUBNET:-198.19.120.16/28}
"$experiment/terminal.sh" "$cohort" "$standard/terminal-bench-2" "$output/harbor" inkling-adapted \
  "http://$host" "$candidate" > "$output/terminal.log" 2>&1

# Wait for matching stock receipts. The separate stock runs can finish in either order.
coding_lines=$(jq -r '1+(.cohorts.humaneval|length)+(.cohorts.mbpp|length)' "$cohort")
arc_lines=$(jq -r '1+(.cohorts.arc|length)' "$cohort")
terminal_cases=$(jq -r '.cohorts.terminal|length' "$cohort")
for attempt in $(seq 1 720); do
  if [[ -s "$baseline/arc.jsonl" ]] &&
     [[ $(wc -l < "$baseline/coding.jsonl") -eq "$coding_lines" ]] &&
     [[ $(wc -l < "$baseline/arc.jsonl") -eq "$arc_lines" ]] &&
     jq -e --argjson expected "$terminal_cases" '.stats.n_completed_trials == $expected' "$stock_harbor/result.json" >/dev/null; then
    break
  fi
  sleep 8
done
stock_digest=$(head -n 1 "$baseline/coding.jsonl" | jq -er '.manifest.model_digest')
candidate_digest=$(head -n 1 "$output/coding.jsonl" | jq -er '.manifest.model_digest')
"$eval_python" "$experiment/terminal_receipts.py" "$cohort" "$stock_harbor" \
  "$baseline/terminal.jsonl" --model-digest "$stock_digest"
"$eval_python" "$experiment/terminal_receipts.py" "$cohort" "$output/harbor/inkling-adapted" \
  "$output/terminal.jsonl" --model-digest "$candidate_digest"
for suite in coding arc terminal; do
  "$eval_python" "$experiment/eval.py" compare "$cohort" "$baseline/$suite.jsonl" \
    "$output/$suite.jsonl" > "$output/$suite-paired.json"
done
jq -s 'add | {suites:., qualifies:([.humaneval.gate,.mbpp.gate,.arc.gate,.terminal.gate]|all(.==true))}' \
  "$output/coding-paired.json" "$output/arc-paired.json" "$output/terminal-paired.json" > "$output/promotion.json"
