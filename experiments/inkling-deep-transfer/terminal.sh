#!/usr/bin/env bash
# Run the locked task list with the same Terminus harness and limits for each model.
set -euo pipefail
if [[ $# != 6 ]]; then
  printf 'Usage: %s COHORT TASKS JOBS JOB_NAME URL MODEL\n' "$0" >&2
  exit 2
fi
cohort=$1
tasks=$2
jobs=$3
name=$4
url=$5
model=$6
patterns=()
while IFS= read -r task; do
  test -f "$tasks/$task/task.toml"
  patterns+=(--include-task-name "$task")
done < <(jq -er '.cohorts.terminal[]' "$cohort")
test "${#patterns[@]}" -gt 0
mkdir -p "$jobs"
network_args=()
if [[ -n "${INKLING_HARBOR_SUBNET:-}" ]]; then
  ipam="$jobs/$name.ipam.json"
  jq -n --arg subnet "$INKLING_HARBOR_SUBNET"     '{networks:{default:{driver:"bridge",ipam:{config:[{subnet:$subnet}]}}}}' > "$ipam"
  network_args+=(--extra-docker-compose "$ipam")
fi
export OPENAI_API_KEY=local-inkling-xr
export LITELLM_LOCAL_MODEL_COST_MAP=True LITELLM_LOG=ERROR
exec uvx --from 'harbor==0.20.0' harbor run   --path "$tasks" "${patterns[@]}" --jobs-dir "$jobs" --job-name "$name"   --agent terminus-2 --model "openai/$model"   --agent-kwarg "api_base=$url/v1" --agent-kwarg "temperature=0"   --agent-kwarg "max_turns=16"   --agent-kwarg 'model_info={"max_input_tokens":8192,"max_output_tokens":1024,"supports_reasoning":true}'   --agent-kwarg 'llm_call_kwargs={"max_tokens":1024,"seed":42,"extra_body":{"reasoning_effort":"low","ollama_options":{"num_ctx":8192}}}'   --n-concurrent 1 --n-attempts 1 --agent-timeout-multiplier 0.65   --env docker "${network_args[@]}" --delete --quiet
