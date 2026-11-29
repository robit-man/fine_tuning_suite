#!/usr/bin/env bash
# Run one official Terminal-Bench 2 task in a matched Harbor development comparison.
set -euo pipefail

if [[ $# != 5 ]]; then
    printf 'Usage: %s {stock|adapted} API_URL TASK_DIR JOBS_DIR MODEL\n' "$0" >&2
    exit 2
fi
arm=$1
url=$2
task=$3
jobs=$4
model=$5
case "$arm" in
    stock) reader_option="" ;;
    adapted) reader_option=',"loop_relation_names":true' ;;
    *) exit 2 ;;
esac

# Terminus runs in the harness, while its shell commands run in the Docker task.
# The localhost OpenAI-compatible server does not use this placeholder key.
export OPENAI_API_KEY=local-inkling-xr
export LITELLM_LOCAL_MODEL_COST_MAP=True
export LITELLM_LOG=ERROR

uvx --from 'harbor==0.20.0' harbor run \
    --path "$task" --jobs-dir "$jobs" --job-name "inkling-$arm" \
    --agent terminus-2 --model "openai/$model" \
    --agent-kwarg "api_base=$url/v1" --agent-kwarg "temperature=0" \
    --agent-kwarg "max_turns=8" \
    --agent-kwarg 'model_info={"max_input_tokens":8192,"max_output_tokens":512,"supports_reasoning":true}' \
    --agent-kwarg "llm_call_kwargs={\"max_tokens\":512,\"extra_body\":{\"reasoning_effort\":\"none\",\"ollama_options\":{\"num_ctx\":8192$reader_option}}}" \
    --n-concurrent 1 --n-attempts 1 --agent-timeout-multiplier 0.25 \
    --env docker --delete --quiet
