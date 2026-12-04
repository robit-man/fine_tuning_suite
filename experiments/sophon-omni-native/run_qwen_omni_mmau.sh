#!/usr/bin/env bash
# Run the native Qwen MMAU worker through one fixed GPU lease.
# Usage: run_qwen_omni_mmau.sh /eval/.../cpu-preflight /eval/.../run [max-new]
set -euo pipefail
umask 077

project="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$project"
cpu_dir="$(realpath -e -- "${1:?supply the CPU preflight directory containing WAV and MP3 requests}")"
out="$(realpath -m -- "${2:?supply a private output directory under /eval}")"
max_new="${3:-}"
if [[ "$cpu_dir" != /eval/* || "$out" != /eval/* || "$cpu_dir" == "$out" ]]; then
    echo 'CPU preflight and replay must use distinct directories under /eval' >&2
    exit 2
fi
if [[ -n "$max_new" && ! "$max_new" =~ ^[0-9]+$ ]]; then
    echo 'max-new must be an integer' >&2
    exit 2
fi

model='Qwen/Qwen3-Omni-30B-A3B-Instruct'
revision='26291f793822fb6be9555850f06dfe95f2d7e695'
gpu="${QWEN_MMAU_GPU:-GPU-3538758b-6ba7-fa1b-a80c-e315a606c3f0}"
case "$gpu" in
    GPU-3538758b-6ba7-fa1b-a80c-e315a606c3f0|GPU-fc9d264d-8a20-bf8c-eb72-72a6dcbdaf2a) ;;
    *) echo 'Choose the fixed GPU0 or GPU2 UUID for this host' >&2; exit 2 ;;
esac
lease_mib=76800
allocator_mib=73728
port="${QWEN_MMAU_PORT:-27183}"
if [[ ! "$port" =~ ^[1-9][0-9]{3,4}$ || "$port" -gt 65535 ]]; then
    echo 'QWEN_MMAU_PORT must be a nonprivileged TCP port' >&2
    exit 2
fi
native=/eval/speech-to-speech/environments/qwen3-omni-transformers/.venv/bin/python
evaluator=/work/fine_tuning_suite/.venv-bridge/bin/python
snapshot=/eval/speech-to-speech/weights/qwen3-omni
acquisition=/eval/speech-to-speech/reports/acquisition/qwen3-omni.json
source_manifest=experiments/sophon-omni-native/SOURCE_MANIFEST.json
parquet=/eval/fine-tuning-suite/sophon-omni-native/datasets/mmau-test-mini-ccd9696c/test_mini.parquet
endpoint="http://127.0.0.1:${port}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
export XDG_CACHE_HOME=/eval/speech-to-speech/cache OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=3

mkdir -p -- "$out"
run="$(mktemp -d -- "$out/attempt.XXXXXXXX")"
requests=("$cpu_dir"/request-*-wav.json "$cpu_dir"/request-*-mp3.json)
if [[ ! -r "${requests[0]}" || ! -r "${requests[-1]}" || ! -r "$parquet" ]]; then
    echo 'the pinned dataset and actual WAV/MP3 preflight requests are required' >&2
    exit 2
fi
CUDA_VISIBLE_DEVICES='' PYTHONPATH="$cpu_dir/overlay" "$native" -m training_suite.evals.qwen_omni_mmau \
    --snapshot "$snapshot" preflight --source-manifest "$source_manifest" --acquisition "$acquisition" \
    "${requests[@]}" > "$run/preflight.json"
preflight_sha="$(sha256sum -- "$run/preflight.json")"
scorer_sha="$(sha256sum -- training_suite/evals/mmau_mini.py)"
replay_revision="$revision+preflight.${preflight_sha%% *}+exact-choice.${scorer_sha%% *}"
echo "$run"
docker gpu discover | tee "$run/gpu-discover-before.log"

ready_token="$(tr -d '-' < /proc/sys/kernel/random/uuid)"
printf -v ready_command 'curl --noproxy "*" -fsS --max-time 2 %q | grep -Fq -- %q' "$endpoint/health" "$ready_token"
export QWEN_MMAU_NATIVE="$native" QWEN_MMAU_EVALUATOR="$evaluator" QWEN_MMAU_SNAPSHOT="$snapshot"
export QWEN_MMAU_ALLOCATOR_MIB="$allocator_mib" QWEN_MMAU_PORT="$port" QWEN_MMAU_READY="$ready_token"
export QWEN_MMAU_ENDPOINT="$endpoint" QWEN_MMAU_MODEL="$model" QWEN_MMAU_REVISION="$replay_revision"
export QWEN_MMAU_PARQUET="$parquet" QWEN_MMAU_OUTPUT="$out" QWEN_MMAU_ATTEMPT="$run" QWEN_MMAU_MAX_NEW="$max_new"
export QWEN_MMAU_OVERLAY="$cpu_dir/overlay" QWEN_MMAU_GPU="$gpu"

docker gpu run --owner qwen3-omni-mmau-primary-teacher \
    --justification 'Native Thinker perceptual replay over pinned MMAU Mini' \
    --expected-duration 10800 --vram-mib "$lease_mib" --gpu "$gpu" \
    --ready-command "$ready_command" --ready-timeout 1800 -- bash -euo pipefail -c '
        [[ ${CUDA_VISIBLE_DEVICES:-} == "$QWEN_MMAU_GPU" ]]
        health="$QWEN_MMAU_ENDPOINT/health"
        PYTHONPATH="$QWEN_MMAU_OVERLAY" "$QWEN_MMAU_NATIVE" -m training_suite.evals.qwen_omni_mmau \
            --snapshot "$QWEN_MMAU_SNAPSHOT" serve --port "$QWEN_MMAU_PORT" \
            --ready-token "$QWEN_MMAU_READY" --allocator-mib "$QWEN_MMAU_ALLOCATOR_MIB" --gpu-uuid "$QWEN_MMAU_GPU" \
            > "$QWEN_MMAU_ATTEMPT/worker.log" 2>&1 &
        worker=$!
        cleanup() {
            kill "$worker" 2>/dev/null || true
            wait "$worker" 2>/dev/null || true
        }
        trap cleanup EXIT
        trap "exit 130" INT
        trap "exit 143" TERM
        deadline=$((SECONDS + 1800))
        until curl --noproxy "*" -fsS --max-time 2 "$health" 2>/dev/null | grep -Fq -- "$QWEN_MMAU_READY"; do
            if ! kill -0 "$worker" 2>/dev/null || (( SECONDS >= deadline )); then
                echo "Native worker did not become ready. See $QWEN_MMAU_ATTEMPT/worker.log" >&2
                exit 2
            fi
            sleep 3
        done
        curl --noproxy "*" -fsS --max-time 5 "$health" > "$QWEN_MMAU_ATTEMPT/ready.json"
        budget=()
        if [[ -n "$QWEN_MMAU_MAX_NEW" ]]; then
            budget=(--max-new "$QWEN_MMAU_MAX_NEW")
        fi
        status=0
        CUDA_VISIBLE_DEVICES="" "$QWEN_MMAU_EVALUATOR" -m training_suite.evals.mmau_mini \
            --parquet "$QWEN_MMAU_PARQUET" --endpoint "$QWEN_MMAU_ENDPOINT/v1/chat/completions" \
            --model "$QWEN_MMAU_MODEL" --model-revision "$QWEN_MMAU_REVISION" \
            --max-tokens 512 --timeout 300 --out "$QWEN_MMAU_OUTPUT/replay" \
            "${budget[@]}" | tee "$QWEN_MMAU_ATTEMPT/replay.log" || status=$?
        curl --noproxy "*" -fsS --max-time 5 "$health" > "$QWEN_MMAU_ATTEMPT/post-replay.json" || true
        exit "$status"
    '
