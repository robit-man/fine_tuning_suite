#!/bin/bash
# Run a pinned graded response split under a separately supervised GPU scope.
set -Eeuo pipefail
umask 077
cd "$(dirname "$0")/../.."
root=$1
parent=$2
split=$3
owner=phosphor-voice-native-grade-response-$split
stage=parity-voice-native-grade-response
out="$root/capture-$split"
log="$root/capture-$split.log"
sha() { sha256sum "$1" | cut -d' ' -f1; }
obs() { python3 -m training_suite.observatory push "$owner" curriculum=phosphor-voice stage="$stage" "$@" >/dev/null || true; }
ledger() { printf '\n## %s · Phosphor voice · Generated grade response\n\n- %s\n' "$(date '+%Y-%m-%d %H:%M %Z')" "$*" >> /work/chat/gpu-use.md; }
trap 'obs status=failed "log=Generated grade response stopped. Check $log and the service journal."' ERR
python3 -m training_suite.observatory status >"$root/$split-observatory-before.txt" || true
title="Fresh original Talker grade response · $split"
plan="$root/plan.json"
plan_sha=$(cat "$root/plan.sha256")
[[ "$(sha "$plan")" == "$plan_sha" ]]
extra=()
case "$split" in
    train) arm_count=$(jq -e '.arms | length' "$plan");;
    dev)
        selection="$root/selection.json"
        selection_sha=$(cat "$root/selection.sha256")
        [[ "$(sha "$selection")" == "$selection_sha" ]]
        extra=(--selection "$selection" --selection-sha256 "$selection_sha")
        arm_count=6;;
    *) exit 2;;
esac
cases=$(jq -e --arg split "$split" '.cases[$split] | length' "$plan")
total=$((cases * arm_count))
obs status=waiting kind=eval "title=$title" done=0 total="$total" "resources=path:$out" 'log=Waiting for the scoped GPU broker.'
place=
for try in {1..20}; do
    docker gpu discover >"$root/$split-broker-$try.json"
    jq -c '{warnings,active_leases:[.active_leases[] | {owner,gpu_uuids,requested_mib}]}' "$root/$split-broker-$try.json"
    if jq -e '.available and (.gpu_health.admission_blocked|not) and (.inference_hold.active|not)' "$root/$split-broker-$try.json" >/dev/null &&
        place=$(python3 -m training_suite.observatory fit --want 9600 --floor 9600 --gpus 1 --shell); then break; fi
    obs status=waiting "log=GPU 1 cannot fit the 9600 MiB shared reservation, attempt $try of 20."
    sleep 15
done
test -n "$place"
eval "$place"
scope="gpu:$FIT_INDEX,lease:$owner,path:$out"
ledger "Requesting ${FIT_MIB} MiB on GPU $FIT_INDEX for the $split response panel ($total WAVs). Existing services keep their placement."
obs status=running "resources=$scope" 'log=Loading the pinned original Talker with a bounded shared lease.'
export PYTHONPATH="$PWD:$PWD/experiments/sophon-voice:/eval/fine-tuning-suite/sophon-omni-native/dependencies/native-runtime"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2
export S220_EVTOK=1 S220_EVCAP_AT=20 S220_EVCAP_NEXT=20 S220_EVCAP_END=10 S220_PREP_FP32=0 S220_PREP_PAD=16 S_EVGAIN=1 S_SPGAIN=3 E2V2_OUT_GAIN=0.5
audit=/eval/fine-tuning-suite/sophon-voice/receipts/native-latent-scheduled-replay.mX6V5y/audit.json
model=/eval/fine-tuning-suite/phosphor-prism/receipts/prism-harness-audio-buffer-recovery.ZssO13/model
native=/eval/speech-to-speech/environments/sophon-32b-e2e/.venv/bin/python
upstream="$PWD/runs/sophon-omni-native/intake/sophon"
entry="$PWD/experiments/sophon-voice/capture_native_grade_response.py"
if [[ -s "$log" ]]; then
    mv "$log" "$log.$(date +%s%N)"
fi
: >"$log"
sha256sum "$entry" "$plan" >"$root/$split-capture-inputs.sha256"
if [[ -s "$out/source.json" ]]; then
    extra+=(--resume)
elif [[ -e "$out" ]]; then
    mv "$out" "$out.incomplete.$(date +%s%N)"
fi
if [[ -s "$out/ready.json" ]]; then
    mv "$out/ready.json" "$out/ready.$(date +%s%N).json"
fi
docker gpu run --owner "$owner" --gpu "$FIT_UUID" --vram-mib "$FIT_MIB" --ttl 120 --expected-duration "$((100 + 2 * total))"     --justification 'Measure the graded voice response in fresh original Talker PCM'     --ready-timeout 140 --ready-command "test -s '$out/ready.json'" --     /bin/bash -c 'printf "%s\n" "$$" >"$1"; shift; exec "$@"' _ "$root/$split-worker-pid"     "$native" -u -c 'import runpy, sys; sys.path.append(sys.argv.pop(1)); sys.argv.pop(0); runpy.run_path(sys.argv[0], run_name="__main__")'     "$PWD/.venv-test/lib/python3.12/site-packages" "$entry"     --parent "$parent" --plan "$plan" --plan-sha256 "$plan_sha" --split "$split"     --model "$model" --audit "$audit" --upstream "$upstream" --out "$out"     --gpu "$FIT_UUID" --memory-mib 9000 "${extra[@]}" >>"$log" 2>&1 &
worker=$!
announced=0
while kill -0 "$worker" 2>/dev/null; do
    if [[ -s "$out/ready.json" && "$announced" == 0 ]]; then
        ledger "Original Talker is ready under the $split grade response scope on GPU $FIT_INDEX."
        announced=1
    fi
    rendered=$(find "$out" -maxdepth 1 -name '*-replay.wav' 2>/dev/null | wc -l || true)
    obs done="$rendered" "log=Generated and replayed $rendered of $total recordings."
    sleep 4
done
code=0
wait "$worker" || code=$?
if [[ -s "$root/$split-worker-pid" ]]; then
    python3 -m training_suite.observatory.release_gpu_scope --owner "$owner" --gpu "$FIT_UUID"         --worker-pid "$(cat "$root/$split-worker-pid")" --out "$root/$split-broker-released.json"         >"$root/$split-release.log" 2>&1
    ledger "Broker verified release on GPU $FIT_INDEX after the $split worker exited with $code."
fi
if (( code != 0 )); then
    obs status=failed "resources=path:$out" "log=Native Talker exited $code. Retained $log and all completed replays."
    exit "$code"
fi
sha256sum -c --quiet "$root/$split-capture-inputs.sha256"
sha256sum "$out/summary.json" "$out/source.json" "$root/$split-broker-released.json"     >"$root/$split-capture-evidence.sha256"
obs status=done done="$total" "resources=path:$out" 'log=All requested original PCM and exact replays are sealed. The broker scope is released.'
