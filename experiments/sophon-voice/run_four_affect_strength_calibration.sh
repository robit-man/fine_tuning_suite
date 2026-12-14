#!/usr/bin/env bash
# Measure a training-only native strength grid under one scoped Talker lease.
set -Eeuo pipefail
umask 077
cd "$(dirname "$(realpath "$0")")/../.."
runner=$PWD/experiments/sophon-voice/run_four_affect_strength_calibration.sh
out=$1 fit=$2
owner=phosphor-voice-four-affect-strength-calibration
stage=parity-native-four-affect-calibration
native=/eval/speech-to-speech/environments/sophon-32b-e2e/.venv/bin/python
model=/eval/fine-tuning-suite/phosphor-prism/receipts/prism-harness-audio-buffer-recovery.ZssO13/model
registration=$out/registration.json
export PYTHONPATH="$PWD/experiments/sophon-voice:$PWD:/eval/fine-tuning-suite/sophon-omni-native/dependencies/native-runtime"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2
sha256sum --strict --status -c "$out/registration.sha256" "$out/execution-plan.sha256"
mapfile -t styles < <(jq -er '.panels|keys[]' "$registration")
mapfile -t arms < <(jq -er '.arms[]' "$registration")
first=${styles[0]}
total=$(jq -er '(.arms|length) * ([.panels[]|.cases|length]|add)' "$registration")

if [[ ${3:-} == --render ]]; then
    gpu=$4 mib=$5
    export HF_HUB_OFFLINE=1 E2V2_OUT_GAIN=0.5 S220_EVTOK=1 S220_EVCAP_AT=20 S220_EVCAP_NEXT=20 S220_EVCAP_END=10 S_SPGAIN=3
    audit=$(jq -er '.sources.native_audit.path' "$registration")
    audit_pin=$(jq -er '.sources.native_audit.sha256' "$registration")
    fit_pin=$(jq -er '.sources.fit.sha256' "$registration")
    seed=$(jq -er '.seed' "$registration")
    tool=("$native" -u "$out/native-entry.py" experiments/sophon-voice/capture_native_delivery.py)
    done_count=0
    for style in "${styles[@]}"; do
        panel=$(jq -er --arg style "$style" '.panels[$style].panel.path' "$registration")
        panel_pin=$(jq -er --arg style "$style" '.panels[$style].panel.sha256' "$registration")
        cases=$(jq -er 'length' "$panel")
        args=(--audit "$audit" --audit-sha256 "$audit_pin" --model "$model" --upstream "$PWD/runs/sophon-omni-native/intake/sophon"
              --panel "$panel" --panel-sha256 "$panel_pin" --gpu "$gpu" --memory-mib "$mib" --seed "$seed")
        mkdir -p "$out/render/$style"
        for arm in "${arms[@]}"; do
            if [[ $arm == stock ]]; then
                "${tool[@]}" "${args[@]}" --out "$out/render/$style/$arm"
            else
                strength=$(jq -nr --argjson arm "$arm" '$arm / 100')
                "${tool[@]}" "${args[@]}" --out "$out/render/$style/$arm" --summary "$fit/fit/summary.json" \
                    --summary-sha256 "$fit_pin" --style "$style" --strength "$strength"
            fi
            done_count=$((done_count+cases))
            printf 'render %s/%s %s/%s\n' "$done_count" "$total" "$style" "$arm"
        done
    done
    exit 0
fi

obs() { python3 -m training_suite.observatory push "$@" >/dev/null || true; }
detach() { python3 -m training_suite.observatory detach "$1" >/dev/null || true; }
ledger() {
    { flock -x 8
      printf '\n## %s · Codex → FreeHand and Adjacent · Affect strength calibration\n\n- %s\n' "$(date '+%F %R %Z')" "$*" >&8
    } 8>>/work/chat/gpu-use.md
}
phase=$owner
observe_stage() { python3 -m training_suite.observatory stage phosphor-voice "$stage" "$@" >/dev/null || true; }
trap 'detach "$phase"; obs "$phase" status=failed "log=The registered training-only calibration stopped. Inspect the pinned render or score log."; observe_stage status=failed "note=Calibration stopped before a sealed acoustic decision."' ERR
obs "$owner" curriculum=phosphor-voice "stage=$stage" kind=eval status=waiting done=0 "total=$total" unit=renders \
    title='Render graded native affect on fitting speakers' "resources=path:$out" 'log=Wait for an advised shared original Talker scope. The development and reserve recordings stay excluded.'
acoustic_tool=("$native" -u "$out/native-entry.py" experiments/sophon-voice/calibrate_four_affect_strength.py)
CUDA_VISIBLE_DEVICES='' "${acoustic_tool[@]}" preflight --out "$out" > "$out/acoustic-preflight.log" 2>&1
for ((attempt=1; ; attempt++)); do
    docker gpu discover > "$out/broker-$attempt.json"
    if jq -e '.available and (.gpu_health.admission_blocked|not) and (.inference_hold.active|not)' "$out/broker-$attempt.json" >/dev/null &&
        allocation=$(python3 -m training_suite.observatory fit --want 8500 --floor 7600 --gpus 2,0,1 --shell); then
        eval "$allocation"
        scope="gpu:$FIT_INDEX,lease:$owner,path:$out"
        ledger "Requesting $FIT_MIB MiB on GPU $FIT_INDEX for $total original Talker calibration waveforms on fitting scripts. Existing peer leases retain their scopes."
        log="$out/render-$attempt.log"
        touch "$log"
        process=$(python3 - "$runner" "$out" <<'PY'
import re
import sys
print(r'^/bin/bash '+re.escape(sys.argv[1])+' '+re.escape(sys.argv[2])+r' .* --render GPU-')
PY
)
        spec=$(jq -nc --arg owner "$owner" --arg stage "$stage" --arg path "$log" --arg scope "$scope" --arg process "$process" \
            --argjson total "$total" '{workflow:$owner,stage:$stage,curriculum:"phosphor-voice",kind:"eval",type:"regex",
              path:$path,process:$process,on_exit:"running",resources:($scope|split(",")),
              pattern:"^render (?P<done>[0-9]+)/(?P<total>[0-9]+) ",total:$total,unit:"renders",complete_on_total:false}')
        python3 -m training_suite.observatory attach "$spec" >/dev/null || true
        code=0
        docker gpu run --owner "$owner" --gpu "$FIT_UUID" --vram-mib "$FIT_MIB" --expected-duration 1500 --ttl 120 \
            --justification 'Training-only native four-direction acoustic strength calibration' --ready-timeout 240 \
            --ready-command "test -s '$out/render/$first/stock/ready.json'" -- \
            /bin/bash -c 'touch "$1"; shift; exec /bin/bash "$@"' _ "$out/worker-$attempt.started" \
            "$runner" "$out" "$fit" --render "$FIT_UUID" "$FIT_MIB" > "$log" 2>&1 || code=$?
        if ((code == 0)) && rg -q "^render $total/$total " "$log"; then break; fi
        detach "$owner"
        if [[ -e $out/worker-$attempt.started ]] || ! rg -q '(insufficient VRAM after existing external lease reservations|requests on the requested GPU scope did not drain|GPU scope is reserved for a cooperative handoff requester)' "$log"; then
            exit "$((code == 0 ? 1 : code))"
        fi
        ledger 'The broker refused shared capacity before the calibration worker started. Recheck placement.'
    fi
    sleep 20
done
until docker gpu discover > "$out/broker-final.json" &&
        jq -e --arg owner "$owner" '[.active_leases[],.idle_leases[]?]|all(.owner!=$owner)' "$out/broker-final.json" >/dev/null; do sleep 10; done
ledger 'Verified release of the calibration scope. Acoustic scoring continues on CPU.'
detach "$owner"
obs "$owner" status=done "done=$total" "resources=path:$out" 'log=Every registered fitting-only gain and neutral replay rendered under the original Talker.'
phase=$owner-acoustic
obs "$phase" curriculum=phosphor-voice "stage=$stage" kind=eval status=running title='Cross-check graded strength on held fitting readers' \
    "resources=cpu,path:$out" 'log=Measure the exact native PCM and score the schedules on readers omitted from each calibration fold.'
observe_stage status=running 'note=All original renders are complete. The native acoustic scorer is measuring the held fitting-reader folds.'
log="$out/acoustic.log"
touch "$log"
spec=$(jq -nc --arg wf "$phase" --arg stage "$stage" --arg log "$log" --arg out "$out" \
    '{workflow:$wf,curriculum:"phosphor-voice",stage:$stage,kind:"eval",type:"regex",path:$log,
      pattern:"^measure (?P<done>[0-9]+)/(?P<total>[0-9]+) ",resources:["cpu","path:"+$out],
      unit:"waveforms",complete_on_total:false,start_on_progress:true}')
python3 -m training_suite.observatory attach "$spec" >/dev/null || true
CUDA_VISIBLE_DEVICES='' "${acoustic_tool[@]}" score --out "$out" --capture "$out/render" \
    --registration-sha256 "$(sha256sum "$registration" | cut -d ' ' -f 1)" \
    --voice-sha256 "$(jq -er '.voice_sha256' "$fit/fit/summary.json")" > "$out/acoustic.log" 2>&1
sha256sum "$out"/{calibration.json,registration.json,broker-final.json} > "$out/calibration.sha256"
status=failed
if jq -e '.training_acoustic_gate_passed' "$out/calibration.json" >/dev/null; then status="done"; fi
detach "$phase"
details=$(jq -c '.by_style|map_values({ordered,adjacent,original_ordered})' "$out/calibration.json")
observe_stage "status=$status" "note=Held fitting-reader acoustic gate completed. $details"
obs "$phase" "status=$status" "resources=path:$out" \
    "log=Fitting-only acoustic gate scored each omitted reader. $details"
