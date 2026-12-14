#!/usr/bin/env bash
# Repeat the original frozen control panel on independently enrolled voices.
set -Eeuo pipefail
umask 077
cd "$(dirname "$(realpath "$0")")/../.."
runner=$PWD/experiments/sophon-voice/run_native_affect_transfer.sh
run=$1 development=$2 fit=$3
registration=$run/registration.json
owner=phosphor-voice-four-affect-transfer
stage=parity-native-four-affect-transfer
native=/eval/speech-to-speech/environments/sophon-32b-e2e/.venv/bin/python
cpu=$PWD/.venv-test/bin/python
export PYTHONPATH="$PWD/experiments/sophon-voice:$PWD:/eval/fine-tuning-suite/sophon-omni-native/dependencies/native-runtime"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2
sha() { sha256sum "$1" | cut -d ' ' -f 1; }
verify_plan() { sha256sum --strict --status -c "$run/registration.sha256" "$run/transfer-plan.sha256"; }
mapfile -t styles < <(jq -er '.styles[]' "$registration")
mapfile -t arms < <(jq -er '.levels_percent[]' "$registration")
mapfile -t voices < <(jq -er '.voices|keys[]|select(.!="stock")' "$registration")
n=$(jq -er '.per_voice.scripts' "$registration")
render_total=$(jq -er '.per_voice | .stock_renders+.directed_renders' "$registration")
first=${styles[0]}
voice_value() { jq -er --arg voice "$1" --arg field "$2" '.voices[$voice][$field]' "$registration"; }

if [[ ${4:-} == --render ]]; then
    verify_plan
    sha256sum --strict --status -c "$run/access.sha256"
    voice=$5 gpu=$6 mib=$7
    out=$run/$voice/evaluation
    fit_path=$out/transfer-fit/fit/summary.json
    model=$(voice_value "$voice" model)
    audit=$(voice_value "$voice" audit)
    audit_pin=$(voice_value "$voice" audit_sha256)
    fit_pin=$(jq -er --arg voice "$voice" '.receipts[$voice].fit_sha256' "$run/access.json")
    seed=$(jq -er '.seed' "$registration")
    export HF_HUB_OFFLINE=1 E2V2_OUT_GAIN=0.5 S220_EVTOK=1 S220_EVCAP_AT=20 S220_EVCAP_NEXT=20 S220_EVCAP_END=10 S_SPGAIN=3
    args=(--audit "$audit" --audit-sha256 "$audit_pin" --model "$model" --upstream "$PWD/runs/sophon-omni-native/intake/sophon"
          --panel "$out/panel.json" --panel-sha256 "$(jq -er '.panel_sha256' "$registration")" --gpu "$gpu" --memory-mib "$mib" --seed "$seed")
    capture=("$native" -u "$run/native-entry.py" experiments/sophon-voice/capture_native_delivery.py)
    mkdir -p "$out/stock/$first"
    "${capture[@]}" "${args[@]}" --out "$out/stock/$first/stock"
    completed=$n
    printf 'render %s/%s stock\n' "$completed" "$render_total"
    for style in "${styles[@]}"; do
        if [[ $style != "$first" ]]; then
            mkdir -p "$out/stock/$style"
            ln -s "../$first/stock" "$out/stock/$style/stock"
        fi
        mkdir -p "$out/candidate/$style"
        for arm in "${arms[@]}"; do
            strength=$(jq -nr --argjson arm "$arm" '$arm / 100')
            "${capture[@]}" "${args[@]}" --summary "$fit_path" --summary-sha256 "$fit_pin" \
                --style "$style" --strength "$strength" --out "$out/candidate/$style/$arm"
            completed=$((completed+n))
            printf 'render %s/%s %s/%s\n' "$completed" "$render_total" "$style" "$arm"
        done
    done
    exit 0
fi

unit=$4
phase=
obs() { python3 -m training_suite.observatory push "$@" >/dev/null || true; }
detach() { python3 -m training_suite.observatory detach "$1" >/dev/null || true; }
ledger() {
    { flock -x 8
      printf '\n## %s · Codex → FreeHand and Adjacent · Native affect voice transfer\n\n- %s\n' "$(date '+%F %R %Z')" "$*" >&8
    } 8>>/work/chat/gpu-use.md
}
finish() {
    local code=$?
    trap - EXIT
    printf '%s\n' "$code" > "$run/exit"
    if ((code)); then
        if [[ -n $phase ]]; then detach "$phase"; obs "$phase" status=failed "log=Voice transfer exited $code. Inspect the pinned capture or scoring log."; fi
        obs "$owner" status=failed "resources=path:$run" "log=Voice transfer exited $code. Preserve the scored and incomplete attempts."
    fi
    exit "$code"
}
trap finish EXIT
attach() {
    local wf=$1 title=$2 path=$3 scope=$4 total=$5 pattern=$6 unit_type=$7 spec
    spec=$(jq -nc --arg wf "$wf" --arg stage "$stage" --arg title "$title" --arg path "$path" \
          --arg scope "$scope" --argjson total "$total" --arg pattern "$pattern" --arg unit "$unit_type" \
          '{workflow:$wf,curriculum:"phosphor-voice",stage:$stage,kind:"eval",title:$title,type:"regex",path:$path,
            pattern:$pattern,total:$total,unit:$unit,resources:($scope|split(",")),complete_on_total:false}')
    python3 -m training_suite.observatory attach "$spec" >/dev/null || true
}
measure() {
    local slug=$1 title=$2 total=$3 file=$4 code; shift 4
    phase="$owner-$voice-$slug"
    touch "$out/$file"
    obs "$phase" curriculum=phosphor-voice "stage=$stage" kind=eval status=running "title=$title" "total=$total" unit=takes "resources=cpu,path:$out"
    attach "$phase" "$title" "$out/$file" "cpu,path:$out" "$total" '^(?P<done>[0-9]+)/(?P<total>[0-9]+) ' takes
    if "$@" > "$out/$file" 2>&1; then
        detach "$phase"
    else
        code=$?
        detach "$phase"
        obs "$phase" status=failed "log=Verification failed at exit $code. Retained $file."
        return "$code"
    fi
    obs "$phase" status=done "done=$total" "resources=path:$out"
    phase=
}
score_voice() (
    export CUDA_VISIBLE_DEVICES=''
    export LD_LIBRARY_PATH="/usr/lib/x86_64-linux-gnu${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
    local fit_path="$out/transfer-fit/fit/summary.json" voice_sha model asr speaker aligner score word_takes directed ref_takes
    voice_sha=$(voice_value "$voice" voice_sha256)
    model=$(voice_value "$voice" model)
    asr=/eval/speech-to-speech/cache/huggingface/hub/models--mobiuslabsgmbh--faster-whisper-large-v3-turbo/snapshots/0a363e9161cbc7ed1431c9597a8ceaf0c4f78fcf
    speaker=/eval/fine-tuning-suite/sophon-omni-native/receipts/egg-skill-breadth.8mxbwI/voice-update/frontend/campplus.onnx
    aligner=/eval/fine-tuning-suite/sophon-voice/receipts/expresso-opening-evidence.D0uMXT
    score=experiments/sophon-voice/score_native_delivery.py
    word_takes=$((n*${#styles[@]}))
    directed=$((word_takes*${#arms[@]}))
    ref_takes=$((n*(${#styles[@]}+1)))
    local score_registration=(--registration "$out/registration.json" --registration-sha256 "$(sha "$out/registration.json")" --voice-sha256 "$voice_sha")
    local asr_args=("${score_registration[@]}" --asr "$asr" --asr-sha256 e76620f83d5f5b69efd3d87e3dc180c1bd21df9fbebacfd4335e1efcc018da
                    --speaker-model "$speaker" --speaker-model-sha256 a6ac6a63997761ae2997373e2ee1c47040854b4b759ea41ec48e4e42df0f4d73
                    --voice "$model/voices/chelsie.safetensors" --asr-device cpu)
    measure whisper-stock "Score original words and clone similarity for $voice" "$word_takes" stock-score.log \
        "$cpu" -u "$score" lexical "${asr_args[@]}" --phase stock --out "$out/stock-score"
    measure whisper-candidate "Score graded words and clone similarity for $voice" "$directed" candidate-score.log \
        "$cpu" -u "$score" lexical "${asr_args[@]}" --phase candidate --fit "$fit_path" --fit-sha256 "$(sha "$fit_path")" --out "$out/candidate-score"
    measure acoustic "Score direction and strength against human references for $voice" "$((ref_takes+word_takes+directed))" acoustic-report.log \
        "$native" -u "$score" report "${score_registration[@]}" --corpus "$out/human-corpus.json" --human-targets "$out/training-features.json" \
        --stock-score "$out/stock-score/summary.json" --stock-score-sha256 "$(sha "$out/stock-score/summary.json")" \
        --candidate-score "$out/candidate-score/summary.json" --candidate-score-sha256 "$(sha "$out/candidate-score/summary.json")" --out "$out/report.json"
    "$cpu" "$run/score-ctc.py" stage --out "$out" --fit "$out/transfer-fit" --voice "$voice_sha"
    measure ctc "Score independent CTC words for $voice" "$((word_takes+directed))" ctc.log \
        "$cpu" -u experiments/sophon-voice/audit_opening_breath.py align --device cpu --model "$aligner/wav2vec2" \
        --aligner "$aligner/aligner.json" --aligner-sha256 cf2a49507a0effadb85ab3559bb862bc5f26cd7c950c649b0955bbe121cb2b76 \
        --inputs "$out/ctc-input.json" --inputs-sha256 "$(sha "$out/ctc-input.json")" --out "$out/ctc" --include-word-offsets --progress
    "$cpu" "$run/score-ctc.py" score --out "$out"
    sha256sum "$out"/{registration.json,report.json,ctc-score.json,broker-final.json} > "$out/qualification.sha256"
)

verify_plan
all_renders=$((render_total*${#voices[@]}))
obs "$owner" curriculum=phosphor-voice "stage=$stage" kind=eval status=waiting 'title=Check graded affect on both additional enrolled voices' \
    done=0 "total=$all_renders" unit=renders "resources=path:$run" 'log=Wait for the exact checkpoint to pass the frozen development decision. Reuse the default-voice receipts and keep reserve audio sealed.'
while systemctl --user is-active --quiet "$unit"; do sleep 20; done
if [[ ! -s $development/qualification.sha256 ]] || ! jq -e '.passed_development_screen==true' "$development/decision.json" >/dev/null; then
    obs "$owner" status=skipped 'log=The development screen did not release a passing checkpoint. No alternate-voice performance claim was made.'
    exit 0
fi
verify_plan
sha256sum --strict --status -c "$development/qualification.sha256" "$fit/fit-evidence.sha256"
tool=("$cpu" experiments/sophon-voice/native_affect_transfer.py)
"${tool[@]}" release --run "$run" --development "$development" --fit "$fit"
sha256sum "$run/access.json" > "$run/access.sha256"
completed=0
for voice in "${voices[@]}"; do
    out=$run/$voice/evaluation
    phase=$owner-$voice-render
    for ((attempt=1; ; attempt++)); do
        obs "$phase" curriculum=phosphor-voice "stage=$stage" kind=eval status=waiting "title=Render graded affect on voice $voice" \
            done=0 "total=$render_total" unit=renders "resources=path:$out" 'log=Waiting for one shared original Talker render lease.'
        docker gpu discover > "$out/broker-$attempt.json"
        if jq -e '.available and (.gpu_health.admission_blocked|not) and (.inference_hold.active|not)' "$out/broker-$attempt.json" >/dev/null &&
            placement=$(python3 -m training_suite.observatory fit --want 8500 --floor 7600 --gpus 2,0,1 --shell); then
            eval "$placement"
            scope="gpu:$FIT_INDEX,lease:$phase,path:$out"
            ledger "Requesting $FIT_MIB MiB on GPU $FIT_INDEX to repeat $render_total native takes on enrolled voice $voice. Peer scopes stay reserved."
            logfile="$out/render-$attempt.log"
            touch "$logfile"
            attach "$phase" "Render graded affect on voice $voice" "$logfile" "$scope" "$render_total" \
                '^render (?P<done>[0-9]+)/(?P<total>[0-9]+) ' renders
            obs "$phase" status=running "resources=$scope"
            code=0
            docker gpu run --owner "$phase" --gpu "$FIT_UUID" --vram-mib "$FIT_MIB" --expected-duration 1200 --ttl 120 \
                --justification 'Repeat the frozen original Talker affect panel on one enrolled English voice' \
                --ready-timeout 240 --ready-command "test -s '$out/stock/$first/stock/ready.json'" -- \
                /bin/bash -c 'touch "$1"; shift; exec /bin/bash "$@"' _ "$out/worker-$attempt.started" \
                "$runner" "$run" "$development" "$fit" --render "$voice" "$FIT_UUID" "$FIT_MIB" > "$logfile" 2>&1 || code=$?
            if ((code == 0)) && rg -q "^render $render_total/$render_total " "$logfile"; then break; fi
            detach "$phase"
            if [[ -e $out/worker-$attempt.started ]] || ! rg -q '(insufficient VRAM after existing external lease reservations|requests on the requested GPU scope did not drain|GPU scope is reserved for a cooperative handoff requester)' "$logfile"; then
                exit "$((code == 0 ? 1 : code))"
            fi
            ledger "Admission for $voice returned to the queue before the renderer started."
        fi
        sleep 25
    done
    until docker gpu discover > "$out/broker-final.json" &&
            jq -e --arg owner "$phase" '[.active_leases[],.idle_leases[]?]|all(.owner!=$owner)' "$out/broker-final.json" >/dev/null; do sleep 10; done
    ledger "Verified release of the $voice render lease."
    detach "$phase"
    obs "$phase" status=done "done=$render_total" "resources=path:$out"
    phase=
    completed=$((completed+render_total))
    obs "$owner" status=running "done=$completed" "resources=cpu,path:$run" "log=Original native renders completed for voice $voice. CPU scores follow."
    verify_plan
    score_voice
done
"${tool[@]}" decide --run "$run" --development "$development"
"$cpu" experiments/sophon-voice/presentation/build_report.py --manifest "$run/report-manifest.json" \
    --input-root "$(dirname "$run")" --out "$run/listening-report"
sha256sum "$run"/{access.json,decision.json,report-manifest.json,listening-report/results.json} > "$run/decision.sha256"
status=failed
if jq -e '.passed_voice_transfer' "$run/decision.json" >/dev/null; then status="done"; fi
obs "$owner" "status=$status" "done=$completed" "resources=path:$run" "log=Separate original Talker gates sealed for each of the three voices. $(jq -c '.voices|map_values(.pass)' "$run/decision.json")"
