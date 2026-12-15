#!/usr/bin/env bash
# Evaluate one sealed fit on the registered development cohort.
set -Eeuo pipefail
umask 077
cd "$(dirname "$(realpath "$0")")/../.."
runner=$PWD/experiments/sophon-voice/run_native_affect_development.sh
out=$1 fit=$2 hold=$3
model=/eval/fine-tuning-suite/phosphor-prism/receipts/prism-harness-audio-buffer-recovery.ZssO13/model
native=/eval/speech-to-speech/environments/sophon-32b-e2e/.venv/bin/python
cpu=$PWD/.venv-test/bin/python
name=development
if [[ ${4:-} != --render ]]; then name=${7:-development}; fi
stage=parity-native-four-affect-$name
owner=phosphor-voice-esd-four-affect-$name
if [[ -n ${AFFECT_STRENGTH_CHECK:-} ]]; then
    owner=$owner-calibrated
    stage=parity-native-four-affect-calibrated-$name
fi
qualification=${AFFECT_QUALIFICATION_LABEL:-}
if [[ $qualification == graded || $qualification == graded-guarded || $qualification == mel-batch || $qualification == mel-global || $qualification == mel-joint || $qualification == emitted ]]; then
    owner=$owner-$qualification
    stage=parity-native-four-affect-$qualification-$name
fi
export PYTHONPATH="$PWD/experiments/sophon-voice:$PWD:/eval/fine-tuning-suite/sophon-omni-native/dependencies/native-runtime"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2
sha() { sha256sum "$1" | cut -d ' ' -f 1; }
verify_plan() { sha256sum --strict --status -c "$(dirname "$hold")/plan.sha256" "$out/execution-plan.sha256"; }
mapfile -t styles < <(jq -er '.styles[]' "$hold")
mapfile -t arms < <(jq -er '.levels_percent[]' "$hold")
n=$(jq -er '.per_cohort.scripts' "$hold")
render_total=$(jq -er '.per_cohort | .stock_renders+.directed_renders' "$hold")
first=${styles[0]}

if [[ ${4:-} == --render ]]; then
    verify_plan
    jq -e --slurpfile access "$out/access.json" '
        .strength_schedule_sha256 == $access[0].strength_schedule_sha256
        and .effective_percent_by_direction == $access[0].effective_percent_by_direction' "$out/registration.json" >/dev/null
    gpu=$5 mib=$6
    audit=/eval/fine-tuning-suite/sophon-voice/receipts/native-latent-scheduled-replay.mX6V5y/audit.json
    seed=$(jq -er '.seed' "$hold")
    export HF_HUB_OFFLINE=1 E2V2_OUT_GAIN=0.5 S220_EVTOK=1 S220_EVCAP_AT=20 S220_EVCAP_NEXT=20 S220_EVCAP_END=10 S_SPGAIN=3
    args=(--audit "$audit" --audit-sha256 3a885721e17dfa53e62b13a34c4f7f5f9e94fd6fa2a7904aff610f38b6251c53
          --model "$model" --upstream "$PWD/runs/sophon-omni-native/intake/sophon" --panel "$out/panel.json"
          --panel-sha256 "$(sha "$out/panel.json")" --gpu "$gpu" --memory-mib "$mib" --seed "$seed")
    capture=("$native" -u "$out/native-entry.py" experiments/sophon-voice/capture_native_delivery.py)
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
            strength=$(jq -er --arg style "$style" --argjson arm "$arm" '
                if .effective_percent_by_direction then
                    .effective_percent_by_direction[$style][([0,50,100,150]|index($arm))] / 100
                else $arm / 100 end' "$out/registration.json")
            "$native" -u "$out/native-entry.py" experiments/sophon-voice/capture_native_delivery.py "${args[@]}" \
                --summary "$fit/fit/summary.json" --summary-sha256 "$(sha "$fit/fit/summary.json")" \
                --style "$style" --strength "$strength" --out "$out/candidate/$style/$arm"
            completed=$((completed+n))
            printf 'render %s/%s %s/%s\n' "$completed" "$render_total" "$style" "$arm"
        done
    done
    exit 0
fi

source_dir=$4 fit_unit=$5 mode=${6:-} development=${8:-}
source experiments/sophon-voice/native_affect_scoring_assets.sh
phase=
obs() { python3 -m training_suite.observatory push "$@" >/dev/null || true; }
stage_status() { python3 -m training_suite.observatory stage phosphor-voice "$stage" "$@" >/dev/null || true; }
detach() { python3 -m training_suite.observatory detach "$1:regex" >/dev/null || true; }
ledger() {
    { flock -x 8
      printf '\n## %s · Codex → FreeHand and Adjacent · Four-direction affect evaluation\n\n- %s\n' "$(date '+%F %R %Z')" "$*" >&8
    } 8>>/work/chat/gpu-use.md
}
finish() {
    code=$?
    trap - EXIT
    printf '%s\n' "$code" > "$out/exit"
    if ((code)); then
        detach "$owner"
        if [[ -n $phase ]]; then
            detach "$phase"
            obs "$phase" status=failed "resources=path:$out" "log=Scoring stopped at exit $code. Inspect the pinned evaluation logs."
        fi
        obs "$owner" status=failed "resources=path:$out" "log=Frozen $name exited $code. Preserve outputs and the sealed reserve."
        if [[ -n $qualification ]]; then
            stage_status status=failed "note=Frozen $name exited $code before sealing all decisions."
        fi
    fi
    exit "$code"
}
trap finish EXIT
attach() {
    local workflow=$1 title=$2 path=$3 resources=$4 total=$5 pattern=$6 unit=${7:-takes} process=${8:-} spec
    spec=$(jq -nc --arg wf "$workflow" --arg stage "$stage" --arg title "$title" --arg path "$path" \
        --arg scope "$resources" --argjson total "$total" --arg pattern "$pattern" --arg unit "$unit" --arg process "$process" \
        '{workflow:$wf,stage:$stage,curriculum:"phosphor-voice",kind:"eval",type:"regex",path:$path,title:$title,
          pattern:$pattern,total:$total,unit:$unit,resources:($scope|split(",")),start_on_progress:true,complete_on_total:false}
          + (if $process=="" then {} else {process:$process,on_exit:"running"} end)')
    python3 -m training_suite.observatory attach "$spec" >/dev/null || true
}
measure() {
    local id=$1 title=$2 total=$3 file=$4 pattern=$5; shift 5
    phase="$owner-$id"
    touch "$out/$file"
    obs "$phase" curriculum=phosphor-voice "stage=$stage" kind=eval status=running "title=$title" "total=$total" unit=takes "resources=cpu,path:$out"
    attach "$phase" "$title" "$out/$file" "cpu,path:$out" "$total" "$pattern"
    "$@" > "$out/$file" 2>&1
    detach "$phase"
    obs "$phase" status=done "done=$total" "resources=path:$out" "log=Completed. Retained $file in the $name receipt."
    phase=
}
qualify=("$cpu" experiments/sophon-voice/qualify_native_affect.py)
cohort_args=(--out "$out" --hold "$hold" --cohort "$name")
schedule_args=()
if [[ -n ${AFFECT_STRENGTH_CHECK:-} ]]; then
    obs "$owner" curriculum=phosphor-voice "stage=$stage" kind=eval status=waiting "resources=path:$out" \
        'log=Wait for the sealed fitting-only strength and word decisions before opening this cohort.'
    while systemctl --user is-active --quiet phosphor-voice-four-affect-strength-word-check.service; do sleep 15; done
    schedule=$AFFECT_STRENGTH_CHECK/affect-strength-schedule.json
    if [[ ! -s $schedule ]]; then
        obs "$owner" curriculum=phosphor-voice "stage=$stage" kind=eval status=skipped \
            'log=Fitting-only calibration did not seal a passing strength schedule. This cohort remains unopened.'
        exit 0
    fi
    sha256sum --strict --status -c "$AFFECT_STRENGTH_CHECK/evidence.sha256"
    schedule_pin=$(sha "$schedule")
    rg -Fxq -- "$schedule_pin  $schedule" "$AFFECT_STRENGTH_CHECK/evidence.sha256"
    schedule_args=(--strength-schedule "$schedule" --strength-schedule-sha256 "$schedule_pin")
fi
if [[ $name == reserve ]]; then
    [[ -n $development ]] || { echo 'Reserve evaluation requires a development receipt directory.' >&2; exit 2; }
    cohort_args+=(--development "$development")
fi
verify_plan
verify_affect_scoring_assets
"$cpu" -c 'import huggingface_hub, pyarrow.parquet, soundfile'
regex='^(?P<done>[0-9]+)/(?P<total>[0-9]+) '
word_takes=$((n*${#styles[@]}))
directed=$((word_takes*${#arms[@]}))
reference_takes=$((n*(${#styles[@]}+1)))
if [[ $mode != --score-only ]]; then
    obs "$owner" curriculum=phosphor-voice "stage=$stage" kind=eval status=waiting "title=Qualify four affect directions on fresh $name speech" \
        done=0 "total=$render_total" unit=renders "resources=path:$out" \
        "log=Waiting for the qualified checkpoint to release the frozen $name panel."
    while systemctl --user is-active --quiet "$fit_unit"; do sleep 15; done
    if [[ $name == reserve ]] && { [[ ! -s $development/qualification.sha256 ]] ||
            ! jq -e '.passed_development_screen==true' "$development/decision.json" >/dev/null; }; then
        obs "$owner" status=skipped 'log=The development gates did not release the independently registered reserve. Its source audio remains sealed.'
        exit 0
    fi
    if [[ ! -s $fit/fit-evidence.sha256 ]]; then
        obs "$owner" status=skipped 'log=The native fit ended without sealed optimizer evidence. The two fresh audio cohorts remain sealed.'
        exit 0
    fi
    verify_plan
    sha256sum --strict --status -c "$fit/fit-evidence.sha256" "$source_dir/evidence.sha256"
    if ! jq -e '.best != null' "$fit/fit/summary.json" >/dev/null; then
        obs "$owner" status=skipped 'log=The optimizer selected no checkpoint. The two fresh audio cohorts remain sealed.'
        exit 0
    fi
    condition=$(jq -er '.best.condition_sha256' "$fit/fit/summary.json")
    rg -Fxq -- "$condition  $fit/fit/conditions.safetensors" "$fit/fit-evidence.sha256"
    "${qualify[@]}" ready "${cohort_args[@]}" "${schedule_args[@]}" --fit "$fit" --source "$source_dir/four-affect-targets.json"
    obs "$owner" status=running "resources=cpu,path:$out" "log=Checkpoints and cohort release verified. Read only the registered $name takes."
    measure human-references "Capture exact frozen human $name references" "$reference_takes" human/capture.log \
        '^progress (?P<done>[0-9]+)/(?P<total>[0-9]+) ' "$cpu" -u experiments/sophon-voice/capture_native_affect_references.py \
        --out "$out" --hold "$hold" --cohort "$name"
    "${qualify[@]}" bind "${cohort_args[@]}"

    if [[ $qualification == emitted ]]; then
        obs "$owner" status=waiting "resources=path:$out" 'log=The independent panel is bound and waiting for GPU 1 peer coordination.'
        ledger "Proposing a shared GPU 1 scope for $render_total original Talker $name takes after a five-minute coordination window. Other GPU placements remain with their current owners."
        sleep 300
    fi
    for ((attempt=1; ; attempt++)); do
        obs "$owner" status=waiting "resources=path:$out" 'log=Waiting for a shared single-GPU lease to render the original Talker.'
        docker gpu discover > "$out/broker-$attempt.json"
        if jq -e '.available and (.gpu_health.admission_blocked|not) and (.inference_hold.active|not)' "$out/broker-$attempt.json" >/dev/null &&
            placement=$(python3 -m training_suite.observatory fit --want 8500 --floor 7600 --gpus "${AFFECT_QUALIFICATION_GPUS:-0,1,2}" --shell); then
            eval "$placement"
            scope="gpu:$FIT_INDEX,lease:$owner,path:$out"
            ledger "Requesting $FIT_MIB MiB on GPU $FIT_INDEX to render $render_total frozen original Talker takes. Peer reservations are preserved."
            logfile="$out/render-$attempt.log"
            touch "$logfile"
            process=$(python3 - "$runner" "$out" <<'PROCESS'
import re
import sys
print(r"^/bin/bash " + re.escape(sys.argv[1]) + " " + re.escape(sys.argv[2]) + r" .* --render GPU-")
PROCESS
            )
            attach "$owner" "Render four graded affect controls on $name" "$logfile" "$scope" "$render_total" \
                '^render (?P<done>[0-9]+)/(?P<total>[0-9]+) ' renders "$process"
            code=0
            docker gpu run --owner "$owner" --gpu "$FIT_UUID" --vram-mib "$FIT_MIB" --expected-duration 1200 --ttl 120 \
                --justification "Frozen reader-disjoint four-direction original Talker $name evaluation" \
                --ready-timeout 240 --ready-command "test -s '$out/stock/$first/stock/ready.json'" -- \
                /bin/bash -c 'touch "$1"; shift; exec /bin/bash "$@"' _ "$out/worker-$attempt.started" \
                "$runner" "$out" "$fit" "$hold" --render "$FIT_UUID" "$FIT_MIB" > "$logfile" 2>&1 || code=$?
            if ((code == 0)) && rg -q "^render $render_total/$render_total " "$logfile"; then break; fi
            detach "$owner"
            if [[ -e $out/worker-$attempt.started ]] || ! rg -q '(insufficient VRAM after existing external lease reservations|requests on the requested GPU scope did not drain|GPU scope is reserved for a cooperative handoff requester)' "$logfile"; then
                exit "$((code == 0 ? 1 : code))"
            fi
            ledger 'The broker refused admission before the worker started. Returned to the queue.'
        fi
        sleep 20
    done
    until docker gpu discover > "$out/broker-final.json" &&
            jq -e --arg owner "$owner" '[.active_leases[],.idle_leases[]?]|all(.owner!=$owner)' "$out/broker-final.json" >/dev/null; do
        sleep 10
    done
    ledger 'Verified the native render lease released. CPU scoring follows.'
else
    sha256sum --strict --status -c "$fit/fit-evidence.sha256" "$source_dir/evidence.sha256"
    jq -e --arg hold "$(sha "$hold")" --arg fit "$(sha "$fit/fit/summary.json")" \
        '.hold_sha256==$hold and .fit_sha256==$fit' "$out/access.json" >/dev/null
    jq -e --arg owner "$owner" '[.active_leases[],.idle_leases[]?]|all(.owner!=$owner)' "$out/broker-final.json" >/dev/null
    rg -q "^render $render_total/$render_total " "$out"/render-*.log
    obs "$owner" status=running "done=$render_total" "resources=cpu,path:$out" 'log=Resuming both CPU word checks from the verified complete native captures.'
fi
detach "$owner"
obs "$owner" status=running "done=$render_total" "resources=cpu,path:$out" 'log=All original native comparisons rendered. Scoring two word clocks, voice similarity and acoustic strength.'
verify_plan
export CUDA_VISIBLE_DEVICES=''
export LD_LIBRARY_PATH="/usr/lib/x86_64-linux-gnu${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
voice_sha=dca0af81d8862fe22b42f110341666bd029079446cbf3a1b76e0bdc9b3d40de1
registration=(--registration "$out/registration.json" --registration-sha256 "$(sha "$out/registration.json")" --voice-sha256 "$voice_sha")
asr_args=("${registration[@]}" --asr "$asr" --asr-sha256 "$asr_sha"
          --speaker-model "$speaker" --speaker-model-sha256 "$speaker_sha"
          --voice "$model/voices/chelsie.safetensors" --asr-device cpu)
score=experiments/sophon-voice/score_native_delivery.py
measure whisper-stock 'Score original Talker words and voice similarity' "$word_takes" stock-score.log "$regex" \
    "$cpu" -u "$score" lexical "${asr_args[@]}" --phase stock --out "$out/stock-score"
measure whisper-candidate 'Score four graded affect directions on Whisper' "$directed" candidate-score.log "$regex" \
    "$cpu" -u "$score" lexical "${asr_args[@]}" --phase candidate --fit "$fit/fit/summary.json" \
    --fit-sha256 "$(sha "$fit/fit/summary.json")" --out "$out/candidate-score"
measure acoustic 'Compare native strength against recorded human references' "$((reference_takes+word_takes+directed))" acoustic-report.log "$regex" \
    "$native" -u "$out/native-entry.py" "$score" report "${registration[@]}" --corpus "$out/human-corpus.json" --human-targets "$out/training-features.json" \
    --stock-score "$out/stock-score/summary.json" --stock-score-sha256 "$(sha "$out/stock-score/summary.json")" \
    --candidate-score "$out/candidate-score/summary.json" --candidate-score-sha256 "$(sha "$out/candidate-score/summary.json")" --out "$out/report.json"
"$cpu" "$out/score-ctc.py" stage --out "$out" --fit "$fit" --voice "$voice_sha"
measure ctc 'Score native words on the independent CTC clock' "$((word_takes+directed))" ctc.log "$regex" \
    "$cpu" -u experiments/sophon-voice/audit_opening_breath.py align --device cpu --model "$aligner/wav2vec2" \
    --aligner "$aligner/aligner.json" --aligner-sha256 "$aligner_sha" \
    --inputs "$out/ctc-input.json" --inputs-sha256 "$(sha "$out/ctc-input.json")" --out "$out/ctc" --include-word-offsets --progress
"$cpu" "$out/score-ctc.py" score --out "$out"
verify_plan
"${qualify[@]}" decide "${cohort_args[@]}" --fit "$fit"
"$cpu" experiments/sophon-voice/presentation/build_report.py --manifest "$out/report-manifest.json" \
    --input-root "$(dirname "$(dirname "$out")")" --out "$out/listening-report"
sha256sum "$out"/{registration.json,access.json,training-features.json,human/audio.json,report.json,ctc-score.json,decision.json,report-manifest.json,listening-report/results.json} > "$out/qualification.sha256"
status=failed
if jq -e --arg cohort "$name" '.["passed_"+$cohort+"_screen"]' "$out/decision.json" >/dev/null; then status="done"; fi
obs "$owner" "status=$status" "done=$render_total" "resources=path:$out" \
    "log=Frozen $name decisions sealed. $(jq -c .gates "$out/decision.json"). Live validation retains separate gates."
if [[ -n $qualification ]]; then
    stage_status "status=$status" "note=Frozen graded $name decisions sealed. $(jq -c .gates "$out/decision.json")."
fi
