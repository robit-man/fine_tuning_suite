#!/usr/bin/env bash
# Run only the frozen, fresh optimizer panel after a qualified guarded fit.
set -Eeuo pipefail
umask 077
cd "$(dirname "$(realpath "$0")")/../.."
if [[ ${1:-} == --authorized-emitted ]]; then
    fit_root=$2 out=$3 access_pin=$4
    stage=parity-native-four-affect-emitted-held
    owner=phosphor-voice-emitted-effort-held
else
    fit_root=$1 reservation=$2 fit_service=$3 out=$4 prior_plan=$5
    stage=parity-native-four-affect-expansion-fresh-optimizer
    owner=phosphor-voice-esd-fresh-optimizer
fi
native=/eval/speech-to-speech/environments/sophon-32b-e2e/.venv/bin/python
cpu=$PWD/.venv-test/bin/python
model=/eval/fine-tuning-suite/phosphor-prism/receipts/prism-harness-audio-buffer-recovery.ZssO13/model
upstream=$PWD/runs/sophon-omni-native/intake/sophon
entry=$fit_root/native-entry.py
source experiments/sophon-voice/native_affect_scoring_assets.sh
export PYTHONPATH="$PWD:$PWD/experiments/sophon-voice:/eval/fine-tuning-suite/sophon-omni-native/dependencies/native-runtime"
export OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 OPENBLAS_NUM_THREADS=1
export LD_LIBRARY_PATH="/usr/lib/x86_64-linux-gnu${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
sha() { sha256sum "$1" | cut -d ' ' -f 1; }
obs() { python3 -m training_suite.observatory push "$1" curriculum=phosphor-voice stage="$stage" kind=eval "${@:2}" >/dev/null || true; }
ledger() {
    {
        flock -x 8
        printf '\n## %s · Phosphor voice → Neural Commits and Adjacent · Fresh optimizer evaluation\n\n- %s\n' "$(date '+%F %R %Z')" "$*" >&8
    } 8>>/work/chat/gpu-use.md
}
attach() {
    local flow=$1 path=$2 type=$3 pattern=$4 resources=$5 total=$6 process=${7:-} spec
    spec=$(jq -nc --arg flow "$flow" --arg stage "$stage" --arg path "$path" --arg type "$type" \
      --arg pattern "$pattern" --arg resources "$resources" --arg process "$process" --argjson total "$total" '{
        workflow:$flow,curriculum:"phosphor-voice",stage:$stage,kind:"eval",type:$type,path:$path,
        pattern:$pattern,resources:($resources|split(",")),total:$total,
        process:$process,on_exit:"running",complete_on_total:false
      }')
    python3 -m training_suite.observatory attach "$spec" >/dev/null || true
}
detach() { python3 -m training_suite.observatory detach "$1:$2" >/dev/null || true; }
prepare=("$native" -u "$entry" experiments/sophon-voice/prepare_fresh_native_effort.py)
trap 'obs "$owner" status=failed "log=Fresh optimizer qualification stopped. Keep the pinned access, execution and diagnostic receipts in $out."' ERR
if [[ ${1:-} == --authorized-emitted ]]; then
    [[ $(sha "$out/access.json") == "$access_pin" ]]
    reservation=$(jq -er '.inputs.reservation.path' "$out/access.json")
    [[ $(sha "$reservation") == "$(jq -er '.inputs.reservation.sha256' "$out/access.json")" ]]
    fresh_cases=$(jq -er '(.cases|length) * (.style_order|length)' "$reservation")
else
    obs "$owner" status=waiting title='Qualify the fixed expanded Talker condition on fresh held speech' \
        "resources=path:$out" 'log=Wait for a passing sealed guarded fit. The 36 reserved scripts are metadata only.'
    while systemctl --user is-active --quiet "$fit_service"; do sleep 10; done
    sha256sum --strict --quiet -c "$fit_root/condition-fit-evidence.sha256" "$fit_root/fresh-optimizer-plan.sha256" \
        "$fit_root/fresh-optimizer-execution.sha256"
    if ! jq -e '.best != null' "$fit_root/condition-fit/summary.json" >/dev/null; then
        obs "$owner" status=skipped 'log=The guarded fit did not qualify a checkpoint. All fresh optimizer and independent audio stays sealed.'
        exit 0
    fi
    plan=$fit_root/fresh-optimizer-plan.json
    jq -e --arg path "$prior_plan" --arg pin "$(sha "$prior_plan")" \
        'any(.input_metadata[]; .path==$path and .sha256==$pin)' "$plan" >/dev/null
    audit=$(jq -er '.inputs.audit.path' "$prior_plan")
    calibration=$(jq -er '.inputs.calibration.path' "$prior_plan")
    fresh_cases=$(jq -er '.denominators.human_recordings' "$plan")
    obs "$owner" status=running "resources=cpu,path:$out" 'log=Check the exact fitted checkpoint and all inner guards before authorizing access to the fresh human pairs.'
    "${prepare[@]}" authorize --plan "$plan" --plan-sha256 "$(sha "$plan")" \
        --reservation "$reservation" --fit-root "$fit_root" --fit-seal "$(sha "$fit_root/condition-fit-evidence.sha256")" \
        --audit "$audit" --audit-sha256 "$(jq -er '.inputs.audit.sha256' "$prior_plan")" \
        --calibration "$calibration" --calibration-sha256 "$(jq -er '.inputs.calibration.sha256' "$prior_plan")" --out "$out"
    access_pin=$(sha "$out/access.json")
fi
obs "$owner" status=running "resources=cpu,path:$out" 'log=The selected condition and fresh metadata passed their access checks. Acquiring the original held human takes.'
obs "$owner-human" status=running title='Capture all original fresh optimizer reference recordings' \
    done=0 "total=$fresh_cases" "resources=cpu,path:$out"
touch "$out/acquisition.log"
attach "$owner-human" "$out/acquisition.log" regex '^progress (?P<done>[0-9]+)/(?P<total>[0-9]+) fresh-optimizer PCM ' \
    "cpu,path:$out" "$fresh_cases"
"${prepare[@]}" capture --root "$out" --access-pin "$access_pin" >"$out/acquisition.log" 2>&1
detach "$owner-human" regex
obs "$owner-human" status=done "done=$fresh_cases" "total=$fresh_cases" "resources=path:$out" \
    'log=Complete original 24 kHz held reference waveforms, preserving all 36 pairs by direction.'
export CUDA_VISIBLE_DEVICES=''
"${prepare[@]}" prepare-render --root "$out" --access-pin "$access_pin" --audio-pin "$(sha "$out/human/audio.json")" \
    >"$out/prepare-render.log" 2>&1
run=$out/plan
pin=$(sha "$run/search.json")
total=$(jq -er '.trials|length' "$run/search.json")
sha256sum "$out/access.json" "$out/human/audio.json" "$run"/{search.json,panel.json,proposals.safetensors,vectors.safetensors} \
    >"$out/frozen-panel.sha256"
obs "$owner" status=waiting "resources=path:$out" \
    "log=All human targets and $total original Talker trial vectors are frozen. Waiting for GPU 1 peer coordination."
ledger "The guarded condition passed its inner fit. Proposing a shared 13,700 MiB GPU 1 scope for $total fresh optimizer waveforms after a five-minute peer window. Estimate 18 minutes using previous exact replay seconds per clip with additional startup and cleanup. GPU 2 remains available for peers."
until (( $(date +%s) >= $(stat -c %Y "$out/frozen-panel.sha256") + 300 )); do sleep 15; done
cp /work/chat/gpu-use.md "$out/peer-chat-at-admission.md"
for ((attempt=1; ; attempt++)); do
    docker gpu discover >"$out/broker-$attempt.json"
    if ! jq -e '.available and (.gpu_health.admission_blocked|not) and (.inference_hold.active|not)' "$out/broker-$attempt.json" >/dev/null ||
        ! placement=$(python3 -m training_suite.observatory fit --want 13700 --floor 10500 --gpus 1 --shell); then
        sleep 25
        continue
    fi
    eval "$placement"
    [[ "$FIT_UUID" == GPU-170a99ee-850f-2182-1050-4e8d3c87b6b0 ]]
    scope="gpu:1,lease:$owner-render,path:$out"
    ledger "Requesting $FIT_MIB MiB on the agreed GPU 1 for $total fresh optimizer captures. All workloads keep their scoped GPU placements."
    obs "$owner" status=running "resources=$scope" 'log=Rendering the sealed optimizer comparison on the original Talker.'
    obs "$owner-render" status=running title='Render the fresh held comparison on the original Talker' \
        "resources=$scope" "total=$total" done=0
    process=$(python3 -c 'import re, sys; print(r"[/]python -u .*search_native_effort\.py render --root " + re.escape(sys.argv[1]) + " ")' "$run")
    attach "$owner-render" '' glob "$run/render/take-*.json" "$scope" "$total" "$process"
    code=0
    docker gpu run --owner "$owner-render" --gpu "$FIT_UUID" --vram-mib "$FIT_MIB" --ttl 120 --expected-duration 1080 \
        --justification "Render $total frozen optimizable Talker recordings with original replay" \
        --ready-timeout 240 --ready-command "test -s '$run/render/ready.json'" -- \
        /bin/bash -c 'printf "%s\n" "$$" >"$1"; shift; exec "$@"' _ "$out/worker-$attempt.started" \
        "$native" -u "$entry" experiments/sophon-voice/search_native_effort.py render --root "$run" \
        --search-sha256 "$pin" --upstream "$upstream" --model "$model" --gpu "$FIT_UUID" --memory-mib "$((FIT_MIB-400))" \
        >"$out/render-$attempt.log" 2>&1 || code=$?
    detach "$owner-render" glob
    if ((code == 0)); then break; fi
    if [[ -e "$out/worker-$attempt.started" ]] ||
        ! rg -q 'insufficient VRAM|scope is reserved|did not drain' "$out/render-$attempt.log"; then
        obs "$owner-render" status=failed "log=Fresh held renderer exited $code. Check the complete immutable trial plan and partial render log."
        exit "$code"
    fi
    obs "$owner" status=waiting "resources=path:$out"
    obs "$owner-render" status=waiting "resources=path:$out" 'log=Broker declined the scope before startup. Waiting for the same shared GPU 1 placement.'
    sleep 25
done
jq -e --argjson count "$total" '.planned==$count and .completed==$count and .replay_exact==$count' "$run/render/summary.json" >/dev/null
python3 -m training_suite.observatory.release_gpu_scope --owner "$owner-render" --gpu "$FIT_UUID" \
    --worker-pid "$(cat "$out/worker-$attempt.started")" --out "$out/broker-released.json" >"$out/release.log" 2>&1
sha256sum "$run"/render/{summary,source}.json "$out/broker-released.json" "$out/frozen-panel.sha256" >"$out/render-evidence.sha256"
obs "$owner-render" status=done "done=$total" "total=$total" "resources=path:$out"
ledger "Broker verified release of GPU 1 after $total original Talker waveforms and exact replays. Scoring uses CPU."
score=("$native" -u "$entry" experiments/sophon-voice/score_native_effort_search.py)
report=(env "PYTHONPATH=$PYTHONPATH:$PWD/experiments/sophon-voice/presentation"
    "$native" -u "$entry" experiments/sophon-voice/presentation/native_effort_held_report.py --run "$run" --root "$out" \
    --plan-sha256 "$pin" --render-sha256 "$(sha "$run/render/summary.json")" --source-sha256 "$(sha "$run/render/source.json")")
obs "$owner" status=running "resources=cpu,path:$out" "log=Score the $total original waveforms and prepare the listening comparison."
"${report[@]}" --manifest "$out/preview-manifest.json" --out "$out/preview" >"$out/preview.log" 2>&1 || \
    obs "$owner" 'log=The listening preview build needs a retry. Continue both registered scoring clocks.'
"${score[@]}" acoustic --root "$run" --search-sha256 "$pin" --render-sha256 "$(sha "$run/render/summary.json")" \
    >"$out/acoustic.log" 2>&1
amount=$(jq -er '.candidate_clips_to_transcribe|select(.>0)' "$run/acoustic.json")
verify_affect_scoring_assets
for clock in ctc whisper; do
    obs "$owner-$clock" status=running "resources=cpu,path:$out" "total=$amount" done=0 title="Check fresh held words on $clock"
    touch "$out/$clock.log"
done
attach "$owner-ctc" "$out/ctc.log" regex '^(?P<done>[0-9]+)/(?P<total>[0-9]+) take-' "cpu,path:$out" "$amount"
attach "$owner-whisper" "$out/whisper.log" regex '^Whisper recordings (?P<done>[0-9]+)/(?P<total>[0-9]+)' "cpu,path:$out" "$amount"
"$cpu" -u experiments/sophon-voice/audit_opening_breath.py align --device cpu --model "$aligner/wav2vec2" \
    --aligner "$aligner/aligner.json" --aligner-sha256 "$aligner_sha" --inputs "$run/ctc-input.json" \
    --inputs-sha256 "$(sha "$run/ctc-input.json")" --out "$run/ctc" --include-word-offsets --progress >"$out/ctc.log" 2>&1 &
ctc_pid=$!
whisper=("$cpu" -u experiments/sophon-voice/audit_playback_words.py --temperature-zero --progress)
if [[ -s $fit_root/approved-word-shards ]]; then
    proof=$(cat "$fit_root/approved-word-shards")
    if sha256sum --strict --quiet -c "$proof/equivalence.sha256"; then
        cp "$proof/equivalence.sha256" "$out/word-clock-shard-equivalence.sha256"
        whisper=("$cpu" -u experiments/sophon-voice/shard_playback_word_audit.py --workers 3)
        obs "$owner-whisper" 'log=Three independent workers reproduced the prior full receipts on 48 fixed original waveforms. Score the fresh panel with the same CPU model and temperature-zero decoder.'
    fi
fi
"${whisper[@]}" --catalog "$run/whisper-catalog.json" --catalog-sha256 "$(sha "$run/whisper-catalog.json")" \
    --asr "$asr" --asr-sha256 "$asr_sha" --out "$run/whisper.json" >"$out/whisper.log" 2>&1 &
whisper_pid=$!
failures=0
for clock in ctc whisper; do
    pid="${clock}_pid"
    status=done
    if ! wait "${!pid}"; then status=failed; failures=$((failures + 1)); fi
    detach "$owner-$clock" regex
    if [[ "$status" == done ]]; then
        obs "$owner-$clock" status=done "done=$amount" "total=$amount" "resources=path:$out"
    else
        obs "$owner-$clock" status=failed "log=Inspect $out/$clock.log."
    fi
done
(( failures == 0 ))
"${score[@]}" decide --root "$run" --search-sha256 "$pin" --acoustic-sha256 "$(sha "$run/acoustic.json")" \
    --ctc "$run/ctc/summary.json" --ctc-sha256 "$(sha "$run/ctc/summary.json")" --aligner-sha256 "$aligner_sha" \
    --whisper "$run/whisper.json" --whisper-sha256 "$(sha "$run/whisper.json")" --asr-sha256 "$asr_sha"
sha256sum "$run"/{acoustic.json,validation-decision.json,ctc/summary.json,whisper.json} "$out/render-evidence.sha256" \
    >"$out/validation-evidence.sha256"
"${report[@]}" --manifest "$out/scored-manifest.json" --out "$out/report" --acoustic-sha256 "$(sha "$run/acoustic.json")" \
    --decision-sha256 "$(sha "$run/validation-decision.json")" >"$out/report.log" 2>&1 || \
    obs "$owner" 'log=The scored comparison build needs a retry. The sealed acoustic and word decisions remain usable.'
summary=$(jq -c '{passed_optimizer_validation,gates,changed_styles}' "$run/validation-decision.json")
if jq -e '.passed_optimizer_validation' "$run/validation-decision.json" >/dev/null; then
    "$native" -u "$entry" experiments/sophon-voice/search_native_effort.py seal-validation \
        --root "$run" --search-sha256 "$pin" --validation-decision-sha256 "$(sha "$run/validation-decision.json")" \
        --out "$out/independent-candidate"
    obs "$owner" status=done "done=$total" "total=$total" "resources=path:$out" \
        "log=Fresh held gates passed. The exact condition is sealed for separate independent development. $summary"
else
    obs "$owner" status=failed "done=$total" "total=$total" "resources=path:$out" \
        "log=Fresh held decision missed its registered gates. Independent development and reserve audio stay sealed. $summary"
fi
