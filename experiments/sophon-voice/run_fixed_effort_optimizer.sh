#!/usr/bin/env bash
# Run fresh optimizer validation only after the protected fitting decision is sealed.
set -Eeuo pipefail
umask 077
cd "$(dirname "$(realpath "$0")")/../.."
q=$1 entry=$2 model=$3 upstream=$4
owner=phosphor-voice-protected-affect-optimizer
stage=parity-native-affect-protected-optimizer-access
gpu=GPU-170a99ee-850f-2182-1050-4e8d3c87b6b0
root=$q/optimizer
cpu=$PWD/.venv-test/bin/python
native=(/eval/speech-to-speech/environments/sophon-32b-e2e/.venv/bin/python -u "$entry")
source experiments/sophon-voice/native_affect_scoring_assets.sh
export PYTHONPATH="$PWD:$PWD/experiments/sophon-voice:/eval/fine-tuning-suite/sophon-omni-native/dependencies/native-runtime"
export OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 OPENBLAS_NUM_THREADS=1
export LD_LIBRARY_PATH="/usr/lib/x86_64-linux-gnu${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
sha() { sha256sum "$1" | cut -d ' ' -f 1; }
obs() { python3 -m training_suite.observatory push "$1" curriculum=phosphor-voice stage="$stage" kind=eval "${@:2}" >/dev/null || true; }
ledger() {
    {
        flock -x 8
        printf '\n## %s · Phosphor voice → Neural Commits and Adjacent · Protected affect optimizer validation\n\n- %s\n' "$(date '+%F %R %Z')" "$*" >&8
    } 8>>/work/chat/gpu-use.md
}
watch_log() {
    local spec
    spec=$(jq -nc --arg id "$1" --arg stage "$stage" --arg path "$2" --arg pattern "$3" --argjson total "$4" --arg resources "$5" \
        '{workflow:$id,curriculum:"phosphor-voice",stage:$stage,type:"regex",kind:"eval",path:$path,pattern:$pattern,total:$total,
          resources:($resources|split(",")),on_exit:"running",complete_on_total:false}')
    python3 -m training_suite.observatory attach "$spec" >/dev/null || true
}
detach() { python3 -m training_suite.observatory detach "$1:regex" >/dev/null || true; }
trap 'obs "$owner" status=failed "log=The fresh optimizer evaluator stopped. Inspect the sealed access receipt and the logs under $q."' ERR
sha256sum --strict --quiet -c "$q/optimizer-runner-execution.sha256"
obs "$owner" status=waiting 'title=Evaluate the protected decoder on 36 unseen optimizer scripts' "resources=path:$q" \
    'log=Await the sealed excitation-protected fitting and optimizer-access decisions. No unseen audio is opened before both.'
until [[ -s $q/optimizer-access-evidence.sha256 ]]; do
    if ! systemctl --user is-active --quiet phosphor-voice-protected-affect-optimizer-access.service; then
        if [[ -s $q/optimizer-access-evidence.sha256 ]]; then break; fi
        obs "$owner" status=skipped 'log=No optimizer-access seal was issued for the protected fit. All held speech stays closed.'
        exit 0
    fi
    sleep 15
done
sha256sum --strict --quiet -c "$q/optimizer-access-evidence.sha256"
access=$q/optimizer-access.json
access_pin=$(sha "$access")
evaluate=("${native[@]}" experiments/sophon-voice/evaluate_fixed_effort_optimizer.py)
export CUDA_VISIBLE_DEVICES=''
count=$(jq -er '.cases*(1+(.styles|length))' "$access")
touch "$q/optimizer-acquisition.log"
obs "$owner" status=running "resources=cpu,path:$q" 'log=The selected directions passed both fitting word clocks. Acquire the registered disjoint optimizer recordings.'
obs "$owner-human" status=running done=0 "total=$count" "resources=cpu,path:$q" 'title=Acquire original unseen optimizer speech'
watch_log "$owner-human" "$q/optimizer-acquisition.log" '^progress (?P<done>[0-9]+)/(?P<total>[0-9]+) fixed-frame-fresh-optimizer PCM' "$count" "cpu,path:$q"
"${evaluate[@]}" acquire --root "$root" --access "$access" --access-sha256 "$access_pin" >"$q/optimizer-acquisition.log" 2>&1
detach "$owner-human"
obs "$owner-human" status=done "done=$count" "total=$count" "resources=path:$root"
"${evaluate[@]}" plan --root "$root" --access "$access" --access-sha256 "$access_pin" \
    --human-sha256 "$(sha "$root/human/audio.json")" >"$q/optimizer-plan.log" 2>&1
search=$(sha "$root/search.json")
base=$(sha "$root/baseline/search.json")
baseline_total=$(jq -er '.trials|length' "$root/baseline/search.json")
protected_total=$(jq -er '.native_replay_jobs|length' "$root/search.json")
sha256sum "$root/search.json" "$root/baseline/"{search.json,panel.json,vectors.safetensors,proposals.safetensors} "$root/human/audio.json" >"$q/optimizer-panel.sha256"
obs "$owner" status=waiting "resources=path:$root" 'log=Original human targets and both native arms are frozen. Wait for the coordinated GPU 1 share.'
docker gpu discover >"$q/optimizer-broker-before.json"
ledger "Protected affect fitting qualified. Proposing up to 13,700 MiB shared on GPU 1 ($gpu) after a five-minute coordination window to render $baseline_total guarded or neutral takes and $protected_total matched decoder replays. Planning window 12 minutes. Please flag overlap here."
until (( $(date +%s) >= $(stat -c %Y "$q/optimizer-panel.sha256") + 300 )); do sleep 10; done
until docker gpu discover >"$q/optimizer-broker-admission.json" &&
    jq -e '.available and (.gpu_health.admission_blocked|not) and (.inference_hold.active|not)' "$q/optimizer-broker-admission.json" >/dev/null &&
    place=$(python3 -m training_suite.observatory fit --want 13700 --floor 10500 --gpus 1 --shell); do
    obs "$owner" status=waiting 'log=Waiting for a compatible shared GPU 1 scope for the original optimizer panel.'
    sleep 25
done
eval "$place"
[[ "$FIT_UUID" == "$gpu" ]]
scope="gpu:1,lease:$owner,path:$root"
ledger "Requesting $FIT_MIB MiB on GPU 1 for both sealed protected-affect optimizer arms."
obs "$owner" status=running "resources=$scope" 'log=Generate the fixed guarded and protected optimizer arms with matched seeds.'
touch "$q/optimizer-baseline.log" "$q/optimizer-replay.log"
obs "$owner-replay" status=running done=0 "total=$protected_total" "resources=$scope" 'title=Replay the protected decoder on disjoint Talker frames'
watch_log "$owner-replay" "$q/optimizer-replay.log" '^Protected optimizer waveform (?P<done>[0-9]+)/(?P<total>[0-9]+) ' "$protected_total" "$scope"
code=0
unset CUDA_VISIBLE_DEVICES
docker gpu run --owner "$owner" --gpu "$gpu" --vram-mib "$FIT_MIB" --ttl 120 --expected-duration 720 \
    --justification 'Generate matched protected affect arms on already authorized disjoint optimizer scripts' \
    --ready-timeout 240 --ready-command "test -s '$root/baseline/render/ready.json'" -- \
    /bin/bash -c '
        set -Eeuo pipefail
        echo "$$" >"$1/optimizer-worker.pid"
        q=$1 root=$2 entry=$3 model=$4 upstream=$5 gpu=$6 cap=$7 base=$8 selected=$9
        python=/eval/speech-to-speech/environments/sophon-32b-e2e/.venv/bin/python
        sha() { sha256sum "$1" | cut -d " " -f 1; }
        "$python" -u "$entry" experiments/sophon-voice/search_native_effort.py render --root "$root/baseline" --search-sha256 "$base" \
            --model "$model" --upstream "$upstream" --gpu "$gpu" --memory-mib "$cap" >"$q/optimizer-baseline.log" 2>&1
        exec "$python" -u "$entry" experiments/sophon-voice/evaluate_fixed_effort_optimizer.py render --root "$root" --search-sha256 "$selected" \
            --source-sha256 "$(sha "$root/baseline/render/source.json")" --original-sha256 "$(sha "$root/baseline/render/summary.json")" \
            --model "$model" --upstream "$upstream" --gpu "$gpu" --memory-mib "$cap" >"$q/optimizer-replay.log" 2>&1
    ' _ "$q" "$root" "$entry" "$model" "$upstream" "$gpu" "$((FIT_MIB-400))" "$base" "$search" >"$q/optimizer-broker.log" 2>&1 || code=$?
detach "$owner-replay"
if [[ -s $q/optimizer-worker.pid ]]; then
    python3 -m training_suite.observatory.release_gpu_scope --owner "$owner" --gpu "$gpu" \
        --worker-pid "$(cat "$q/optimizer-worker.pid")" --out "$q/optimizer-broker-released.json" >"$q/optimizer-release.log" 2>&1
    ledger "Broker verified release of GPU 1 after optimizer native rendering exited with code $code."
fi
((code == 0))
obs "$owner-replay" status=done "done=$protected_total" "total=$protected_total" "resources=path:$root"
sha256sum "$q/optimizer-panel.sha256" "$root/render/"{summary,source}.json "$q/optimizer-broker-released.json" >"$q/optimizer-render-evidence.sha256"

export CUDA_VISIBLE_DEVICES=''
score=("${native[@]}" experiments/sophon-voice/score_native_effort_search.py)
obs "$owner" status=running "resources=cpu,path:$root" 'log=Score exact zero and the original emitted acoustic and lexical gates on all selected unseen cases.'
"${score[@]}" acoustic --root "$root" --search-sha256 "$search" --render-sha256 "$(sha "$root/render/summary.json")" >"$q/optimizer-acoustic.log" 2>&1
total=$(jq -er '.candidate_clips_to_transcribe | select(.>0)' "$root/acoustic.json")
verify_affect_scoring_assets
for clock in ctc whisper; do
    touch "$q/optimizer-$clock.log"
    obs "$owner-$clock" status=running done=0 "total=$total" "resources=cpu,path:$root" "title=Verify disjoint optimizer words on $clock"
done
watch_log "$owner-ctc" "$q/optimizer-ctc.log" '^(?P<done>[0-9]+)/(?P<total>[0-9]+) ' "$total" "cpu,path:$root"
watch_log "$owner-whisper" "$q/optimizer-whisper.log" '^Whisper recordings (?P<done>[0-9]+)/(?P<total>[0-9]+)' "$total" "cpu,path:$root"
"$cpu" -u experiments/sophon-voice/audit_opening_breath.py align --device cpu --model "$aligner/wav2vec2" \
    --aligner "$aligner/aligner.json" --aligner-sha256 "$aligner_sha" --inputs "$root/ctc-input.json" \
    --inputs-sha256 "$(sha "$root/ctc-input.json")" --out "$root/ctc" --include-word-offsets --progress >"$q/optimizer-ctc.log" 2>&1 &
ctc_pid=$!
whisper=("$cpu" -u experiments/sophon-voice/audit_playback_words.py --temperature-zero --progress)
proof=$(cat "$(dirname "$entry")/approved-word-shards")
if sha256sum --strict --quiet -c "$proof/equivalence.sha256"; then
    cp "$proof/equivalence.sha256" "$q/optimizer-word-clock-shard-equivalence.sha256"
    whisper=("$cpu" -u experiments/sophon-voice/shard_playback_word_audit.py --workers 3)
fi
"${whisper[@]}" --catalog "$root/whisper-catalog.json" --catalog-sha256 "$(sha "$root/whisper-catalog.json")" \
    --asr "$asr" --asr-sha256 "$asr_sha" --out "$root/whisper.json" >"$q/optimizer-whisper.log" 2>&1 &
whisper_pid=$!
errors=0
for clock in ctc whisper; do
    pid=${clock}_pid
    if wait "${!pid}"; then
        obs "$owner-$clock" status=done "done=$total" "total=$total" "resources=path:$root"
    else
        errors=$((errors+1))
        obs "$owner-$clock" status=failed "log=Inspect $q/optimizer-$clock.log."
    fi
    detach "$owner-$clock"
done
((errors == 0))
"${score[@]}" decide --root "$root" --search-sha256 "$search" --acoustic-sha256 "$(sha "$root/acoustic.json")" \
    --ctc "$root/ctc/summary.json" --ctc-sha256 "$(sha "$root/ctc/summary.json")" --aligner-sha256 "$aligner_sha" \
    --whisper "$root/whisper.json" --whisper-sha256 "$(sha "$root/whisper.json")" --asr-sha256 "$asr_sha"
sha256sum "$root/"{search,acoustic,validation-decision}.json "$root/ctc/summary.json" "$root/whisper.json" "$q/optimizer-render-evidence.sha256" >"$q/optimizer-validation-evidence.sha256"
if jq -e .passed_optimizer_validation "$root/validation-decision.json" >/dev/null; then
    obs "$owner" status=done "resources=path:$root" 'log=Original disjoint optimizer evaluation passed exact zero, effort and both word gates. Subsequent independent development is a separate gate.'
else
    obs "$owner" status=failed "resources=path:$root" 'log=At least one frozen optimizer gate missed. The independent development and reserve remain sealed.'
fi
