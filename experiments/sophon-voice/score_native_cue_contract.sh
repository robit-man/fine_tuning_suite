#!/usr/bin/env bash
set -Eeuo pipefail
umask 077

if (($# != 3)); then
    printf 'Usage: %s CAPTURE_DIRECTORY CAPTURE_UNIT queued|direct\n' "$0" >&2
    exit 2
fi
out=$(realpath -m -- "$1")
unit=$2
route=$3
case "$route" in
    queued) component=() ;;
    direct) component=(--component) ;;
    *) exit 2 ;;
esac

cd "$(dirname "$0")/../.."
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2
export PYTHONPATH="$PWD:$PWD/experiments/sophon-voice"
cpu="$PWD/.venv-test/bin/python"
program=experiments/sophon-voice/evaluate_native_cue_contract.py
registration=experiments/sophon-voice/native_cue_contract_panel.json
owner="phosphor-voice-native-cue-contract-$route-score"
stage=parity-live-native-cue-contract
sha() { sha256sum "$1" | cut -d ' ' -f 1; }
obs() {
    python3 -m training_suite.observatory push "$1" curriculum=phosphor-voice stage="$stage" kind=eval \
        "resources=cpu,path:$out" "${@:2}" >/dev/null || true
}
trap 'obs "$owner" status=failed "log=Scoring stopped. Inspect the scorer journal and preserve the original capture."' ERR
obs "$owner" status=waiting "title=Score $route native cue speech with CPU recognizers" \
    'log=Waiting for the registered serial capture to finish.'
while systemctl --user is-active --quiet "$unit"; do
    sleep 5
done

source experiments/sophon-voice/native_affect_scoring_assets.sh
verify_affect_scoring_assets
obs "$owner" status=running 'log=Verifying recorded inputs, original PCM digests, and the audio denominator.'
pin=$(jq -er .registration_sha256 "$out/request-plan.json")
"$cpu" "$program" catalog "${component[@]}" --out "$out" --registration "$registration" --registration-sha256 "$pin"
total=$(jq -er '.cases|length' "$out/whisper-input.json")

watch_clock() {
    local id="$owner-$1" spec
    touch "$out/$1.log"
    obs "$id" status=running done=0 "total=$total" "title=Score $route cue speech with $1"
    spec=$(jq -nc --arg id "$id" --arg stage "$stage" --arg path "$out/$1.log" --arg pattern "$2" \
        --argjson total "$total" '{workflow:$id,curriculum:"phosphor-voice",stage:$stage,type:"regex",
          kind:"eval",path:$path,pattern:$pattern,total:$total,on_exit:"running",complete_on_total:false}')
    python3 -m training_suite.observatory attach "$spec" >/dev/null || true
}
watch_clock ctc '^(?P<done>[0-9]+)/(?P<total>[0-9]+) '
watch_clock whisper '^Whisper recordings (?P<done>[0-9]+)/(?P<total>[0-9]+)'
"$cpu" -u experiments/sophon-voice/audit_opening_breath.py align --device cpu --model "$aligner/wav2vec2" \
    --aligner "$aligner/aligner.json" --aligner-sha256 "$aligner_sha" --inputs "$out/ctc-input.json" \
    --inputs-sha256 "$(sha "$out/ctc-input.json")" --out "$out/ctc" --include-word-offsets --progress >"$out/ctc.log" 2>&1 &
ctc_job=$!
"$cpu" -u experiments/sophon-voice/shard_playback_word_audit.py --workers 3 --catalog "$out/whisper-input.json" \
    --catalog-sha256 "$(sha "$out/whisper-input.json")" --asr "$asr" --asr-sha256 "$asr_sha" \
    --out "$out/whisper.json" >"$out/whisper.log" 2>&1 &
whisper_job=$!

errors=0
for clock in ctc whisper; do
    job=${clock}_job
    if wait "${!job}"; then
        obs "$owner-$clock" status=done "done=$total" "total=$total" 'log=CPU scoring sealed.'
    else
        obs "$owner-$clock" status=failed "log=See $out/$clock.log."
        errors=$((errors + 1))
    fi
    python3 -m training_suite.observatory detach "$owner-$clock:regex" >/dev/null || true
done
((errors == 0))
"$cpu" "$program" score --out "$out" --aligner-sha256 "$aligner_sha" --asr-sha256 "$asr_sha"
sha256sum "$program" "$registration" "$0" "$out/"{request-plan.json,audio-index.json,reply-audit.json,ctc-input.json,whisper-input.json,ctc/summary.json,whisper.json,cue-contract-results.json} > "$out/score-evidence.sha256"
obs "$owner" status=done "done=$total" "total=$total" \
    'log=Both frozen recognizers scored the same captured waveforms. The result retains missing attempts and paired word counts.'
