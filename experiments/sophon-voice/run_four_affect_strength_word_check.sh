#!/usr/bin/env bash
# Confirm the frozen acoustic choices on both independent word recognizers.
set -Eeuo pipefail
umask 077
cd "$(dirname "$(realpath "$0")")/../.."
root=$(realpath "$1")
out=$(realpath "$2")
parent=phosphor-voice-four-affect-strength-calibration.service
owner=phosphor-voice-four-affect-strength-word-check
stage=parity-native-four-affect-word-retention
cpu=$PWD/.venv-test/bin/python
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2
export PYTHONPATH="$PWD/experiments/sophon-voice:$PWD"

obs() { python3 -m training_suite.observatory push "$@" >/dev/null || true; }
stage_status() { python3 -m training_suite.observatory stage phosphor-voice "$stage" "$@" >/dev/null || true; }
detach() { python3 -m training_suite.observatory detach "$1" >/dev/null || true; }
pin() { sha256sum "$1" | cut -d ' ' -f 1; }
failed() {
    detach "$owner-ctc"
    detach "$owner-whisper"
    obs "$owner" status=failed "resources=path:$out" "log=Word confirmation stopped at $1. See the unit journal and the registered clock logs."
    stage_status status=failed "note=Word confirmation stopped at $1. The calibration remains unavailable for development."
}
trap 'failed "$BASH_COMMAND"' ERR
obs "$owner" curriculum=phosphor-voice "stage=$stage" kind=eval status=waiting \
    title='Confirm calibrated affect retains words on both recognizers' "resources=path:$out" \
    'log=Wait for the exact fitting-only acoustic decision. Development and reserve source waveforms stay outside this gate.'
sha256sum --strict --status -c "$out/execution-plan.sha256"
while systemctl --user is-active --quiet "$parent"; do sleep 15; done
sha256sum --strict -c "$root/calibration.sha256"
if ! jq -e '.training_acoustic_gate_passed == true' "$root/calibration.json" >/dev/null; then
    obs "$owner" status=skipped "resources=path:$out" 'log=The acoustic decision missed its registered strength gate. Neither word clock ran.'
    stage_status status=skipped 'note=The fitting-only acoustic gate missed. Development and reserve audio remain excluded.'
    exit 0
fi
source experiments/sophon-voice/native_affect_scoring_assets.sh
verify_affect_scoring_assets
obs "$owner" status=running "resources=cpu,path:$out" 'log=Freeze each held-reader unit arm, the two unit diagnostics and the matched stock wave.'
"$cpu" experiments/sophon-voice/confirm_four_affect_strength.py prepare --root "$root" --out "$out" \
    --registration-sha256 "$(pin "$root/registration.json")" --acoustic-sha256 "$(pin "$root/calibration.json")"
sha256sum "$out/registration.json" > "$out/registration.sha256"
total=$(jq -er '.clips' "$out/registration.json")

attach_clock() {
    local clock=$1 log=$2 pattern=$3
    touch "$log"
    obs "$owner-$clock" curriculum=phosphor-voice "stage=$stage" kind=eval status=running \
        "title=$clock word retention on fitting-only audio" "resources=cpu,path:$out" done=0 "total=$total" unit=recordings
    local spec
    spec=$(jq -nc --arg workflow "$owner-$clock" --arg stage "$stage" --arg log "$log" --arg root "$out" \
        --arg pattern "$pattern" --argjson total "$total" '{workflow:$workflow,stage:$stage,curriculum:"phosphor-voice",
            kind:"eval",type:"regex",path:$log,on_exit:"running",resources:["cpu","path:"+$root],
            pattern:$pattern,total:$total,unit:"recordings",complete_on_total:false}')
    python3 -m training_suite.observatory attach "$spec" >/dev/null || true
}
attach_clock ctc "$out/ctc.log" '^(?P<done>[0-9]+)/(?P<total>[0-9]+) '
attach_clock whisper "$out/whisper.log" '^Whisper recordings (?P<done>[0-9]+)/(?P<total>[0-9]+)$'
"$cpu" -u experiments/sophon-voice/audit_opening_breath.py align --inputs "$root/strength-word-ctc.json" \
    --inputs-sha256 "$(pin "$root/strength-word-ctc.json")" --aligner "$aligner/aligner.json" --aligner-sha256 "$aligner_sha" \
    --model "$aligner/wav2vec2" --out "$out/ctc" --device cpu --progress > "$out/ctc.log" 2>&1 &
ctc_pid=$!
"$cpu" -u experiments/sophon-voice/audit_playback_words.py --catalog "$root/strength-word-whisper.json" \
    --catalog-sha256 "$(pin "$root/strength-word-whisper.json")" --asr "$asr" --asr-sha256 "$asr_sha" \
    --out "$out/whisper.json" --progress --temperature-zero > "$out/whisper.log" 2>&1 &
whisper_pid=$!
ctc_code=0 whisper_code=0
wait "$ctc_pid" || ctc_code=$?
detach "$owner-ctc"
if ((ctc_code == 0)); then
    obs "$owner-ctc" status=done "done=$total" "resources=path:$out" 'log=All fitting recordings decoded by the pinned CTC recognizer.'
else
    obs "$owner-ctc" status=failed "resources=path:$out" "log=The CTC scorer exited with $ctc_code."
fi
wait "$whisper_pid" || whisper_code=$?
detach "$owner-whisper"
if ((whisper_code == 0)); then
    obs "$owner-whisper" status=done "done=$total" "resources=path:$out" 'log=All fitting recordings decoded by pinned CPU Whisper.'
else
    obs "$owner-whisper" status=failed "resources=path:$out" "log=The Whisper scorer exited with $whisper_code."
fi
((ctc_code == 0 && whisper_code == 0))
"$cpu" experiments/sophon-voice/confirm_four_affect_strength.py decide --root "$root" --out "$out" \
    --word-registration-sha256 "$(pin "$out/registration.json")" --aligner-sha256 "$aligner_sha" --asr-sha256 "$asr_sha"
evidence=("$out"/{registration.json,decision.json,whisper.json,ctc/summary.json})
status=failed
if jq -e '.fitting_word_gate_passed == true' "$out/decision.json" >/dev/null; then
    status=done
    evidence+=("$out/affect-strength-schedule.json")
fi
sha256sum "${evidence[@]}" > "$out/evidence.sha256"
details=$(jq -c '.clocks|map_values(.all.held_reader|{reference_words,word_edits,change_ci95_pp})' "$out/decision.json")
obs "$owner" "status=$status" "resources=path:$out" "log=Completed the registered fitting-only word gate. $details"
stage_status "status=$status" "note=Held-reader CTC and Whisper word retention. $details"
