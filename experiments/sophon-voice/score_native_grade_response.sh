#!/bin/bash
# Overlap original PCM capture with separate CTC and Whisper CPU scoring blocks.
set -Eeuo pipefail
umask 077
cd "$(dirname "$0")/../.."
root=$1
parent=$2
split=$3
capture_unit=$4
plan="$root/plan.json"
capture="$root/capture-$split"
clock="$root/clock-$split"
stage=parity-voice-native-grade-response
obs() { python3 -m training_suite.observatory push "phosphor-voice-native-grade-$split-$1" curriculum=phosphor-voice stage="$stage" "${@:2}" >/dev/null || true; }
sha() { sha256sum "$1" | cut -d' ' -f1; }
plan_sha=$(cat "$root/plan.sha256")
[[ "$(sha "$plan")" == "$plan_sha" ]]
case "$split" in
    train) arms=$(jq -r '.arms|keys_unsorted[]' "$plan");;
    dev) arms=$(printf '%s\n' stock prior-light prior-strong low medium high);;
    *) exit 2;;
esac
mapfile -t arm_ids <<<"$arms"
mapfile -t scripts < <(jq -er --arg split "$split" '.cases[$split][]' "$plan")
total=$(("${#scripts[@]}" * "${#arm_ids[@]}"))
python3 -m training_suite.observatory status >"$root/$split-scoring-observatory-before.txt" || true
obs ctc status=waiting kind=eval "title=Graded response CTC · $split" done=0 total="$total" "resources=path:$clock"
obs whisper status=waiting kind=eval "title=Graded response Whisper · $split" done=0 total="$total" "resources=path:$clock"
obs score status=waiting kind=eval "title=Compare graded native response · $split" "resources=path:$clock"
trap 'obs score status=failed "log=The CPU response scorer failed. Inspect block logs in $clock and the service journal."' ERR
experiment="$PWD/experiments/sophon-voice"
source "$experiment/native_affect_scoring_assets.sh"
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2
export PYTHONPATH="$PWD:$experiment:/eval/fine-tuning-suite/sophon-voice/receipts/native-voice-grain.sxl5Bi/metrics-deps"
py="$PWD/.venv-test/bin/python"
mkdir -p "$clock"
block_size=5
block=0
score_block() {
    local out=$1 index=$2
    if [[ -s "$out/clock-evidence.sha256" ]]; then
        sha256sum -c --quiet "$out/clock-evidence.sha256"
        return
    fi
    if [[ -e "$out" ]]; then
        mv "$out" "$out.incomplete.$(date +%s%N)"
    fi
    "$py" "$experiment/score_native_grade_response.py" inputs --root "$root" --parent "$parent"         --plan-sha256 "$plan_sha" --out "$out" --split "$split" --block "$index"
    "$py" -u "$experiment/audit_opening_breath.py" align --device cpu --model "$aligner/wav2vec2"         --aligner "$aligner/aligner.json" --aligner-sha256 "$aligner_sha" --inputs "$out/ctc-input.json"         --inputs-sha256 "$(sha "$out/ctc-input.json")" --out "$out/ctc" --include-word-offsets --progress >"$out/ctc.log" 2>&1 &
    local a=$!
    "$py" -u "$experiment/shard_playback_word_audit.py" --workers 3 --catalog "$out/whisper-input.json"         --catalog-sha256 "$(sha "$out/whisper-input.json")" --asr "$asr" --asr-sha256 "$asr_sha"         --out "$out/whisper.json" >"$out/whisper.log" 2>&1 &
    local b=$! status=0
    wait "$a" || status=$?
    if (( status != 0 )); then
        obs ctc status=failed "log=CTC block $index failed. See $out/ctc.log."
    fi
    wait "$b" || {
        status=$?
        obs whisper status=failed "log=Whisper block $index failed. See $out/whisper.log."
    }
    (( status == 0 ))
    sha256sum "$out"/{ctc-input.json,whisper-input.json,ctc/summary.json,whisper.json} >"$out/clock-evidence.sha256"
}
read_counts() {
    local n=0 m=0 out
    for out in "$clock"/block-??; do
        [[ -d "$out" ]] || continue
        n=$((n + $(awk -F/ '/^[0-9]+\//{n=$1} END{print 0+n}' "$out/ctc.log" 2>/dev/null || printf 0)))
        m=$((m + $(awk -F'[ /]' '/Whisper recordings/{n=$3} END{print 0+n}' "$out/whisper.log" 2>/dev/null || printf 0)))
    done
    if (( n > 0 )); then
        obs ctc status=running done="$n" "log=Independent CPU CTC completed $n of $total native WAVs."
    fi
    if (( m > 0 )); then
        obs whisper status=running done="$m" "log=Independent CPU Whisper completed $m of $total native WAVs."
    fi
}
pids=()
for ((start=0;start<${#scripts[@]};start+=block_size)); do
    chunk=("${scripts[@]:start:block_size}")
    for id in "${chunk[@]}"; do
        for arm in "${arm_ids[@]}"; do
            while [[ ! -s "$capture/$id-$arm.json" ]]; do
                systemctl --user is-active --quiet "$capture_unit" || [[ -s "$capture/$id-$arm.json" ]]
                read_counts
                sleep 3
            done
        done
    done
    out=$(printf '%s/block-%02d' "$clock" "$block")
    score_block "$out" "$block" &
    pids+=("$!")
    if (( ${#pids[@]} >= 3 )); then
        while kill -0 "${pids[0]}" 2>/dev/null; do read_counts; sleep 4; done
        wait "${pids[0]}"
        pids=("${pids[@]:1}")
    fi
    block=$((block+1))
done
for pid in "${pids[@]}"; do
    while kill -0 "$pid" 2>/dev/null; do read_counts; sleep 4; done
    wait "$pid"
done
obs ctc status=done done="$total" 'log=The independent CTC clock is sealed for every WAV.'
obs whisper status=done done="$total" 'log=The independent Whisper clock is sealed for every WAV.'
while [[ ! -s "$root/$split-capture-evidence.sha256" ]]; do
    systemctl --user is-active --quiet "$capture_unit" || [[ -s "$root/$split-capture-evidence.sha256" ]]
    sleep 2
done
sha256sum -c --quiet "$root/$split-capture-evidence.sha256"
verdict="$root/$split-verdict.json"
if [[ "$split" == train ]]; then verdict="$root/selection.json"; fi
obs score status=running 'log=Measure matched word pitch, harmonicity, duration, and ordering from the original PCM.'
"$py" "$experiment/score_native_grade_response.py" score --root "$root" --parent "$parent" --out "$verdict"     --split "$split" --plan-sha256 "$plan_sha" --clocks "$clock"     --capture-sha256 "$(sha "$capture/summary.json")" --capture-source-sha256 "$(sha "$capture/source.json")"
sha256sum "$verdict" "$experiment/score_native_grade_response.py" "$clock"/block-??/clock-evidence.sha256     >"$root/$split-score-evidence.sha256"
if [[ "$split" == train ]]; then sha "$verdict" >"$root/selection.sha256"; fi
obs score status=done "resources=path:$verdict" 'log=The scored curves and all lexical, coverage and ordering misses are sealed.'
