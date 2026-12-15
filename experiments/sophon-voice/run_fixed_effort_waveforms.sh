#!/usr/bin/env bash
# Replay and score one sealed fixed-frame decoder fit.
set -Eeuo pipefail
umask 077
cd "$(dirname "$(realpath "$0")")/../.."
r=$1 parent=$2 anchors=$3 entry=$4 model=$5 upstream=$6
run=$r/waveforms
owner=${FTS_FIXED_EFFORT_REPLAY_OWNER:-phosphor-voice-fixed-effort-waveforms}
stage=${FTS_FIXED_EFFORT_REPLAY_STAGE:-parity-native-four-affect-fixed-frame-waveforms}
gpu=GPU-170a99ee-850f-2182-1050-4e8d3c87b6b0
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
        printf '\n## %s · Phosphor voice → Neural Commits and Adjacent · Fixed-frame affect replay\n\n- %s\n' "$(date '+%F %R %Z')" "$*" >&8
    } 8>>/work/chat/gpu-use.md
}
watch_log() {
    local spec
    spec=$(jq -nc --arg id "$1" --arg stage "$stage" --arg pat "$2" --arg path "$3" --arg scope "$4" --argjson total "$5" \
        '{workflow:$id,curriculum:"phosphor-voice",stage:$stage,type:"regex",kind:"eval",pattern:$pat,path:$path,
          total:$total,resources:($scope|split(",")),on_exit:"running",complete_on_total:false}')
    python3 -m training_suite.observatory attach "$spec" >/dev/null || true
}
detach() { python3 -m training_suite.observatory detach "$1:$2" >/dev/null || true; }

trap 'obs "$owner" status=failed "resources=path:$r" "log=Fixed-frame waveform evaluation stopped. Inspect the native and scoring logs in $r."' ERR
sha256sum --strict --quiet -c "$r/render-execution.sha256" "$r/fit-evidence.sha256" "$anchors/evidence.sha256"
search=$(sha "$run/search.json")
planned=$(jq -er '.native_replay_jobs | length' "$run/search.json")
obs "$owner" status=waiting "resources=path:$r" 'log=Fitting is sealed. Verify the shared GPU admission and replay the three registered strengths and exact-zero controls.'
until (( $(date +%s) >= $(cat "$r/peer-window-started") + 300 )); do sleep 10; done
for ((attempt=1; ; attempt++)); do
    until docker gpu discover >"$r/broker-render-$attempt.json" &&
        jq -e '.available and (.gpu_health.admission_blocked|not) and (.inference_hold.active|not)' "$r/broker-render-$attempt.json" >/dev/null &&
        place=$(python3 -m training_suite.observatory fit --want 13700 --floor 10500 --gpus 1 --shell); do
        obs "$owner" status=waiting 'log=Waiting for a compatible GPU 1 share. Retry in 25 seconds.'
        sleep 25
    done
    eval "$place"
    [[ "$FIT_UUID" == "$gpu" ]]
    scope="gpu:1,lease:$owner,path:$r"
    ledger "Requesting $FIT_MIB MiB on coordinated GPU 1 for $planned fixed-frame native replays."
    touch "$r/render-$attempt.log"
    obs "$owner" status=running done=0 "total=$planned" "resources=$scope" 'log=Load the original Talker and replay fixed mel controls twice at each registered strength.'
    watch_log "$owner" '^Fixed affect waveform (?P<done>[0-9]+)/(?P<total>[0-9]+) ' "$r/render-$attempt.log" "$scope" "$planned"
    code=0
    docker gpu run --owner "$owner" --gpu "$gpu" --vram-mib "$FIT_MIB" --ttl 120 --expected-duration 480 \
        --justification "Replay $planned fixed-frame affect controls on original Talker fitting speech" \
        --ready-timeout 240 --ready-command "test -s '$run/render/ready.json'" -- \
        /bin/bash -c 'printf "%s\n" "$$" >"$1"; shift; exec "$@"' _ "$r/render-worker-$attempt.pid" \
        "${native[@]}" experiments/sophon-voice/render_fixed_effort_decoder.py render --parent "$parent" --anchors "$anchors" \
        --fit "$r/fit" --out "$run" --search-sha256 "$search" --model "$model" --upstream "$upstream" \
        --gpu "$gpu" --memory-mib "$((FIT_MIB-400))" >"$r/render-$attempt.log" 2>&1 || code=$?
    detach "$owner" regex
    if [[ -s "$r/render-worker-$attempt.pid" ]]; then
        python3 -m training_suite.observatory.release_gpu_scope --owner "$owner" --gpu "$gpu" \
            --worker-pid "$(cat "$r/render-worker-$attempt.pid")" --out "$r/broker-released.json" >"$r/release.log" 2>&1
        ledger "Broker verified GPU 1 release after native replay process exited with code $code."
        ((code == 0))
        break
    fi
    if ! rg -q 'insufficient VRAM|scope is reserved|did not drain' "$r/render-$attempt.log"; then
        false
    fi
    obs "$owner" status=waiting "resources=path:$r" 'log=The broker deferred the request before loading. Retry on GPU 1.'
    sleep 25
done
sha256sum "$run/render/summary.json" "$r/broker-released.json" >"$r/replay-evidence.sha256"
obs "$owner" status=done "done=$planned" "total=$planned" "resources=path:$r" 'log=All fixed-frame trial PCM lengths matched and zero strength reproduced original PCM.'

export CUDA_VISIBLE_DEVICES=''
score=("${native[@]}" experiments/sophon-voice/score_native_effort_search.py)
decision=$owner-decision
obs "$decision" status=running "resources=cpu,path:$r" 'title=Score original effort and word protection on fixed-frame speech' 'log=Measure the frozen effort features and duration checks on the emitted waveforms.'
trap 'obs "$decision" status=failed "resources=path:$r" "log=CPU acoustic or word scoring stopped. Inspect $r and preserve its complete native replay."' ERR
"${score[@]}" acoustic --root "$run" --search-sha256 "$search" --render-sha256 "$(sha "$run/render/summary.json")" >"$r/acoustic.log" 2>&1
amount=$(jq -er '.candidate_clips_to_transcribe' "$run/acoustic.json")
decide=("${score[@]}" decide --root "$run" --search-sha256 "$search" --acoustic-sha256 "$(sha "$run/acoustic.json")")
if ((amount)); then
    verify_affect_scoring_assets
    for clock in ctc whisper; do
        touch "$r/$clock.log"
        obs "$owner-$clock" status=running done=0 "total=$amount" "resources=cpu,path:$r" "title=Verify fixed-frame word accuracy on $clock"
    done
    watch_log "$owner-ctc" '^(?P<done>[0-9]+)/(?P<total>[0-9]+) ' "$r/ctc.log" "cpu,path:$r" "$amount"
    watch_log "$owner-whisper" '^Whisper recordings (?P<done>[0-9]+)/(?P<total>[0-9]+)' "$r/whisper.log" "cpu,path:$r" "$amount"
    "$cpu" -u experiments/sophon-voice/audit_opening_breath.py align --device cpu --model "$aligner/wav2vec2" \
        --aligner "$aligner/aligner.json" --aligner-sha256 "$aligner_sha" --inputs "$run/ctc-input.json" \
        --inputs-sha256 "$(sha "$run/ctc-input.json")" --out "$run/ctc" --include-word-offsets --progress >"$r/ctc.log" 2>&1 &
    ctc_pid=$!
    whisper=("$cpu" -u experiments/sophon-voice/audit_playback_words.py --temperature-zero --progress)
    proof=$(cat "$(dirname "$entry")/approved-word-shards")
    if sha256sum --strict --quiet -c "$proof/equivalence.sha256"; then
        cp "$proof/equivalence.sha256" "$r/word-clock-shard-equivalence.sha256"
        whisper=("$cpu" -u experiments/sophon-voice/shard_playback_word_audit.py --workers 3)
    fi
    "${whisper[@]}" --catalog "$run/whisper-catalog.json" --catalog-sha256 "$(sha "$run/whisper-catalog.json")" \
        --asr "$asr" --asr-sha256 "$asr_sha" --out "$run/whisper.json" >"$r/whisper.log" 2>&1 &
    whisper_pid=$!
    errors=0
    for clock in ctc whisper; do
        pid=${clock}_pid
        if wait "${!pid}"; then
            obs "$owner-$clock" status=done "done=$amount" "total=$amount" "resources=path:$r"
        else
            errors=$((errors+1))
            obs "$owner-$clock" status=failed "log=Inspect $r/$clock.log."
        fi
        detach "$owner-$clock" regex
    done
    ((errors == 0))
    decide+=(--ctc "$run/ctc/summary.json" --ctc-sha256 "$(sha "$run/ctc/summary.json")" --aligner-sha256 "$aligner_sha"
             --whisper "$run/whisper.json" --whisper-sha256 "$(sha "$run/whisper.json")" --asr-sha256 "$asr_sha")
fi
"${decide[@]}"
sha256sum "$run/"{search,acoustic,fitting-decision}.json "$r/replay-evidence.sha256" >"$r/waveform-evidence.sha256"
updated=$(jq -er '.updated_styles|length' "$run/fitting-decision.json")
if ((updated)); then
    obs "$decision" status=done "resources=path:$r" "log=$updated directions passed original effort, fixed duration, exact zero and both word clocks. A separate optimizer evaluation remains required."
else
    obs "$decision" status=failed "resources=path:$r" 'log=No direction passed the complete original waveform and lexical checks. Keep all misses and independent reservations sealed.'
fi
