#!/usr/bin/env bash
# Fit controls against original waveforms on the sealed fitting cohort.
set -Eeuo pipefail
umask 077
cd "$(dirname "$(realpath "$0")")/../.."
out=$1
entry=$2
model=$3
upstream=$4
run=$out/plan
owner=phosphor-voice-emitted-effort-fit
stage=parity-native-four-affect-emitted-refit
native=/eval/speech-to-speech/environments/sophon-32b-e2e/.venv/bin/python
cpu=$PWD/.venv-test/bin/python
source experiments/sophon-voice/native_affect_scoring_assets.sh
export PYTHONPATH="$PWD:$PWD/experiments/sophon-voice:/eval/fine-tuning-suite/sophon-omni-native/dependencies/native-runtime"
export OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 OPENBLAS_NUM_THREADS=1
export LD_LIBRARY_PATH="/usr/lib/x86_64-linux-gnu${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
sha() { sha256sum "$1" | cut -d ' ' -f 1; }
obs() { python3 -m training_suite.observatory push "$1" curriculum=phosphor-voice stage="$stage" "${@:2}" >/dev/null || true; }
ledger() {
    {
        flock -x 8
        printf '\n## %s · Phosphor voice → Neural Commits and Adjacent · Fitting-only emitted affect\n\n- %s\n' "$(date '+%F %R %Z')" "$*" >&8
    } 8>>/work/chat/gpu-use.md
}
attach() {
    local workflow=$1 type=$2 source=$3 scope=$4 total=$5 process=${6:-}
    spec=$(jq -nc --arg id "$workflow" --arg type "$type" --arg pattern "$source" --arg stage "$stage" \
        --arg scope "$scope" --arg process "$process" --arg path "${7:-}" --argjson total "$total" \
        '{workflow:$id,curriculum:"phosphor-voice",stage:$stage,type:$type,kind:"eval",total:$total,
          pattern:$pattern,path:$path,process:$process,on_exit:"running",complete_on_total:false,
          resources:($scope|split(","))}')
    python3 -m training_suite.observatory attach "$spec" >/dev/null || true
}
detach() { python3 -m training_suite.observatory detach "$1:$2" >/dev/null || true; }

trap 'obs "$owner" status=failed "log=The fitting workflow stopped during $BASH_COMMAND. Preserve $out and its sealed receipts."' ERR
sha256sum --strict --quiet -c "$out/execution.sha256"
jq -e '.fitting_duration_guard and (.optimizer_validation_audio_opened|not) and (.cases|length>0)' "$run/search.json" >/dev/null
total=$(jq -er '.trials|length' "$run/search.json")
pin=$(sha "$run/search.json")
obs "$owner" kind=train status=waiting "resources=path:$out" \
    "log=The 184 original human fitting pairs and $total exact trial conditions are sealed. Waiting for the short peer coordination window and broker admission."
until (( $(date +%s) >= $(cat "$out/peer-window-started") + 300 )); do sleep 10; done
for ((attempt=1; ; attempt++)); do
    docker gpu discover >"$out/broker-$attempt.json"
    if ! jq -e '.available and (.gpu_health.admission_blocked|not) and (.inference_hold.active|not)' "$out/broker-$attempt.json" >/dev/null ||
        ! place=$(python3 -m training_suite.observatory fit --want 13700 --floor 10500 --gpus 1 --shell); then
        obs "$owner" status=waiting 'log=Waiting for a compatible shared GPU 1 budget.'
        sleep 25
        continue
    fi
    eval "$place"
    [[ "$FIT_UUID" == GPU-170a99ee-850f-2182-1050-4e8d3c87b6b0 ]]
    scope="gpu:1,lease:$owner-render,path:$out"
    ledger "Requesting $FIT_MIB MiB on agreed GPU 1 for $total original fitting captures. Other GPU placements are unchanged."
    obs "$owner" kind=train status=running "resources=$scope" 'log=Loading the stock Talker and rendering each original fitting recording with its matched seed.'
    obs "$owner-render" status=running title='Render the emitted affect fitting panel' done=0 "total=$total" "resources=$scope"
    process=$(python3 -c 'import re,sys; print(r"[/]python -u .*search_native_effort\.py render --root " + re.escape(sys.argv[1]) + " ")' "$run")
    attach "$owner-render" glob "$run/render/take-*.json" "$scope" "$total" "$process"
    code=0
    docker gpu run --owner "$owner-render" --gpu "$FIT_UUID" --vram-mib "$FIT_MIB" --ttl 120 --expected-duration 2100 \
        --justification "Fit the bounded native affect condition against $total exact original waveforms" \
        --ready-timeout 240 --ready-command "test -s '$run/render/ready.json'" -- \
        /bin/bash -c 'printf "%s\n" "$$" >"$1"; shift; exec "$@"' _ "$out/worker-$attempt.started" \
        "$native" -u "$entry" experiments/sophon-voice/search_native_effort.py render --root "$run" \
        --search-sha256 "$pin" --upstream "$upstream" --model "$model" --gpu "$FIT_UUID" --memory-mib "$((FIT_MIB-400))" \
        >"$out/render-$attempt.log" 2>&1 || code=$?
    detach "$owner-render" glob
    if ((code == 0)); then break; fi
    if [[ -e "$out/worker-$attempt.started" ]] || ! rg -q 'insufficient VRAM|scope is reserved|did not drain' "$out/render-$attempt.log"; then
        obs "$owner-render" status=failed "log=The native fitting renderer exited $code. Inspect $out/render-$attempt.log."
        false
    fi
    obs "$owner-render" status=waiting "resources=path:$out" 'log=The broker deferred admission. Waiting for the same shared GPU placement.'
    sleep 25
done
jq -e --argjson count "$total" '.planned==$count and .completed==$count and .replay_exact==$count' "$run/render/summary.json" >/dev/null
python3 -m training_suite.observatory.release_gpu_scope --owner "$owner-render" --gpu "$FIT_UUID" \
    --worker-pid "$(cat "$out/worker-$attempt.started")" --out "$out/broker-released.json" >"$out/release.log" 2>&1
sha256sum "$run/render/summary.json" "$run/render/source.json" "$out/broker-released.json" >"$out/render-evidence.sha256"
obs "$owner-render" status=done "done=$total" "total=$total" "resources=path:$out"
ledger "Broker verified release after $total original fitting captures with exact replay. The remainder uses CPU."

export CUDA_VISIBLE_DEVICES=''
score=("$native" -u "$entry" experiments/sophon-voice/score_native_effort_search.py)
obs "$owner" status=running "resources=cpu,path:$out" 'log=Scoring the original emitted effort and the paired human duration envelope before word checks.'
"${score[@]}" acoustic --root "$run" --search-sha256 "$pin" --render-sha256 "$(sha "$run/render/summary.json")" \
    >"$out/acoustic.log" 2>&1
amount=$(jq -er '.candidate_clips_to_transcribe' "$run/acoustic.json")
if (( amount == 0 )); then
    obs "$owner" status=failed "resources=path:$out" 'log=No bounded mixture passed exact zero, original waveform effort and the human fitting duration guard. Both independent panels stayed sealed.'
    exit 0
fi
verify_affect_scoring_assets
for clock in ctc whisper; do
    touch "$out/$clock.log"
    obs "$owner-$clock" status=running title="Verify fitting word accuracy on $clock" done=0 "total=$amount" "resources=cpu,path:$out"
done
attach "$owner-ctc" regex '^(?P<done>[0-9]+)/(?P<total>[0-9]+) take-' "cpu,path:$out" "$amount" '' "$out/ctc.log"
attach "$owner-whisper" regex '^Whisper recordings (?P<done>[0-9]+)/(?P<total>[0-9]+)' "cpu,path:$out" "$amount" '' "$out/whisper.log"
"$cpu" -u experiments/sophon-voice/audit_opening_breath.py align --device cpu --model "$aligner/wav2vec2" \
    --aligner "$aligner/aligner.json" --aligner-sha256 "$aligner_sha" --inputs "$run/ctc-input.json" \
    --inputs-sha256 "$(sha "$run/ctc-input.json")" --out "$run/ctc" --include-word-offsets --progress >"$out/ctc.log" 2>&1 &
ctc_pid=$!
whisper=("$cpu" -u experiments/sophon-voice/audit_playback_words.py --temperature-zero --progress)
proof=$(cat "$(dirname "$entry")/approved-word-shards")
if sha256sum --strict --quiet -c "$proof/equivalence.sha256"; then
    cp "$proof/equivalence.sha256" "$out/word-clock-shard-equivalence.sha256"
    whisper=("$cpu" -u experiments/sophon-voice/shard_playback_word_audit.py --workers 3)
fi
"${whisper[@]}" --catalog "$run/whisper-catalog.json" --catalog-sha256 "$(sha "$run/whisper-catalog.json")" \
    --asr "$asr" --asr-sha256 "$asr_sha" --out "$run/whisper.json" >"$out/whisper.log" 2>&1 &
whisper_pid=$!
failures=0
for clock in ctc whisper; do
    pid=${clock}_pid
    if wait "${!pid}"; then
        obs "$owner-$clock" status=done "done=$amount" "total=$amount" "resources=path:$out"
    else
        failures=$((failures+1))
        obs "$owner-$clock" status=failed "log=Inspect $out/$clock.log."
    fi
    detach "$owner-$clock" regex
done
(( failures == 0 ))
"${score[@]}" decide --root "$run" --search-sha256 "$pin" --acoustic-sha256 "$(sha "$run/acoustic.json")" \
    --ctc "$run/ctc/summary.json" --ctc-sha256 "$(sha "$run/ctc/summary.json")" --aligner-sha256 "$aligner_sha" \
    --whisper "$run/whisper.json" --whisper-sha256 "$(sha "$run/whisper.json")" --asr-sha256 "$asr_sha"
sha256sum "$run"/{acoustic.json,fitting-decision.json,ctc/summary.json,whisper.json} "$out/render-evidence.sha256" >"$out/fitting-evidence.sha256"
if jq -e '.updated_styles | length > 0' "$run/fitting-decision.json" >/dev/null; then
    obs "$owner" status=done "resources=path:$out" 'log=Waveform fitting selected an emitted, word-protected condition. A newly registered optimizer panel is required before independent qualification.'
else
    obs "$owner" status=failed "resources=path:$out" 'log=The fitting waveform mixtures missed the original word guards. No condition advanced and the held audio stayed sealed.'
fi
