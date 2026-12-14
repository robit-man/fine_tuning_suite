#!/usr/bin/env bash
set -Eeuo pipefail
umask 077

experiment=experiments/sophon-voice
python=/eval/speech-to-speech/environments/sophon-32b-e2e/.venv/bin/python
sha() { sha256sum "$1" | cut -d ' ' -f 1; }
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export PYTHONPATH="$PWD:$PWD/$experiment:/eval/fine-tuning-suite/sophon-omni-native/dependencies/native-runtime"

if [[ -n ${PROMPTED_HOLDOUT_WORKER:-} ]]; then
    work=$1 fitting=$2 gpu=$3 budget=$4
    root=$(dirname "$fitting")
    profile=$(cat "$work/profile.txt")
    model=$(jq -er .assets.model "$root/registration.json")
    upstream=$(jq -er .assets.upstream "$root/registration.json")
    runner=("$python" -u "$root/native-entry.py")
    case "$PROMPTED_HOLDOUT_WORKER" in
        stock)
            exec "${runner[@]}" "$experiment/capture_native_delivery.py" \
                --audit "$(jq -er .native_audit.path "$profile")" --audit-sha256 "$(jq -er .native_audit.sha256 "$profile")" \
                --model "$model" --upstream "$upstream" --panel "$work/panel.json" \
                --panel-sha256 "$(jq -er .panel_sha256 "$work/registration.json")" --out "$work/native" \
                --gpu "$gpu" --memory-mib "$budget" --seed 20261215 > "$work/capture.log" 2>&1
            ;;
        arms)
            projection_args=()
            if [[ -f "$work/projection-registration.json" ]]; then
                candidate="$work/projection-registration.json"
                projection_args=(
                    --projection-registration "$candidate"
                    --projection-registration-sha256 "$(jq -er .candidate_lock_sha256 "$work/registration.json")"
                    --projection-axes "$(jq -er .basis.path "$candidate")"
                )
            fi
            exec "${runner[@]}" "$experiment/render_prompted_whisper_student.py" \
                --registration "$work/registration.json" --registration-sha256 "$(sha "$work/registration.json")" \
                --profile "$profile" --source "$work" --fit "$fitting" --model "$model" --upstream "$upstream" \
                --out "$work" --gpu "$gpu" --memory-mib "$budget" "${projection_args[@]}" > "$work/render.log" 2>&1
            ;;
        *) exit 2 ;;
    esac
fi

projection=0 prepare_only=0
while [[ ${1:-} == --* ]]; do
    case "$1" in
        --projection) projection=1 ;;
        --prepare-only) prepare_only=1 ;;
        *) break ;;
    esac
    shift
done
if [[ $# != 4 || $1 == --* ]]; then
    echo 'Usage: run_prompted_whisper_holdout.sh [--projection] [--prepare-only] SOURCE DEVELOPMENT FITTING CLOCK_REFERENCE' >&2
    exit 2
fi
source_run=$1 development=$2 fitting=$3 clocks=$4
work="$source_run/qualification"
root=$(dirname "$fitting")
runner=("$python" -u "$root/native-entry.py")
stage=parity-native-whisper-prompted-independent
base=phosphor-voice-whisper-prompted-independent
source_service=$base-source.service
prepare_args=()
if (( projection )); then
    stage=parity-native-whisper-speaker-retention-independent
    base=phosphor-voice-whisper-constrained-independent
    source_service=phosphor-voice-whisper-supplemental-source.service
    prepare_args+=(--projection)
fi
phase=$base-waveform-plan
obs() {
    local workflow=$1
    shift
    python3 -m training_suite.observatory push "$workflow" curriculum=phosphor-voice stage="$stage" kind=eval "$@" >/dev/null || true
}
release_attachment() { python3 -m training_suite.observatory detach "$1" >/dev/null || true; }
trap 'release_attachment "$phase"; obs "$phase" status=failed "resources=path:$source_run" "log=Independent prompted qualification stopped at $BASH_COMMAND. Retain any sealed source or native phase and inspect its receipt."' ERR
exec 9>"$source_run/qualification.lock"
flock -n 9

obs "$phase" status=waiting "resources=path:$source_run" 'title=Wait for independent paired-source admission' \
    'log=The stock and graded renders await the current human source service and both frozen word clocks. No CUDA scope held.'
while ! test -s "$source_run/clock-evidence.sha256"; do
    systemctl --user is-active --quiet "$source_service" || test -s "$source_run/clock-evidence.sha256"
    sleep 8
done
sha256sum --strict --quiet -c "$source_run/clock-evidence.sha256" "$source_run/source-evidence.sha256" \
    "$source_run/qualification-plan.sha256" "$development/score-evidence.sha256" "$fitting/fit-evidence.sha256" "$clocks/clock-evidence.sha256"
if (( projection )); then
    sha256sum --strict --quiet -c "$source_run/candidate-lock.sha256"
fi
if ! test -s "$work/registration.json"; then
    pending=$(mktemp -d "$source_run/qualification-prepare.XXXXXX")
    "${runner[@]}" "$experiment/prepare_prompted_whisper_holdout.py" "$source_run" "$development" "$fitting" "$pending/work" "${prepare_args[@]}"
    (cd "$pending/work" && sha256sum registration.json panel.json profile.txt > preparation-evidence.sha256)
    mv -T "$pending/work" "$work"
    rmdir "$pending"
fi
if [[ -s "$work/preparation-evidence.sha256" ]]; then
    (cd "$work" && sha256sum --strict --quiet -c preparation-evidence.sha256)
fi
if (( projection )); then
    cmp "$work/projection-registration.json" "$source_run/candidate-lock.json"
    [[ "$(sha "$work/projection-registration.json")" == "$(jq -er .candidate_lock_sha256 "$work/registration.json")" ]]
fi
profile=$(cat "$work/profile.txt")
count=$(jq -er '.cases | length' "$work/registration.json")
tracks=$((5 * count))
obs "$phase" status=done "done=$count" "total=$count" unit=prompts "resources=path:$work" \
    'log=The independent admission, exact source identities, profile and selected candidate verified.'
if (( prepare_only )); then
    exit 0
fi

# A positive share on GPU 1 leaves the peer inference placement on GPU 2 untouched.
export TALKER_REPLAY_GPUS=1 TALKER_REPLAY_EXPECTED_SECONDS=420

wait_for_peer_placement() {
    local gpu status
    gpu=$(nvidia-smi --id=1 --query-gpu=uuid --format=csv,noheader)
    while true; do
        status=$(docker gpu status)
        if jq -e --arg gpu "$gpu" '
            [.parallel_pool.queue.requests[]? | select((.gpu_uuids // []) | index($gpu))] | length == 0
        ' <<< "$status" >/dev/null && jq -e --arg gpu "$gpu" '
            [.leases[]? | select((.gpu_uuids // []) | index($gpu))
                        | select(.state == "pending" or .state == "revoking")] | length == 0
        ' <<< "$status" >/dev/null; then
            return
        fi
        obs "$phase" status=waiting "resources=path:$work" \
            'log=GPU 1 has a pending inference placement or an existing owner transition. Phosphor will request a share after it settles.'
        sleep 10
    done
}

phase=$base-native-stock
if ! test -s "$work/capture-evidence.sha256"; then
    wait_for_peer_placement
    PROMPTED_HOLDOUT_WORKER=stock TALKER_REPLAY_PHASE=independent-stock \
        TALKER_REPLAY_READY_RELATIVE_PATH=native/ready.json TALKER_REPLAY_ARTIFACT_PATTERN='native/*-replay.wav' \
        bash "$experiment/lease_native_voice_replay.sh" "$phase" "$stage" "$work" "$0" "$fitting" "$count" 13700
    jq -e --argjson count "$count" '.completed == $count and .replay_exact == $count and (.rows | length) == $count' \
        "$work/native/summary.json" >/dev/null
    sha256sum "$work/"{native/source.json,native/summary.json,broker-replay-independent-stock-after.json} > "$work/capture-evidence.sha256"
fi
sha256sum --strict --quiet -c "$work/capture-evidence.sha256"
obs "$phase" status=done "done=$count" "total=$count" unit=waveforms "resources=path:$work" \
    'log=Every independent neutral text-generated waveform replayed exactly. The stock capture lease released.'

phase=$base-native-arms
if ! test -s "$work/native-evidence.sha256"; then
    wait_for_peer_placement
    PROMPTED_HOLDOUT_WORKER=arms TALKER_REPLAY_PHASE=independent-arms \
        TALKER_REPLAY_READY_RELATIVE_PATH=ready.json TALKER_REPLAY_ARTIFACT_PATTERN='audio/*.wav' \
        bash "$experiment/lease_native_voice_replay.sh" "$phase" "$stage" "$work" "$0" "$fitting" "$tracks" 13700
    jq -e --argjson count "$count" --argjson tracks "$tracks" \
        '(.rows | length) == $count and ([.rows[].arms[]] | length) == $tracks' "$work/rendered.json" >/dev/null
    sha256sum "$work/"{rendered.json,broker-replay-independent-arms-after.json} > "$work/native-evidence.sha256"
fi
sha256sum --strict --quiet -c "$work/native-evidence.sha256"
obs "$phase" status=done "done=$tracks" "total=$tracks" unit=waveforms "resources=path:$work" \
    'log=All five arms captured for every independent script, including bit-exact neutral controls. The broker confirmed release.'

export CUDA_VISIBLE_DEVICES=''
source "$experiment/native_affect_scoring_assets.sh"
verify_affect_scoring_assets
model=$(jq -er .assets.model "$root/registration.json")
voice="$model/voices/chelsie.safetensors"

phase=$base-blind-preparation
if ! test -s "$work/blind-review-receipt.json"; then
    obs "$phase" status=running "resources=cpu,path:$work" 'title=Prepare independent blinded whisper listening' \
        'log=Both strengths and both profiles will be presented for every script. The organizer key stays private.'
    "${runner[@]}" "$experiment/prepare_whisper_checkpoint_review.py" --prompted "$work/rendered.json" "$(sha "$work/rendered.json")" \
        --out "$work/reviewers" --key "$work/organizer-key.json" --receipt "$work/blind-review-receipt.json"
fi
obs "$phase" status=done "done=$((2 * count))" "total=$((2 * count))" unit=pairs "resources=path:$work" \
    'log=Both strengths prepared for blind listening. A separate workflow will track independent reviewer returns.'

phase=$base-cpu-scores
args=("$work" "$work" "$fitting" "$profile" --clock-reference "$clocks")
if ! test -s "$work/score-evidence.sha256"; then
    "${runner[@]}" "$experiment/score_prompted_whisper_student.py" catalog "${args[@]}"
    ctc_phase=$base-native-ctc
    whisper_phase=$base-native-whisper
    obs "$phase" status=waiting "resources=path:$work" 'title=Measure independent words and acoustics' \
        'log=Both frozen CPU recognizers are scoring every waveform, including original neutral. Their progress and ETAs are tracked separately.'
    obs "$ctc_phase" status=running done=0 "total=$tracks" unit=waveforms "resources=cpu,path:$work" \
        'title=CTC word clock on independently prompted native audio'
    obs "$whisper_phase" status=running done=0 "total=$tracks" unit=waveforms "resources=cpu,path:$work" \
        'title=Whisper word clock on independently prompted native audio'
    touch "$work/"{ctc,whisper-{0,1,2,3}}.log
    catalog="$work/prompted-ctc-catalog.json"
    "${runner[@]}" "$experiment/audit_opening_breath.py" align --device cpu --model "$aligner/wav2vec2" \
        --aligner "$aligner/aligner.json" --aligner-sha256 "$aligner_sha" --inputs "$catalog" \
        --inputs-sha256 "$(sha "$catalog")" --out "$work/prompted-ctc" --include-word-offsets --progress > "$work/ctc.log" 2>&1 &
    ctc_worker=$!
    whisper_workers=()
    for index in 0 1 2 3; do
        catalog="$work/prompted-whisper-$index-catalog.json"
        "${runner[@]}" "$experiment/audit_playback_words.py" --catalog "$catalog" --catalog-sha256 "$(sha "$catalog")" \
            --asr "$asr" --asr-sha256 "$asr_sha" --temperature-zero --progress --out "$work/prompted-whisper-$index.json" > "$work/whisper-$index.log" 2>&1 &
        whisper_workers+=("$!")
    done
    ctc_pending=1
    while jobs -pr | read -r worker; do
        if (( ctc_pending )); then
            if kill -0 "$ctc_worker" 2>/dev/null; then
                measured=$(awk '/^[0-9]+\/[0-9]+ /{n++} END {print n+0}' "$work/ctc.log")
                obs "$ctc_phase" status=running "done=$measured" "total=$tracks" unit=waveforms
            else
                if ! wait "$ctc_worker"; then
                    obs "$ctc_phase" status=failed "resources=path:$work" 'log=CTC worker exited unsuccessfully. See ctc.log.'
                    exit 1
                fi
                ctc_pending=0
                obs "$ctc_phase" status=done "done=$tracks" "total=$tracks" unit=waveforms "resources=path:$work"
            fi
        fi
        measured=$(awk '/^Whisper recordings /{n++} END {print n+0}' "$work/"whisper-{0,1,2,3}.log)
        obs "$whisper_phase" status=running "done=$measured" "total=$tracks" unit=waveforms
        sleep 8
    done
    if (( ctc_pending )); then
        if ! wait "$ctc_worker"; then
            obs "$ctc_phase" status=failed "resources=path:$work" 'log=CTC worker exited unsuccessfully. See ctc.log.'
            exit 1
        fi
        obs "$ctc_phase" status=done "done=$tracks" "total=$tracks" unit=waveforms "resources=path:$work"
    fi
    for worker in "${whisper_workers[@]}"; do
        if ! wait "$worker"; then
            obs "$whisper_phase" status=failed "resources=path:$work" 'log=At least one Whisper worker exited unsuccessfully. See the four shard logs.'
            exit 1
        fi
    done
    obs "$whisper_phase" status=done "done=$tracks" "total=$tracks" unit=waveforms "resources=path:$work"
    obs "$phase" status=running done=0 "total=$count" unit=prompts 'log=Both word clocks finished. Measuring the paired graded voicing.'
    "${runner[@]}" "$experiment/score_prompted_whisper_student.py" score "${args[@]}" > "$work/acoustics.log" 2>&1
    sha256sum "$work/"{prompted-decision.json,prompted-ctc/summary.json,prompted-ctc-catalog.json,prompted-whisper-{0,1,2,3}.json,prompted-whisper-{0,1,2,3}-catalog.json} \
        > "$work/score-evidence.sha256"
fi
score_note=$(jq -c '{words,totals,decisions}' "$work/prompted-decision.json")
obs "$phase" status=done "done=$count" "total=$count" unit=prompts "resources=path:$work" "log=Independent native results sealed. $score_note"

phase=$base-speaker-identity
if ! test -s "$work/identity-evidence.sha256"; then
    obs "$phase" status=running done=0 "total=$tracks" unit=waveforms "resources=cpu,path:$work" \
        'title=Measure speaker identity on the independent native audio' 'log=Comparing all original PCM to the pinned voice enrollment and human same-speaker calibration.'
    log="$work/identity.log"
    touch "$log"
    payload=$(jq -nc --arg id "$phase" --arg stage "$stage" --arg log "$log" --arg work "$work" --argjson tracks "$tracks" \
        '{id:$id,workflow:$id,curriculum:"phosphor-voice",stage:$stage,kind:"eval",type:"regex",path:$log,
          pattern:"^Native embeddings (?P<done>[0-9]+)/(?P<total>[0-9]+)",total:$tracks,unit:"waveforms",
          title:"Original prompted speaker embeddings",resources:["cpu",("path:"+$work)],complete_on_total:false}')
    python3 -m training_suite.observatory attach "$payload" >/dev/null || true
    "${runner[@]}" "$experiment/score_whisper_identity.py" --prompted --run "$work" \
        --comparison-sha256 "$(sha "$work/rendered.json")" --human-sha256 "$(sha "$work/registration.json")" \
        --stock-source-sha256 "$(sha "$work/native/source.json")" --speaker-model "$speaker" --speaker-model-sha256 "$speaker_sha" \
        --voice "$voice" --out "$work/identity.json" > "$log" 2>&1
    release_attachment "$phase"
    sha256sum "$work/identity.json" > "$work/identity-evidence.sha256"
fi
obs "$phase" status=done "done=$tracks" "total=$tracks" unit=waveforms "resources=path:$work" \
    'log=Paired stock and enrollment cosine similarity sealed for all native arms and both held readers.'

phase=$base-report-build
obs "$phase" status=running "resources=cpu,path:$work" 'title=Build independent prompted whisper listening report'
if ! test -s "$work/listening-report/results.json"; then
    python3 "$experiment/presentation/prompted_whisper_manifest.py" --run "$work" --out "$work/report-manifest.json"
    python3 "$experiment/presentation/build_report.py" --manifest "$work/report-manifest.json" --input-root "$work" --out "$work/listening-report"
fi
obs "$phase" status=done "resources=path:$work" 'log=Original PCM report and blinded reviewer worksheet built. Review results and authenticate publication before sharing.'
