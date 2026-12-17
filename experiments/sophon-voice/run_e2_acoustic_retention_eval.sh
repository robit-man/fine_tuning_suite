#!/bin/bash
# Supervise an actual fixed E2 acoustic checkpoint and independent CPU evidence.
set -Eeuo pipefail
umask 077
cd /work/fine_tuning_suite
job=$1
q=$2
fit=$3
prior=$4
teacher=$5
archive=$6
models=$7
ecapa=$8
speaker_assets=$9
exp="$PWD/experiments/sophon-voice"
arm=$(jq -r '.arm' "$q/qualification-contract.json")
prefix=phosphor-voice-native-e2-acoustic-retention-$arm
stage=parity-native-e2-acoustic-retention-$arm
worker=$prefix-$job
obs(){
    local name=$1
    shift
    python3 -m training_suite.observatory push "$prefix-$name" curriculum=phosphor-voice stage="$stage" kind=eval "resources=cpu,path:$q" "$@" >/dev/null 2>&1 || true
}
await_receipt(){
    local receipt=$1 unit=$2
    while [[ ! -s "$receipt" ]]; do
        systemctl --user is-active --quiet "$unit" || test -s "$receipt"
        sleep 8
    done
}
trap 'obs "$job" status=failed "resources=path:$q" "log=Native acoustic $arm $job stopped at line $LINENO. Inspect $q logs."' ERR
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 FTS_NO_AUTO_INSTALL=1
export PYTHONPATH="$PWD:$exp:/eval/fine-tuning-suite/sophon-omni-native/dependencies/native-runtime"

case "$job" in
render)
    script="$exp/render_native_e2_acoustic_retention.py"
    n=$(jq '.rows|length' "$q/registration.json")
    obs render status=waiting done="$n" "total=$((n*2))" "resources=path:$q" "title=Actual frozen $arm native E2 PCM" 'log=Reuse exact original baseline. Wait for the prospectively specified frozen checkpoint.'
    checkpoint="$fit/fit/$(jq -r '.checkpoint_file' "$q/qualification-contract.json")"
    update=$(jq '.update' "$q/qualification-contract.json")
    if [[ "$arm" == midpoint ]]; then
        while true; do
            progress=$(awk -F'[ /]' '/^update /{v=$2}END{print v+0}' "$fit/fit.log")
            if [[ -s "$checkpoint" ]] && ((progress>update)); then break; fi
            systemctl --user is-active --quiet phosphor-voice-native-e2-acoustic-retention
            sleep 10
        done
    else
        await_receipt "$fit/fit-evidence.sha256" phosphor-voice-native-e2-acoustic-retention
        sha256sum -c --quiet "$fit/fit-evidence.sha256"
    fi
    sha256sum -c --quiet "$q/inputs.sha256"
    pin=$(sha256sum "$checkpoint"|cut -d' ' -f1)
    if [[ -s "$q/checkpoint-evidence.sha256" ]]; then
        sha256sum -c --quiet "$q/checkpoint-evidence.sha256"
    else
        sha256sum "$checkpoint" "$fit/fit/contract.json" "$fit/registration.json" "$fit/fit/waveform-gradients.json" >"$q/checkpoint-evidence.sha256"
    fi
    if [[ -s "$q/$arm/summary.json" ]]; then
        test "$(jq -r '.checkpoint_sha256' "$q/$arm/summary.json")" = "$pin"
    else
        if [[ -d "$q/$arm" ]]; then
            failed="$q/$arm-failed-$(date +%s)"
            mv "$q/$arm" "$failed"
            if [[ -f "$q/render.log" ]]; then mv "$q/render.log" "$failed/render.log"; fi
            if [[ -f "$q/released.json" ]]; then mv "$q/released.json" "$failed/released.json"; fi
        fi
        until docker gpu discover >"$q/broker-before.json" &&
            jq -e '.available and (.gpu_health.admission_blocked|not) and (.inference_hold.active|not)' "$q/broker-before.json" >/dev/null &&
            place=$(python3 -m training_suite.observatory fit --want 11000 --floor 8500 --gpus 2,0 --shell); do
            obs render status=waiting 'log=Frozen checkpoint ready; wait for a compatible broker budget without evicting inference.'
            sleep 20
        done
        eval "$place"
        printf '\n## %s · Native E2 acoustic %s replay\n\n- Requesting %s MiB on GPU %s for %s actual new waveforms, exact original controls cached; estimated release 10 minutes.\n' "$(date '+%F %R %Z')" "$arm" "$FIT_MIB" "$FIT_INDEX" "$n" >>/work/chat/gpu-use.md
        obs render status=running "resources=gpu:$FIT_INDEX,lease:$worker,path:$q" 'log=Render actual E2 and causal HiFT on precisely the same committed code and native Talker conditions as the original baseline.'
        native=/eval/speech-to-speech/environments/sophon-32b-e2e/.venv/bin/python
        audit=/eval/fine-tuning-suite/sophon-voice/receipts/native-latent-scheduled-replay.mX6V5y/audit.json
        model=/eval/fine-tuning-suite/phosphor-prism/receipts/prism-harness-audio-buffer-recovery.ZssO13/model
        touch "$q/render.log"
        docker gpu run --owner "$worker" --gpu "$FIT_UUID" --vram-mib "$FIT_MIB" --ttl 120 --expected-duration 600 \
            --justification "Actual acoustic $arm checkpoint waveform qualification on all identical internal sources" \
            --ready-timeout 180 --ready-command "test -s '$q/$arm/ready.json'" -- \
            /bin/bash -c 'printf "%s\n" "$$" >"$1";shift;exec "$@"' _ "$q/worker.pid" \
            "$native" -u -c 'import runpy,sys;sys.path.append(sys.argv.pop(1));sys.argv.pop(0);runpy.run_path(sys.argv[0],run_name="__main__")' \
            "$PWD/.venv-test/lib/python3.12/site-packages" "$script" capture --root "$q" --fit "$fit" \
            --audit "$audit" --model "$model" --upstream "$PWD/runs/sophon-omni-native/intake/sophon" \
            --checkpoint-sha256 "$pin" --gpu "$FIT_UUID" --memory-mib "$((FIT_MIB-500))" >>"$q/render.log" 2>&1 &
        pid=$!
        ready=0
        while kill -0 "$pid" 2>/dev/null; do
            if [[ -s "$q/$arm/ready.json" && $ready == 0 ]]; then
                printf '\n- Acoustic %s replay ready on GPU %s.\n' "$arm" "$FIT_INDEX" >>/work/chat/gpu-use.md
                ready=1
            fi
            done_count=$(grep -c '^render ' "$q/render.log" || true)
            obs render "done=$((done_count+n))"
            sleep 5
        done
        status=0
        wait "$pid" || status=$?
        if [[ -s "$q/worker.pid" ]]; then
            python3 -m training_suite.observatory.release_gpu_scope --owner "$worker" --gpu "$FIT_UUID" \
                --worker-pid "$(cat "$q/worker.pid")" --out "$q/released.json" >"$q/release.log" 2>&1
            printf '\n- Broker confirmed GPU %s release after acoustic %s replay exit %s.\n' "$FIT_INDEX" "$arm" "$status" >>/work/chat/gpu-use.md
        fi
        ((status==0))
    fi
    sha256sum "$q/inputs.sha256" "$q/checkpoint-evidence.sha256" "$q/base/summary.json" "$q/$arm/summary.json" "$q/released.json" >"$q/render-evidence.sha256"
    obs render status=done "done=$((n*2))" "resources=path:$q" 'log=All original baseline and actual frozen candidate PCM and mels complete.'
    ;;
words)
    export CUDA_VISIBLE_DEVICES=''
    lex="$q/lexical"
    obs words status=waiting "resources=cpu,path:$q" "title=Independent ASR acoustic $arm" 'log=Await candidate waveform capture and completed prior exact baseline clocks.'
    await_receipt "$q/render-evidence.sha256" "$prefix-render"
    await_receipt "$prior/lexical/evidence.sha256" phosphor-voice-native-e2-supervised-flow-words
    sha256sum -c --quiet "$q/render-evidence.sha256" "$archive/evidence.sha256" "$prior/lexical/evidence.sha256"
    source "$exp/native_affect_scoring_assets.sh"
    verify_affect_scoring_assets >"$q/scoring-assets.log"
    if [[ ! -s "$lex/plan.json" ]]; then
        .venv-test/bin/python "$exp/prepare_supervised_e2_evaluation.py" --root "$q" --teacher "$teacher" --native "$archive" --previous-words "$prior/lexical" --candidate "$arm"
    fi
    count=$(jq '.new_unique_wavs' "$lex/plan.json")
    obs words status=running done=0 "total=$((2*count))" 'log=Run both independently pinned word clocks on distinct actual candidates; reuse exact original baseline.'
    if ((count>0)); then
        touch "$lex/ctc.log" "$lex/whisper.log"
        obs ctc status=running done=0 "total=$count" 'title=Independent CTC transcript'
        .venv-test/bin/python -u "$exp/audit_opening_breath.py" align --device cpu --model "$aligner/wav2vec2" --aligner "$aligner/aligner.json" \
            --aligner-sha256 "$aligner_sha" --inputs "$lex/ctc-input.json" --inputs-sha256 "$(sha256sum "$lex/ctc-input.json"|cut -d' ' -f1)" \
            --out "$lex/ctc" --include-word-offsets --progress >"$lex/ctc.log" 2>&1 &
        first=$!
        obs whisper status=running done=0 "total=$count" 'title=Independent Whisper transcript'
        .venv-test/bin/python -u "$exp/shard_playback_word_audit.py" --workers 4 --catalog "$lex/whisper-input.json" \
            --catalog-sha256 "$(sha256sum "$lex/whisper-input.json"|cut -d' ' -f1)" --asr "$asr" --asr-sha256 "$asr_sha" --out "$lex/whisper.json" >"$lex/whisper.log" 2>&1 &
        second=$!
        while kill -0 "$first" 2>/dev/null || kill -0 "$second" 2>/dev/null; do
            c=$(awk -F/ '$1~/^[0-9]+$/ {v=$1} END{print v+0}' "$lex/ctc.log")
            w=$(awk -F'[ /]' '/Whisper recordings/{v=$3}END{print v+0}' "$lex/whisper.log")
            obs ctc "done=$c";obs whisper "done=$w";obs words "done=$((c+w))"
            sleep 6
        done
        code=0
        wait "$first" || { code=$?;obs ctc status=failed; }
        wait "$second" || { code=$?;obs whisper status=failed; }
        ((code==0))
        sha256sum "$lex/"{ctc-input.json,whisper-input.json,ctc/summary.json,whisper.json} >"$lex/clock-evidence.sha256"
    else
        sha256sum "$lex/"{ctc-input.json,whisper-input.json} >"$lex/clock-evidence.sha256"
    fi
    obs ctc status=done "done=$count" "total=$count"
    obs whisper status=done "done=$count" "total=$count"
    .venv-test/bin/python "$q/score-words.py" "$lex"
    sha256sum "$q/score-words.py" "$exp/prepare_supervised_e2_evaluation.py" "$lex/"{plan.json,clock-evidence.sha256,absolute-audibility.json,decision.json} >"$lex/evidence.sha256"
    obs words status=done "done=$((2*count))" 'log=Complete original-level independent dual-ASR, word retention and final anchor checks.'
    ;;
quality)
    export CUDA_VISIBLE_DEVICES=''
    obs quality status=waiting "resources=cpu,path:$q" 'title=Actual original-level speech quality estimates'
    await_receipt "$q/quality/lexical/plan.json" "$prefix-words"
    await_receipt "$prior/quality-evidence.sha256" phosphor-voice-native-e2-supervised-flow-quality
    sha256sum -c --quiet "$q/render-evidence.sha256" "$teacher/reference-free-quality-evidence.sha256" "$models/evidence.sha256" "$prior/quality-evidence.sha256"
    .venv-test/bin/python "$exp/reuse_e2_quality_cache.py" --teacher "$teacher" --previous "$prior" --out "$q/previous-quality-cache"
    sha256sum "$q/previous-quality-cache/reference-free-quality.json" "$exp/reuse_e2_quality_cache.py" "$prior/quality-evidence.sha256" >"$q/quality-cache-evidence.sha256"
    obs quality status=running done=0 'log=Run fixed SQUIM on actual unique candidate PCM; exact original scores are reused.'
    touch "$q/quality.log"
    .venv-test/bin/python -u "$exp/score_provider_hift_quality.py" quality --root "$q/quality" --teacher "$q/previous-quality-cache" --models "$models" >"$q/quality.log" 2>&1 &
    pid=$!
    while kill -0 "$pid" 2>/dev/null; do
        n=$(grep -c '^quality ' "$q/quality.log" || true)
        t=$(awk -F'[ /]' '/^quality /{v=$3}END{print v+0}' "$q/quality.log")
        obs quality "done=$n" "total=$t"
        sleep 5
    done
    wait "$pid"
    sha256sum "$exp/score_provider_hift_quality.py" "$q/quality/"{lexical/plan.json,quality.json} "$models/evidence.sha256" "$q/quality-cache-evidence.sha256" >"$q/quality-evidence.sha256"
    n=$(jq '.new_unique_wavs' "$q/quality/quality.json")
    obs quality status=done "done=$n" "total=$n" 'log=All distinct actual candidate waveforms scored; estimated quality is ancillary.'
    ;;
speaker)
    export CUDA_VISIBLE_DEVICES=''
    export PYTHONPATH="$speaker_assets/current-library:$speaker_assets/dependencies:$PYTHONPATH"
    obs speaker status=waiting "resources=cpu,path:$q" 'title=Actual CAM++ and ECAPA identity retention'
    await_receipt "$q/lexical/plan.json" "$prefix-words"
    await_receipt "$prior/speaker-evidence.sha256" phosphor-voice-native-e2-supervised-flow-speaker
    sha256sum -c --quiet "$prior/speaker-evidence.sha256"
    source "$exp/native_affect_scoring_assets.sh"
    verify_affect_scoring_assets >"$q/speaker-assets.log"
    total=$(jq '(.members|length)+(.reference_members|length)' "$q/lexical/plan.json")
    obs speaker status=running done=0 "total=$total" 'log=External CAM++ and held ECAPA teacher checks on matched original-level waveform. Exact old speaker pairs are reused.'
    .venv-test/bin/python -u "$exp/score_e2_acoustic_retention_speaker.py" --root "$q" --teacher "$ecapa" \
        --teacher-manifest "$speaker_assets/teacher.json" --cam "$speaker" --cam-sha256 "$speaker_sha" --previous "$prior" >"$q/speaker.log" 2>&1 &
    pid=$!
    while kill -0 "$pid" 2>/dev/null; do
        n=$(grep -c '^speaker ' "$q/speaker.log" || true)
        obs speaker "done=$n"
        sleep 3
    done
    wait "$pid"
    sha256sum "$exp/score_e2_acoustic_retention_speaker.py" "$q/"{speaker.json,lexical/plan.json,render-evidence.sha256} "$speaker_assets/teacher.json" "$prior/speaker-evidence.sha256" >"$q/speaker-evidence.sha256"
    obs speaker status=done "done=$total" "log=$(jq -c '.summary' "$q/speaker.json")"
    ;;
mel)
    export CUDA_VISIBLE_DEVICES=''
    obs mel status=waiting "resources=cpu,path:$q" 'title=Measured source mel and native packet-join error'
    await_receipt "$q/render-evidence.sha256" "$prefix-render"
    sha256sum -c --quiet "$q/render-evidence.sha256" "$prior/mel-score-evidence.sha256"
    obs mel status=running done=0 total=404
    .venv-test/bin/python "$exp/score_e2_acoustic_retention_mels.py" --root "$q" --previous "$prior"
    sha256sum "$exp/score_e2_acoustic_retention_mels.py" "$q/"{mel-score.json,render-evidence.sha256} "$prior/mel-score-evidence.sha256" >"$q/mel-score-evidence.sha256"
    obs mel status=done done=404 total=404 "log=$(jq -c '.summary' "$q/mel-score.json")"
    ;;
decision)
    export CUDA_VISIBLE_DEVICES=''
    obs decision status=waiting "resources=cpu,path:$q" 'title=Actual acoustic checkpoint independent gate decision'
    for part in words quality speaker mel; do
        case $part in
            words) receipt="$q/lexical/evidence.sha256";;
            quality) receipt="$q/quality-evidence.sha256";;
            speaker) receipt="$q/speaker-evidence.sha256";;
            mel) receipt="$q/mel-score-evidence.sha256";;
        esac
        await_receipt "$receipt" "$prefix-$part"
        sha256sum -c --quiet "$receipt"
    done
    obs decision status=running 'log=Apply unchanged strict word, final anchor, external voice retention, and peak gates across every internal source cohort.'
    .venv-test/bin/python "$exp/qualify_supervised_e2_flow.py" --root "$q" >"$q/decision.log" 2>&1
    sha256sum "$exp/qualify_supervised_e2_flow.py" "$q/"{decision.json,render-evidence.sha256,lexical/evidence.sha256,speaker-evidence.sha256,quality-evidence.sha256,mel-score-evidence.sha256} >"$q/decision-evidence.sha256"
    obs decision status=done "log=$(jq -c '.decisions' "$q/decision.json")"
    ;;
*)
    exit 2
    ;;
esac
