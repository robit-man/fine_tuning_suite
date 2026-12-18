#!/usr/bin/env bash
# Fixed native HiFT projection comparison. Reuse original stock and deployed native PCM.
set -Eeuo pipefail
umask 077
cd /work/fine_tuning_suite
q=$1
teacher=$2
archive=$3
models=$4
ecapa=$5
speaker_assets=$6
scorer_runner=$7
exp="$PWD/experiments/sophon-voice"
arm=approved-hift-coherent-phase
prefix=phosphor-voice-native-e2-acoustic-retention-$arm
stage=parity-native-e2-acoustic-retention-$arm
fit=$(jq -r '.fit' "$q/qualification-contract.json")
prior=$(jq -r '.previous' "$q/qualification-contract.json")
part=render
obs(){ local name=$1;shift;python3 -m training_suite.observatory push "$prefix-$name" curriculum=phosphor-voice stage="$stage" kind=eval "$@" >/dev/null 2>&1 || true; }
trap 'obs "$part" status=failed "resources=path:$q" "log=Native HiFT held comparison stopped at line $LINENO; preserve all actual receipts."' ERR
export PYTHONPATH="$PWD:$exp:/eval/fine-tuning-suite/sophon-omni-native/dependencies/native-runtime" OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 FTS_NO_AUTO_INSTALL=1
sha256sum --strict --status -c "$q/inputs.sha256"
n=$(jq '.rows|length' "$q/registration.json")
obs render status=waiting "done=$((2*n))" "total=$((3*n))" "resources=path:$q" 'log=Exact original stock and approved PCM verified. Verified completed native HiFT fit. Wait for source collection scope release.'
sha256sum --strict --status -c "$fit/evidence.sha256"
source_receipt=$(cat "$q/source-capture.path")
while [[ ! -s "$source_receipt/released.json" ]]; do
    if state=$(systemctl --user show phosphor-voice-contextual-conversation-extension.service --property=ActiveState --value 2>/dev/null); then
        case "$state" in inactive|failed) break;; esac
    fi
    sleep 10
done
until docker gpu discover > "$q/broker-before.json" && place=$(python3 -m training_suite.observatory fit --want 11000 --floor 8500 --gpus 1 --shell); do
    obs render status=waiting 'log=Frozen HiFT checkpoint complete; wait for a broker-scoped GPU1 budget with live voice and peer inference retained.'
    sleep 20
done
eval "$place"
owner=$prefix-render
printf '\n## %s · Native HiFT coherent phase held qualification\n\n- Requesting %s MiB GPU%s for %s actual new frozen candidate renders, with 560 archived original/approved controls. Expected 10–15 minutes; live voice unchanged.\n' "$(date '+%F %R %Z')" "$FIT_MIB" "$FIT_INDEX" "$n" >> /work/chat/gpu-use.md
obs render status=running "resources=gpu:$FIT_INDEX,lease:$owner,path:$q" 'log=Original native E2/HiFT fixed conditioning, newly trained spectral output projection on exact approved production weights.'
native=/eval/speech-to-speech/environments/sophon-32b-e2e/.venv/bin/python
touch "$q/render.log"
docker gpu run --owner "$owner" --gpu "$FIT_UUID" --vram-mib "$FIT_MIB" --ttl 120 --expected-duration 900 --ready-timeout 240 --ready-command "test -s $q/$arm/ready.json" --justification 'Actual frozen native HiFT projection replay on complete registered original speech conditions' -- \
    /bin/bash -c 'printf "%s\n" "$$" > "$1";shift;exec "$@"' _ "$q/worker.pid" \
    "$native" -u -c 'import runpy,sys;sys.path.append(sys.argv.pop(1));sys.argv.pop(0);runpy.run_path(sys.argv[0],run_name="__main__")' \
    "$PWD/.venv-test/lib/python3.12/site-packages" "$exp/qualify_native_hift_coherent_phase.py" capture --root "$q" \
    --upstream "$PWD/runs/sophon-omni-native/intake/sophon" --gpu "$FIT_UUID" --memory-mib "$((FIT_MIB-500))" > "$q/render.log" 2>&1 &
worker=$!; ready=0
while kill -0 "$worker" 2>/dev/null; do
    if [[ $ready == 0 && -s "$q/$arm/ready.json" ]]; then
        ready=1;printf '\n- %s: actual native HiFT evaluator ready GPU%s, PID %s.\n' "$(date '+%H:%M %Z')" "$FIT_INDEX" "$(cat "$q/worker.pid")" >> /work/chat/gpu-use.md
    fi
    count=$(awk -F'[ /]' '/^render /{v=$2}END{print v+0}' "$q/render.log")
    obs render "done=$((2*n+count))"
    sleep 5
done
code=0;wait "$worker" || code=$?
if [[ -s "$q/worker.pid" ]]; then
    python3 -m training_suite.observatory.release_gpu_scope --owner "$owner" --gpu "$FIT_UUID" --worker-pid "$(cat "$q/worker.pid")" --out "$q/released.json" > "$q/release.log" 2>&1
fi
printf '\n- %s: actual native HiFT evaluation render exit %s; verified broker release.\n' "$(date '+%H:%M %Z')" "$code" >> /work/chat/gpu-use.md
((code==0))
sha256sum "$q/inputs.sha256" "$fit/evidence.sha256" "$q/"{base/summary.json,provider-rich-final/summary.json,"$arm"/summary.json,released.json} > "$q/render-evidence.sha256"
obs render status=done "done=$((3*n))" "total=$((3*n))" "resources=path:$q" 'log=Complete three-arm native PCM comparison, original stock and approved waveforms reused verbatim.'

part=words
export CUDA_VISIBLE_DEVICES=''
obs words status=running "resources=cpu,path:$q" 'log=Resolve original and transitive inherited recognizer archives for all three native arms.'
.venv-test/bin/python "$exp/prepare_e2_evaluation_with_archive_cache.py" --root "$q" --teacher "$teacher" --native "$archive" --previous-words "$prior/lexical" --candidate provider-rich-final --candidate "$arm"
fresh=$(jq '.new_unique_wavs' "$q/lexical/plan.json")
obs words "done=0" "total=$((2*fresh))" "log=All $((3*n)) logical waveform members; $fresh distinct new original PCM/reference pairs per clock. Prior exact archives reused."
.venv-test/bin/python "$exp/qualify_approved_e2_packet_phase.py" direct-plan --root "$q" --candidate-arm "$arm"
sha256sum "$exp/prepare_e2_evaluation_with_archive_cache.py" "$q/lexical/plan.json" "$q/approved-relative/lexical/plan.json" > "$q/clock-preparation-evidence.sha256"

# The prior archived scoring runner is the exact gate implementation used for
# the approved checkpoint. Its lexical prep is skipped because the complete
# three-arm plan above already exists. Both independent original clocks run.
declare -A workers
part=decision
for name in words speaker quality mel; do
    obs "$name" status=waiting "resources=cpu,path:$q" 'log=Actual frozen candidate captured; complete independent pinned scoring.'
    /bin/bash "$scorer_runner" "$name" "$q" "$fit" "$prior" "$teacher" "$archive" "$models" "$ecapa" "$speaker_assets" > "$q/$name-worker.log" 2>&1 &
    workers[$name]=$!
done
source "$exp/native_affect_scoring_assets.sh"
verify_affect_scoring_assets > "$q/approved-relative/scoring-assets.log"
export PYTHONPATH="$speaker_assets/current-library:$speaker_assets/dependencies:$PYTHONPATH"
obs approved-identity status=running done=0 "total=$n" "resources=cpu,path:$q/approved-relative" 'log=Actual original-level direct approved-to-candidate CAM++ and ECAPA comparisons.'
.venv-test/bin/python -u "$exp/score_e2_acoustic_retention_speaker.py" --root "$q/approved-relative" --teacher "$ecapa" --teacher-manifest "$speaker_assets/teacher.json" --cam "$speaker" --cam-sha256 "$speaker_sha" > "$q/approved-relative/speaker.log" 2>&1 &
direct=$!
while kill -0 "$direct" 2>/dev/null; do
    count=$(awk -F'[ /]' '/^speaker /{v=$2}END{print v+0}' "$q/approved-relative/speaker.log")
    obs approved-identity "done=$count"
    sleep 5
done
code=0;wait "$direct" || code=$?
if ((code==0)); then obs approved-identity status=done "done=$n" "total=$n"; else obs approved-identity status=failed; fi
for name in words speaker quality mel; do
    wait "${workers[$name]}" || { code=$?;obs "$name" status=failed "log=Actual $name worker failed; see $q/$name-worker.log"; }
done
((code==0))
/bin/bash "$scorer_runner" decision "$q" "$fit" "$prior" "$teacher" "$archive" "$models" "$ecapa" "$speaker_assets" > "$q/decision-worker.log" 2>&1
part=approved-phase
obs approved-phase status=running done=0 total=1 "resources=cpu,path:$q/approved-relative" 'log=Pair every original deployed voice output and new candidate across actual words, voice identity and measured packet phase; retain source waveform reference.'
.venv-test/bin/python "$exp/qualify_approved_e2_packet_phase.py" direct-score --root "$q" > "$q/approved-relative/decision.log" 2>&1
sha256sum "$exp/qualify_approved_e2_packet_phase.py" "$exp/qualify_native_hift_coherent_phase.py" "$q/approved-relative/"{lexical/plan.json,speaker.json,decision.json} "$q/"{lexical/evidence.sha256,decision-evidence.sha256,clock-preparation-evidence.sha256} > "$q/qualification-evidence.sha256"
obs approved-phase status=done done=1 total=1 'log=Complete 280 direct approved-relative comparisons; strict stock-relative decision and both independent word clocks separately sealed.'
if jq -e --arg arm "$arm" '.decisions[$arm]|all(.[];.passed)' "$q/decision.json" >/dev/null; then
    obs decision status=done 'log=All original stock-relative internal component gates pass. Independent generated affect and live qualification remain.'
else
    obs decision status=failed 'log=At least one original strict stock-relative component gate failed. Keep approved deployment and use full direct phase/word/speaker evidence for further fitting.'
fi
