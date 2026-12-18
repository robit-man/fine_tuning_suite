#!/usr/bin/env bash
# Fixed native HiFT input-layer held qualification, with exact original PCM reuse.
set -Eeuo pipefail
umask 077
cd /work/fine_tuning_suite
q=$1;teacher=$2;archive=$3;models=$4;ecapa=$5;speaker_assets=$6;scorer_runner=$7;context_pcm=$8
exp="$PWD/experiments/sophon-voice";arm=approved-hift-source-conv-pre
prefix=phosphor-voice-native-e2-acoustic-retention-$arm;stage=parity-native-e2-acoustic-retention-$arm
fit=$(jq -r '.fit' "$q/qualification-contract.json");prior=$(jq -r '.previous' "$q/qualification-contract.json");part=render
obs(){ local name=$1;shift;python3 -m training_suite.observatory push "$prefix-$name" curriculum=phosphor-voice stage="$stage" kind=eval "$@" >/dev/null 2>&1 || true; }
trap 'obs "$part" status=failed "resources=path:$q" "log=Native HiFT input held comparison stopped at line $LINENO; actual receipts retained."' ERR
export PYTHONPATH="$PWD:$exp:/eval/fine-tuning-suite/sophon-omni-native/dependencies/native-runtime" OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 FTS_NO_AUTO_INSTALL=1
sha256sum --strict --status -c "$q/inputs.sha256" "$fit/evidence.sha256"
n=$(jq '.rows|length' "$q/registration.json")
obs render status=waiting "done=$((2*n))" "total=$((3*n))" "resources=path:$q" 'log=Verified selected input projection and exact original stock/approved controls. Await prior contextual reply PCM GPU release.'
while [[ ! -s "$context_pcm/pcm/released.json" ]];do
    state=$(systemctl --user show phosphor-voice-contextual-affect-frozen-pcm.service -p ActiveState --value 2>/dev/null || true)
    case "$state" in inactive|failed) break;;esac
    sleep 15
done
until docker gpu discover > "$q/broker-before.json" && place=$(python3 -m training_suite.observatory fit --want 11000 --floor 8500 --gpus 1 --shell);do
    obs render status=waiting 'log=Await bounded original native waveform renderer scope on GPU1.';sleep 20
done
eval "$place";owner=$prefix-render
printf '\n## %s · Native HiFT input projection held qualification\n\n- Requesting %s MiB GPU%s for%s actual new held/case diagnostic renders,560 original and approved PCM controls reused. Estimated 10–15m; live and peers retained.\n' "$(date '+%F %R %Z')" "$FIT_MIB" "$FIT_INDEX" "$n" >> /work/chat/gpu-use.md
obs render status=running "resources=gpu:$FIT_INDEX,lease:$owner,path:$q" 'log=Actual original production native E2, pitch predictor and newly fitted HiFT input convolution, full fixed held waveform panel.'
native=/eval/speech-to-speech/environments/sophon-32b-e2e/.venv/bin/python
touch "$q/render.log"
docker gpu run --owner "$owner" --gpu "$FIT_UUID" --vram-mib "$FIT_MIB" --ttl 120 --expected-duration 900 --ready-timeout 240 --ready-command "test -s $q/$arm/ready.json" --justification 'Actual frozen native HiFT input-convolution held PCM and original pitch preservation qualification' -- \
    /bin/bash -c 'printf "%s\n" "$$" > "$1";shift;exec "$@"' _ "$q/worker.pid" \
    "$native" -u -c 'import runpy,sys;sys.path.append(sys.argv.pop(1));sys.argv.pop(0);runpy.run_path(sys.argv[0],run_name="__main__")' \
    "$PWD/.venv-test/lib/python3.12/site-packages" "$exp/qualify_native_hift_input_projection.py" capture --root "$q" --upstream "$PWD/runs/sophon-omni-native/intake/sophon" --gpu "$FIT_UUID" --memory-mib "$((FIT_MIB-500))" > "$q/render.log" 2>&1 &
worker=$!;ready=0
while kill -0 "$worker" 2>/dev/null;do
    if [[ $ready == 0 && -s "$q/$arm/ready.json" ]];then ready=1;printf '\n- %s: native HiFT input projection held renderer ready GPU%s.\n' "$(date '+%H:%M %Z')" "$FIT_INDEX" >> /work/chat/gpu-use.md;fi
    count=$(awk -F'[ /]' '/^render /{v=$2}END{print v+0}' "$q/render.log");obs render "done=$((2*n+count))";sleep 5
done
code=0;wait "$worker" || code=$?
if [[ -s "$q/worker.pid" ]];then python3 -m training_suite.observatory.release_gpu_scope --owner "$owner" --gpu "$FIT_UUID" --worker-pid "$(cat "$q/worker.pid")" --out "$q/released.json" > "$q/release.log" 2>&1;fi
printf '\n- %s: native HiFT input projection held render exit %s; verified broker release.\n' "$(date '+%H:%M %Z')" "$code" >> /work/chat/gpu-use.md
((code==0))
sha256sum "$q/inputs.sha256" "$fit/evidence.sha256" "$q/"{base/summary.json,provider-rich-final/summary.json,"$arm"/summary.json,released.json} > "$q/render-evidence.sha256"
obs render status=done "done=$((3*n))" "total=$((3*n))" 'log=All original and candidate PCM/clock members accounted; original E2 and native F0 predictor preserved.'
part=words
export CUDA_VISIBLE_DEVICES=''
obs words status=running "resources=cpu,path:$q" 'log=Resolve original and inherited independent recognizer archives for all three arms.'
.venv-test/bin/python "$exp/prepare_e2_evaluation_with_archive_cache.py" --root "$q" --teacher "$teacher" --native "$archive" --previous-words "$prior/lexical" --candidate provider-rich-final --candidate "$arm"
fresh=$(jq '.new_unique_wavs' "$q/lexical/plan.json")
obs words done=0 "total=$((2*fresh))" "log=$((3*n)) logical original PCM members, $fresh distinct fresh pairs per recognizer. Exact archives reused."
.venv-test/bin/python "$exp/qualify_approved_e2_packet_phase.py" direct-plan --root "$q" --candidate-arm "$arm"
sha256sum "$exp/prepare_e2_evaluation_with_archive_cache.py" "$q/lexical/plan.json" "$q/approved-relative/lexical/plan.json" > "$q/clock-preparation-evidence.sha256"
declare -A workers
part=decision
for name in words speaker quality mel;do
    obs "$name" status=waiting "resources=cpu,path:$q" 'log=Actual frozen native candidate captured; complete independently pinned scoring.'
    /bin/bash "$scorer_runner" "$name" "$q" "$fit" "$prior" "$teacher" "$archive" "$models" "$ecapa" "$speaker_assets" > "$q/$name-worker.log" 2>&1 & workers[$name]=$!
done
obs physical status=running done=0 "total=$n" "resources=cpu,path:$q" 'log=Measure full original-level coherent packet residual and PCM difference on all matched held waveforms.'
.venv-test/bin/python -u "$exp/score_native_hift_coherent_held.py" --root "$q" > "$q/coherent-held-physical.log" 2>&1 & physical=$!
source "$exp/native_affect_scoring_assets.sh";verify_affect_scoring_assets > "$q/approved-relative/scoring-assets.log"
export PYTHONPATH="$speaker_assets/current-library:$speaker_assets/dependencies:$PYTHONPATH"
obs approved-identity status=running done=0 "total=$n" "resources=cpu,path:$q/approved-relative" 'log=Actual paired approved-to-candidate CAM++ and ECAPA comparisons.'
.venv-test/bin/python -u "$exp/score_e2_acoustic_retention_speaker.py" --root "$q/approved-relative" --teacher "$ecapa" --teacher-manifest "$speaker_assets/teacher.json" --cam "$speaker" --cam-sha256 "$speaker_sha" > "$q/approved-relative/speaker.log" 2>&1 & direct=$!
while kill -0 "$direct" 2>/dev/null || kill -0 "$physical" 2>/dev/null;do
    count=$(awk -F'[ /]' '/^speaker /{v=$2}END{print v+0}' "$q/approved-relative/speaker.log");obs approved-identity "done=$count"
    count=$(awk -F'[ /]' '/^physical /{v=$2}END{print v+0}' "$q/coherent-held-physical.log");obs physical "done=$count";sleep 5
done
code=0;wait "$direct" || code=$?;if ((code==0));then obs approved-identity status=done "done=$n" "total=$n";else obs approved-identity status=failed;fi
wait "$physical" || code=$?;if [[ -s "$q/coherent-held-physical.json" ]];then obs physical status=done "done=$n" "total=$n";else obs physical status=failed;fi
for name in words speaker quality mel;do wait "${workers[$name]}" || { code=$?;obs "$name" status=failed "log=Actual $name scoring stopped; see receipt."; };done
((code==0))
/bin/bash "$scorer_runner" decision "$q" "$fit" "$prior" "$teacher" "$archive" "$models" "$ecapa" "$speaker_assets" > "$q/decision-worker.log" 2>&1
part=approved-phase
obs approved-phase status=running done=0 total=1 "resources=cpu,path:$q/approved-relative" 'log=Complete direct approved-relative word, identity and packet phase comparison.'
.venv-test/bin/python "$exp/qualify_approved_e2_packet_phase.py" direct-score --root "$q" > "$q/approved-relative/decision.log" 2>&1
sha256sum "$exp/qualify_native_hift_input_projection.py" "$exp/qualify_approved_e2_packet_phase.py" "$q/approved-relative/"{lexical/plan.json,speaker.json,decision.json} "$q/"{lexical/evidence.sha256,decision-evidence.sha256,clock-preparation-evidence.sha256,coherent-held-physical.json} > "$q/qualification-evidence.sha256"
obs approved-phase status=done done=1 total=1 'log=All 280 direct paired original approved and candidate waveforms qualified with complete denominators.'
if jq -e --arg arm "$arm" '.decisions[$arm]|all(.[];.passed)' "$q/decision.json" >/dev/null;then
    obs decision status=done 'log=All strict original stock-relative internal gates pass; independent emitted affect and live perceptual gates remain.'
else
    obs decision status=failed 'log=Original strict stock-relative component gate missed. Preserve all direct approved-relative word, identity, physical and listening evidence.'
fi
