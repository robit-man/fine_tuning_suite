#!/usr/bin/env bash
# Isolated learned native E2/F0 fit following the completed source pitch comparison.
set -Eeuo pipefail
umask 077
cd /work/fine_tuning_suite
q=$1;diagnostic=$2;source_targets=$3;overlap=$4;prior=$5;teacher=$6;replacement=$7
exp="$PWD/experiments/sophon-voice";owner=phosphor-voice-native-e2-source-pitch-fit;stage=parity-native-e2-source-pitch-fit
obs(){ python3 -m training_suite.observatory push "$owner" curriculum=phosphor-voice stage="$stage" kind=train "$@" >/dev/null 2>&1 || true; }
validation(){ python3 -m training_suite.observatory push "$owner-validation" curriculum=phosphor-voice stage="$stage" kind=eval "$@" >/dev/null 2>&1 || true; }
trap 'obs status=failed "resources=path:$q" "log=Native joint E2/F0 fitting stopped line $LINENO; preserve actual evidence and epoch states."' ERR
sha256sum --strict --status -c "$q/inputs.sha256"
count=$(jq '(.groups|length) * .epochs' "$q/registration.json")
validation_total=$(jq '(.rows|length) * (.epochs+2)' "$q/registration.json")
obs status=waiting done=0 "total=$count" "resources=path:$q" 'log=Wait for current alternate caller capture GPU1 scope to release. All original76 fitting cases and joint acoustic targets registered.'
while [[ ! -s "$replacement/released.json" ]];do
    state=$(systemctl --user show phosphor-voice-contextual-history-replacements.service --property=ActiveState --value 2>/dev/null || true)
    case "$state" in inactive|failed) break;; esac
    sleep 10
done
until docker gpu discover > "$q/broker-before.json" && place=$(python3 -m training_suite.observatory fit --want 16000 --floor 14000 --gpus 1 --shell);do
    obs status=waiting 'log=Await bounded native E2 decoder and F0 fitting budget; keep live speech and peers.';sleep 20
done
eval "$place"
printf '\n## %s · Native E2 and pitch preservation fit\n\n- Requesting %s MiB GPU%s for%s native optimizer groups and complete per-epoch own-pitch waveform validation. Estimated 15–30m before measured throughput. Existing live and peer scopes retained.\n' "$(date '+%F %R %Z')" "$FIT_MIB" "$FIT_INDEX" "$count" >> /work/chat/gpu-use.md
obs status=running "resources=gpu:$FIT_INDEX,lease:$owner,path:$q" 'log=Fit native E2 LoRA and native F0 input convolution to actual source-concordant low-band mel and original F0 targets, with original native rehearsal.'
validation status=waiting done=0 "total=$validation_total" 'log=Complete original own-pitch PCM and actual per-epoch transcript/speaker/packet retention validation.'
source=$(cat "$prior/source.path")
spk=/eval/fine-tuning-suite/sophon-voice/receipts/expressive-controls.Ikt529/whole-delivery-fit/matched-esd-four-affects.w3pL6w/esd-effort-source-expansion.YZpD4Q/codec-alignment.8aQqVU/contextual-affect-dynamics.IUK3Lx/speaker-identity-supervision.kT1w0s
ecapa=/eval/speech-to-speech/cache/huggingface/hub/models--speechbrain--spkrec-ecapa-voxceleb/snapshots/0f99f2d0ebe89ac095bcc5903c4dd8f72b367286
phones=/eval/fine-tuning-suite/sophon-voice/receipts/expressive-controls.Ikt529/whole-delivery-fit/native-pause-support.Lka8p8/phonetic-protection.09nfT9/phone-model.json
export PYTHONPATH="$spk/current-library:$spk/dependencies:$PWD:$exp:/eval/fine-tuning-suite/sophon-omni-native/dependencies/native-runtime:/eval/fine-tuning-suite/sophon-voice/receipts/native-voice-grain.sxl5Bi/metrics-deps" OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 FTS_NO_AUTO_INSTALL=1
native=/eval/speech-to-speech/environments/sophon-32b-e2e/.venv/bin/python
touch "$q/fit.log"
docker gpu run --owner "$owner" --gpu "$FIT_UUID" --vram-mib "$FIT_MIB" --ttl 120 --expected-duration 1800 --ready-timeout 300 --ready-command "test -s $q/ready.json" --justification 'Native shared E2 and F0 predictor fitting with authentic low-band mel and original pitch retention' -- \
    /bin/bash -c 'printf "%s\n" "$$" > "$1";shift;exec "$@"' _ "$q/worker.pid" \
    "$native" -u -c 'import runpy,sys;sys.path.append(sys.argv.pop(1));sys.argv.pop(0);runpy.run_path(sys.argv[0],run_name="__main__")' \
    "$PWD/.venv-test/lib/python3.12/site-packages" "$exp/fit_native_e2_source_pitch.py" fit --diagnostic "$diagnostic" --source-targets "$source_targets" --overlap "$overlap" --source-fit "$prior" --teacher "$teacher" \
    --targets "$source/targets/summary.json" --out "$q" --plan-sha256 "$(sha256sum "$q/registration.json"|cut -d' ' -f1)" --gpu "$FIT_UUID" --memory-mib "$((FIT_MIB-500))" \
    --model "$(cat "$prior/model.path")" --audit "$prior/model-audit.json" --upstream "$PWD/runs/sophon-omni-native/intake/sophon" --speaker-teacher "$ecapa" --speaker-manifest "$spk/teacher.json" --phones "$phones" > "$q/fit.log" 2>&1 &
worker=$!;ready=0
while kill -0 "$worker" 2>/dev/null;do
    if [[ $ready == 0 && -s "$q/ready.json" ]];then ready=1;printf '\n- %s: native joint E2/F0 actual fit ready GPU%s.\n' "$(date '+%H:%M %Z')" "$FIT_INDEX" >> /work/chat/gpu-use.md;fi
    n=$(awk -F'[ /]' '/^group /{v=$2}END{print v+0}' "$q/fit.log");v=$(awk '/^validate /{n++}END{print n+0}' "$q/fit.log")
    last=$(awk '/^(prepare|group|validate|epoch) /{v=$0}END{print v}' "$q/fit.log")
    obs "done=$n" "log=Actual worker ${last:-initializing}; verified worker PID $(cat "$q/worker.pid" 2>/dev/null || true)."
    if [[ "$last" == validate* ]];then validation status=running "done=$v" "total=$validation_total" "log=$last";else validation status=waiting "done=$v" "total=$validation_total" 'log=Next full fitting-only actual waveform guard follows optimizer epoch.';fi
    sleep 5
done
code=0;wait "$worker" || code=$?
if [[ -s "$q/worker.pid" ]];then python3 -m training_suite.observatory.release_gpu_scope --owner "$owner" --gpu "$FIT_UUID" --worker-pid "$(cat "$q/worker.pid")" --out "$q/released.json" > "$q/release.log" 2>&1;fi
printf '\n- %s: native joint E2/F0 fit exit %s; verified broker release.\n' "$(date '+%H:%M %Z')" "$code" >> /work/chat/gpu-use.md
((code==0))
sha256sum "$q/"{registration.json,inputs.sha256,fit.json,e2-source-pitch.safetensors,hift-pitch.safetensors,released.json} > "$q/evidence.sha256"
accepted=$(jq '.accepted_updates' "$q/fit.json");status=done;if ((accepted==0));then status=failed;fi
obs "status=$status" "done=$count" "total=$count" "log=All actual updates complete, $accepted accepted after fitting waveform guards; independent held qualification follows any accepted candidate."
validation status=done "done=$validation_total" "total=$validation_total" 'log=All actual original, epoch and final native own-pitch fitting waveform validations recorded.'
