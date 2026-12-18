#!/usr/bin/env bash
# Actual source-concordant native HiFT pitch retention diagnostic.
set -Eeuo pipefail
umask 077
cd /work/fine_tuning_suite
q=$1
source_targets=$2
overlap=$3
prior=$4
teacher=$5
history_repair=$6
exp="$PWD/experiments/sophon-voice"
owner=phosphor-voice-native-source-pitch-retention
stage=parity-native-source-pitch-retention
obs(){ python3 -m training_suite.observatory push "$owner-capture" curriculum=phosphor-voice stage="$stage" kind=eval "$@" >/dev/null 2>&1 || true; }
trap 'obs status=failed "resources=path:$q" "log=Native pitch diagnostic stopped line $LINENO; actual original evidence preserved."' ERR
sha256sum --strict --status -c "$q/inputs.sha256"
count=$(jq '.rows|length' "$q/registration.json")
obs status=waiting done=0 "total=$count" "resources=path:$q" 'log=Wait for current multi-turn caller source repair GPU1 scope to release; actual fitting-only registration complete.'
while [[ ! -s "$history_repair/released.json" ]];do
    if state=$(systemctl --user show phosphor-voice-contextual-history-repair.service --property=ActiveState --value 2>/dev/null);then
        case "$state" in inactive|failed) break;; esac
    fi
    sleep 10
done
until docker gpu discover > "$q/broker-before.json" && place=$(python3 -m training_suite.observatory fit --want 14000 --floor 11000 --gpus 1 --shell);do
    obs status=waiting 'log=Wait for bounded native pitch diagnostic admission, retaining live and peer scopes.';sleep 20
done
eval "$place"
printf '\n## %s · Native source pitch retention diagnostic\n\n- Requesting %s MiB GPU%s for228 actual native source-concordant PCM renders across two displacement strengths and two pitch references. Expected 8–12 minutes. Existing live and peer scopes retain placement.\n' "$(date '+%F %R %Z')" "$FIT_MIB" "$FIT_INDEX" >> /work/chat/gpu-use.md
obs status=running "resources=gpu:$FIT_INDEX,lease:$owner,path:$q" 'log=Actual original native HiFT output with quarter/half source-concordant displacement and own or retained original pitch; measure true words, speaker, pitch and three packet periods.'
source=$(cat "$prior/source.path")
spk=/eval/fine-tuning-suite/sophon-voice/receipts/expressive-controls.Ikt529/whole-delivery-fit/matched-esd-four-affects.w3pL6w/esd-effort-source-expansion.YZpD4Q/codec-alignment.8aQqVU/contextual-affect-dynamics.IUK3Lx/speaker-identity-supervision.kT1w0s
ecapa=/eval/speech-to-speech/cache/huggingface/hub/models--speechbrain--spkrec-ecapa-voxceleb/snapshots/0f99f2d0ebe89ac095bcc5903c4dd8f72b367286
phones=/eval/fine-tuning-suite/sophon-voice/receipts/expressive-controls.Ikt529/whole-delivery-fit/native-pause-support.Lka8p8/phonetic-protection.09nfT9/phone-model.json
export PYTHONPATH="$spk/current-library:$spk/dependencies:$PWD:$exp:/eval/fine-tuning-suite/sophon-omni-native/dependencies/native-runtime:/eval/fine-tuning-suite/sophon-voice/receipts/native-voice-grain.sxl5Bi/metrics-deps" OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 FTS_NO_AUTO_INSTALL=1
native=/eval/speech-to-speech/environments/sophon-32b-e2e/.venv/bin/python
touch "$q/capture.log"
docker gpu run --owner "$owner" --gpu "$FIT_UUID" --vram-mib "$FIT_MIB" --ttl 120 --expected-duration 720 --ready-timeout 300 --ready-command "test -s $q/ready.json" --justification 'Actual waveform diagnostic of authentic source low-band correction with original native F0 retention' -- \
    /bin/bash -c 'printf "%s\n" "$$" > "$1";shift;exec "$@"' _ "$q/worker.pid" \
    "$native" -u -c 'import runpy,sys;sys.path.append(sys.argv.pop(1));sys.argv.pop(0);runpy.run_path(sys.argv[0],run_name="__main__")' \
    "$PWD/.venv-test/lib/python3.12/site-packages" "$exp/probe_native_source_pitch_retention.py" capture --source-targets "$source_targets" --overlap "$overlap" --source-fit "$prior" --teacher "$teacher" \
    --targets "$source/targets/summary.json" --out "$q" --plan-sha256 "$(sha256sum "$q/registration.json"|cut -d' ' -f1)" --gpu "$FIT_UUID" --memory-mib "$((FIT_MIB-500))" \
    --model "$(cat "$prior/model.path")" --audit "$prior/model-audit.json" --upstream "$PWD/runs/sophon-omni-native/intake/sophon" --speaker-teacher "$ecapa" --speaker-manifest "$spk/teacher.json" --phones "$phones" > "$q/capture.log" 2>&1 &
worker=$!;ready=0
while kill -0 "$worker" 2>/dev/null;do
    if [[ $ready == 0 && -s "$q/ready.json" ]];then ready=1;printf '\n- %s: actual native source pitch evaluator ready GPU%s.\n' "$(date '+%H:%M %Z')" "$FIT_INDEX" >> /work/chat/gpu-use.md;fi
    n=$(awk -F'[ /]' '/^case /{v=$2}END{print v+0}' "$q/capture.log");obs "done=$n";sleep 5
done
code=0;wait "$worker" || code=$?
if [[ -s "$q/worker.pid" ]];then python3 -m training_suite.observatory.release_gpu_scope --owner "$owner" --gpu "$FIT_UUID" --worker-pid "$(cat "$q/worker.pid")" --out "$q/released.json" > "$q/release.log" 2>&1;fi
printf '\n- %s: native pitch retention diagnostic exit %s; verified broker release.\n' "$(date '+%H:%M %Z')" "$code" >> /work/chat/gpu-use.md
((code==0))
sha256sum "$q/"{registration.json,inputs.sha256,result.json,released.json} > "$q/evidence.sha256"
obs status=done "done=$count" "total=$count" 'log=Complete actual native pitch retention and source-concordant low-band comparison; inspect word and speaker gates and phase movement before selecting training direction.'
