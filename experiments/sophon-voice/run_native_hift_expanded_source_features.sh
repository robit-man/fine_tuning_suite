#!/usr/bin/env bash
# Capture the full fitting-only native acoustic feature corpus after held rendering.
set -Eeuo pipefail
umask 077
cd /work/fine_tuning_suite
q=$1;source_fit=$2;pilot=$3;held=$4
exp="$PWD/experiments/sophon-voice"
owner=phosphor-voice-native-hift-expanded-source-features
stage=parity-native-hift-expanded-source-features
obs(){ python3 -m training_suite.observatory push "$owner-capture" curriculum=phosphor-voice stage="$stage" kind=eval "$@" >/dev/null 2>&1 || true; }
trap 'obs status=failed "resources=path:$q" "log=Expanded native fitting feature capture stopped at line $LINENO; actual source evidence retained."' ERR
sha256sum --strict --status -c "$q/inputs.sha256"
total=$(jq '.rows|length' "$q/registration.json")
reuse=$(jq '.pilot_reuse|length' "$q/registration.json")
obs status=waiting "done=$reuse" "total=$total" "resources=path:$q" 'log=Exact pilot assets verified. Await prior GPU1 held renderer release while independent CPU scoring can proceed.'
while [[ ! -s "$held/released.json" ]];do
    state=$(systemctl --user show phosphor-voice-native-hift-input-projection-held.service -p ActiveState --value 2>/dev/null || true)
    case "$state" in inactive|failed) break;;esac
    sleep 15
done
until docker gpu discover > "$q/broker-before.json" && place=$(python3 -m training_suite.observatory fit --want 14000 --floor 11000 --gpus 1 --shell);do
    obs status=waiting 'log=Await GPU1 broker admission with live voice and peer scopes retained.'
    sleep 20
done
eval "$place"
printf '\n## %s · Expanded native acoustic feature targets\n\n- Requesting %s MiB GPU%s for%s new original fitting sources and%s exact pilot feature/PCM reuses. Two actual fixed-context overlap solves per new same-voice source and original native PCM; provisional 30–45m. Live voice and peer scopes retained.\n' "$(date '+%F %R %Z')" "$FIT_MIB" "$FIT_INDEX" "$((total-reuse))" "$reuse" >> /work/chat/gpu-use.md
obs status=running "resources=gpu:$FIT_INDEX,lease:$owner,path:$q" 'log=Capture original approved native mel/PCM and both overlap directions, intersect authentic source targets. Protected held inputs excluded.'
spk=/eval/fine-tuning-suite/sophon-voice/receipts/expressive-controls.Ikt529/whole-delivery-fit/matched-esd-four-affects.w3pL6w/esd-effort-source-expansion.YZpD4Q/codec-alignment.8aQqVU/contextual-affect-dynamics.IUK3Lx/speaker-identity-supervision.kT1w0s
ecapa=/eval/speech-to-speech/cache/huggingface/hub/models--speechbrain--spkrec-ecapa-voxceleb/snapshots/0f99f2d0ebe89ac095bcc5903c4dd8f72b367286
phones=/eval/fine-tuning-suite/sophon-voice/receipts/expressive-controls.Ikt529/whole-delivery-fit/native-pause-support.Lka8p8/phonetic-protection.09nfT9/phone-model.json
export PYTHONPATH="$spk/current-library:$spk/dependencies:$PWD:$exp:/eval/fine-tuning-suite/sophon-omni-native/dependencies/native-runtime:/eval/fine-tuning-suite/sophon-voice/receipts/native-voice-grain.sxl5Bi/metrics-deps" OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 FTS_NO_AUTO_INSTALL=1
native=/eval/speech-to-speech/environments/sophon-32b-e2e/.venv/bin/python
if [[ -e "$q/ready.json" ]];then mv "$q/ready.json" "$q/ready.$(date +%s).json";fi
if [[ -e "$q/capture.log" ]];then mv "$q/capture.log" "$q/capture.$(date +%s).log";fi
touch "$q/capture.log"
docker gpu run --owner "$owner" --gpu "$FIT_UUID" --vram-mib "$FIT_MIB" --ttl 120 --expected-duration 2700 --ready-timeout 300 --ready-command "test -s $q/ready.json" --justification 'Complete fitting-only native acoustic feature capture with exact approved mel, PCM and authentic overlap targets' -- \
    /bin/bash -c 'printf "%s\n" "$$" > "$1";shift;exec "$@"' _ "$q/worker.pid" \
    "$native" -u -c 'import runpy,sys;sys.path.append(sys.argv.pop(1));sys.argv.pop(0);runpy.run_path(sys.argv[0],run_name="__main__")' \
    "$PWD/.venv-test/lib/python3.12/site-packages" "$exp/prepare_native_hift_expanded_source_features.py" capture --out "$q" --source-fit "$source_fit" --pilot "$pilot" \
    --plan-sha256 "$(sha256sum "$q/registration.json"|cut -d' ' -f1)" --gpu "$FIT_UUID" --memory-mib "$((FIT_MIB-500))" \
    --model "$(cat "$source_fit/model.path")" --audit "$source_fit/model-audit.json" --upstream "$PWD/runs/sophon-omni-native/intake/sophon" \
    --speaker-teacher "$ecapa" --speaker-manifest "$spk/teacher.json" --phones "$phones" > "$q/capture.log" 2>&1 &
worker=$!;ready=0
while kill -0 "$worker" 2>/dev/null;do
    if [[ $ready == 0 && -s "$q/ready.json" ]];then ready=1;printf '\n- %s: expanded native source feature capture ready GPU%s.\n' "$(date '+%H:%M %Z')" "$FIT_INDEX" >> /work/chat/gpu-use.md;fi
    count=$(awk -F'[ /]' '/^case /{v=$2}END{print v+0}' "$q/capture.log")
    completed=$(find "$q/records" -maxdepth 1 -name '*.json' 2>/dev/null | wc -l || true)
    obs "done=$((reuse+completed))" "log=Original/reused native capture roster checked $count/$total; $completed fresh source feature and PCM records complete."
    sleep 5
done
code=0;wait "$worker" || code=$?
if [[ -s "$q/worker.pid" ]];then python3 -m training_suite.observatory.release_gpu_scope --owner "$owner" --gpu "$FIT_UUID" --worker-pid "$(cat "$q/worker.pid")" --out "$q/released.json" > "$q/release.log" 2>&1;fi
printf '\n- %s: expanded native source feature capture exit %s; verified broker release.\n' "$(date '+%H:%M %Z')" "$code" >> /work/chat/gpu-use.md
((code==0))
sha256sum "$q/"{registration.json,inputs.sha256,targets.json,released.json} > "$q/evidence.sha256"
obs status=done "done=$total" "total=$total" 'log=All original fitting native mel/PCM and source-concordant features accounted for. Full-corpus learned native acoustic fitting follows.'
