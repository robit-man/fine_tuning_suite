#!/usr/bin/env bash
# Qualify fitting-only native source-concordant targets with the original HiFT.
set -Eeuo pipefail
umask 077
cd /work/fine_tuning_suite
q=$1
overlap=$2
prior=$3
teacher=$4
exp="$PWD/experiments/sophon-voice"
owner=phosphor-voice-native-e2-overlap-source-targets
stage=parity-native-e2-overlap-source-targets
obs(){ python3 -m training_suite.observatory push "$owner-capture" curriculum=phosphor-voice stage="$stage" kind=eval "$@" >/dev/null 2>&1 || true; }
trap 'obs status=failed "resources=path:$q" "log=Native source target qualification stopped at line $LINENO; fitting evidence preserved."' ERR
sha256sum --strict --status -c "$q/inputs.sha256" "$q/targets.sha256"
count=$(jq '.rows|length' "$q/targets.json")
obs status=waiting done=0 "total=$count" "resources=path:$q" 'log=Actual source-concordant target mels complete. Wait for GPU1 broker admission while preserving live voice and peer leases.'
until docker gpu discover > "$q/broker-before.json" && place=$(python3 -m training_suite.observatory fit --want 14000 --floor 11000 --gpus 1 --shell); do
    obs status=waiting 'log=Await broker admission; all working live and peer scopes retained.'
    sleep 20
done
eval "$place"
printf '\n## %s · Native overlap source target qualification\n\n- Requesting %s MiB GPU%s for114 actual source-concordant native waveform renders and114 verified original controls/rehearsals. Expected 8–12 minutes. Live voice and peers retain scope.\n' "$(date '+%F %R %Z')" "$FIT_MIB" "$FIT_INDEX" >> /work/chat/gpu-use.md
obs status=running "resources=gpu:$FIT_INDEX,lease:$owner,path:$q" 'log=Render source-concordant 300/600 Hz native mel targets with original HiFT and original sample clock; compare actual words, identity and 320/160/80ms residual.'
source=$(cat "$prior/source.path")
spk=/eval/fine-tuning-suite/sophon-voice/receipts/expressive-controls.Ikt529/whole-delivery-fit/matched-esd-four-affects.w3pL6w/esd-effort-source-expansion.YZpD4Q/codec-alignment.8aQqVU/contextual-affect-dynamics.IUK3Lx/speaker-identity-supervision.kT1w0s
ecapa=/eval/speech-to-speech/cache/huggingface/hub/models--speechbrain--spkrec-ecapa-voxceleb/snapshots/0f99f2d0ebe89ac095bcc5903c4dd8f72b367286
phones=/eval/fine-tuning-suite/sophon-voice/receipts/expressive-controls.Ikt529/whole-delivery-fit/native-pause-support.Lka8p8/phonetic-protection.09nfT9/phone-model.json
export PYTHONPATH="$spk/current-library:$spk/dependencies:$PWD:$exp:/eval/fine-tuning-suite/sophon-omni-native/dependencies/native-runtime:/eval/fine-tuning-suite/sophon-voice/receipts/native-voice-grain.sxl5Bi/metrics-deps" OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 FTS_NO_AUTO_INSTALL=1
native=/eval/speech-to-speech/environments/sophon-32b-e2e/.venv/bin/python
touch "$q/capture.log"
docker gpu run --owner "$owner" --gpu "$FIT_UUID" --vram-mib "$FIT_MIB" --ttl 120 --expected-duration 720 --ready-timeout 300 --ready-command "test -s $q/ready.json" --justification 'Actual native HiFT qualification of source-concordant acoustic targets against original fitting PCM' -- \
    /bin/bash -c 'printf "%s\n" "$$" > "$1";shift;exec "$@"' _ "$q/worker.pid" \
    "$native" -u -c 'import runpy,sys;sys.path.append(sys.argv.pop(1));sys.argv.pop(0);runpy.run_path(sys.argv[0],run_name="__main__")' \
    "$PWD/.venv-test/lib/python3.12/site-packages" "$exp/prepare_native_overlap_source_targets.py" capture --overlap "$overlap" --source-fit "$prior" --teacher "$teacher" \
    --targets "$source/targets/summary.json" --out "$q" --targets-sha256 "$(sha256sum "$q/targets.json"|cut -d' ' -f1)" --gpu "$FIT_UUID" --memory-mib "$((FIT_MIB-500))" \
    --model "$(cat "$prior/model.path")" --audit "$prior/model-audit.json" --upstream "$PWD/runs/sophon-omni-native/intake/sophon" --speaker-teacher "$ecapa" --speaker-manifest "$spk/teacher.json" --phones "$phones" > "$q/capture.log" 2>&1 &
worker=$!;ready=0
while kill -0 "$worker" 2>/dev/null; do
    if [[ $ready == 0 && -s "$q/ready.json" ]]; then ready=1; printf '\n- %s: actual native source target evaluator ready GPU%s.\n' "$(date '+%H:%M %Z')" "$FIT_INDEX" >> /work/chat/gpu-use.md; fi
    n=$(awk -F'[ /]' '/^case /{v=$2}END{print v+0}' "$q/capture.log")
    obs "done=$n"
    sleep 5
done
code=0;wait "$worker" || code=$?
if [[ -s "$q/worker.pid" ]]; then python3 -m training_suite.observatory.release_gpu_scope --owner "$owner" --gpu "$FIT_UUID" --worker-pid "$(cat "$q/worker.pid")" --out "$q/released.json" > "$q/release.log" 2>&1; fi
printf '\n- %s: native source target evaluation exit %s; verified broker release.\n' "$(date '+%H:%M %Z')" "$code" >> /work/chat/gpu-use.md
((code==0))
sha256sum "$q/"{targets.json,inputs.sha256,targets.sha256,result.json,released.json} > "$q/evidence.sha256"
obs status=done "done=$count" "total=$count" 'log=Complete actual native source-concordant waveform qualification. Inspect words, identity, physical residuals and preservation before selecting a fitting target.'
