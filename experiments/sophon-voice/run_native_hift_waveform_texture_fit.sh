#!/usr/bin/env bash
# Fit the full-corpus causal correction through actual original native HiFT PCM.
set -Eeuo pipefail
umask 077
cd /work/fine_tuning_suite
q=$1;exp="$PWD/experiments/sophon-voice"
owner=phosphor-voice-native-hift-waveform-texture-fit;stage=parity-native-hift-waveform-texture
obs(){ python3 -m training_suite.observatory push "$owner" curriculum=phosphor-voice stage="$stage" kind=train "$@" >/dev/null 2>&1 || true; }
trap 'obs status=failed "resources=path:$q" "log=Actual native waveform texture optimizer stopped at line $LINENO. Restore from the exact recorded optimizer state after diagnosis."' ERR
sha256sum --strict --status -c "$q/inputs.sha256"
groups=$(jq '.groups|length' "$q/registration.json")
obs status=waiting done=0 "total=$groups" "resources=path:$q" 'log=Await bounded original HiFT waveform training with frozen native F0 and measured source/rehearsal targets.'
until docker gpu discover > "$q/broker-before.json" && place=$(python3 -m training_suite.observatory fit --want 14000 --floor 11000 --gpus 1 --shell);do
    obs status=waiting 'log=Await GPU1 broker capacity; all current live and peer scopes retained.';sleep 20
done
eval "$place"
printf '\n## %s · Native full-band waveform texture and phase fit\n\n- Requesting %s MiB GPU%s for%s matched groups on all767 authentic source/native rehearsal cases. Actual original native waveform gradient, frozen F0, phone and voice protection. Provisional 60–120m; measured group pace to refine. Keep all peer and live scopes.\n' "$(date '+%F %R %Z')" "$FIT_MIB" "$FIT_INDEX" "$groups" >> /work/chat/gpu-use.md
obs status=running "resources=gpu:$FIT_INDEX,lease:$owner,path:$q" 'log=Exact approved native PCM and fixed excitation preflight before actual full-band waveform phase, spectral texture, periodicity and original-speech optimizer.'
spk=/eval/fine-tuning-suite/sophon-voice/receipts/expressive-controls.Ikt529/whole-delivery-fit/matched-esd-four-affects.w3pL6w/esd-effort-source-expansion.YZpD4Q/codec-alignment.8aQqVU/contextual-affect-dynamics.IUK3Lx/speaker-identity-supervision.kT1w0s
ecapa=/eval/speech-to-speech/cache/huggingface/hub/models--speechbrain--spkrec-ecapa-voxceleb/snapshots/0f99f2d0ebe89ac095bcc5903c4dd8f72b367286
phones=/eval/fine-tuning-suite/sophon-voice/receipts/expressive-controls.Ikt529/whole-delivery-fit/native-pause-support.Lka8p8/phonetic-protection.09nfT9/phone-model.json
export PYTHONPATH="$spk/current-library:$spk/dependencies:$PWD:$exp:/eval/fine-tuning-suite/sophon-omni-native/dependencies/native-runtime:/eval/fine-tuning-suite/sophon-voice/receipts/native-voice-grain.sxl5Bi/metrics-deps" OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 FTS_NO_AUTO_INSTALL=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
native=/eval/speech-to-speech/environments/sophon-32b-e2e/.venv/bin/python
if [[ -e "$q/ready.json" ]];then mv "$q/ready.json" "$q/ready.$(date +%s).json";fi
touch "$q/fit.log"
docker gpu run --owner "$owner" --gpu "$FIT_UUID" --vram-mib "$FIT_MIB" --ttl 120 --expected-duration 7200 --ready-timeout 300 --ready-command "test -s $q/ready.json" --justification 'Full fitting-only actual native waveform texture and coherent phase optimizer with original excitation and content guards' -- \
    /bin/bash -c 'printf "%s\n" "$$" > "$1";shift;exec "$@"' _ "$q/worker.pid" \
    "$native" -u -c 'import runpy,sys;sys.path.append(sys.argv.pop(1));sys.argv.pop(0);runpy.run_path(sys.argv[0],run_name="__main__")' \
    "$PWD/.venv-test/lib/python3.12/site-packages" "$exp/fit_native_hift_waveform_texture.py" fit --out "$q" --upstream "$PWD/runs/sophon-omni-native/intake/sophon" --gpu "$FIT_UUID" --memory-mib "$((FIT_MIB-500))" \
    --plan-sha256 "$(sha256sum "$q/registration.json"|cut -d' ' -f1)" --speaker-teacher "$ecapa" --speaker-manifest "$spk/teacher.json" --phones "$phones" >> "$q/fit.log" 2>&1 &
worker=$!;ready=0
while kill -0 "$worker" 2>/dev/null;do
    if [[ $ready == 0 && -s "$q/ready.json" ]];then ready=1;printf '\n- %s: native waveform texture optimizer ready GPU%s, original PCM/frozen excitation preflight complete.\n' "$(date '+%H:%M %Z')" "$FIT_INDEX" >> /work/chat/gpu-use.md;fi
    count=$(awk -F'[ /]' '/^group /{v=$2}END{print v+0}' "$q/fit.log");obs "done=$count";sleep 10
done
code=0;wait "$worker" || code=$?
if [[ -s "$q/worker.pid" ]];then python3 -m training_suite.observatory.release_gpu_scope --owner "$owner" --gpu "$FIT_UUID" --worker-pid "$(cat "$q/worker.pid")" --out "$q/released.json" > "$q/release.log" 2>&1;fi
printf '\n- %s: native waveform texture optimizer exit %s; verified broker release.\n' "$(date '+%H:%M %Z')" "$code" >> /work/chat/gpu-use.md
((code==0))
sha256sum "$q/"{registration.json,inputs.sha256,fit.json,context-correction.safetensors,released.json} > "$q/evidence.sha256"
obs status=done "done=$groups" "total=$groups" 'log=All full-corpus actual waveform texture and phase optimizer groups complete; original excitation and actual fitting PCM candidate qualification follow.'
