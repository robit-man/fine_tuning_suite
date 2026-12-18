#!/usr/bin/env bash
# Render actual native candidates, release CUDA, then allow independent CPU scoring.
set -Eeuo pipefail
umask 077
cd /work/fine_tuning_suite
q=$1;stage=$2;prefix=$3;exp="$PWD/experiments/sophon-voice";owner=$prefix-render
obs(){ python3 -m training_suite.observatory push "$owner" curriculum=phosphor-voice stage="$stage" kind=eval "$@" >/dev/null 2>&1 || true; }
trap 'obs status=failed "resources=path:$q" "log=Actual native candidate rendering stopped at line $LINENO; existing waveform evidence retained."' ERR
sha256sum --strict --status -c "$q/inputs.sha256"
total=$(jq '.rows|length' "$q/registration.json");arms=$(jq '.strengths|length' "$q/registration.json")
obs status=waiting done=0 "total=$total" "resources=path:$q" 'log=Await small broker scope for exact original native HiFT PCM and candidate renders.'
until docker gpu discover > "$q/broker-before.json" && place=$(python3 -m training_suite.observatory fit --want 4000 --floor 3000 --gpus 1,2 --shell);do
    obs status=waiting 'log=Await native HiFT-only broker capacity while retaining live, peer and training scopes.';sleep 15
done
eval "$place"
printf '\n## %s · Native waveform correction candidate replay\n\n- Requesting %s MiB GPU%s for%s exact original replays and%s actual candidate PCM. Original E2 model constructed on CPU for exact source seed; only native HiFT GPU resident. Provisional 10–15m. Release before CPU scoring.\n' "$(date '+%F %R %Z')" "$FIT_MIB" "$FIT_INDEX" "$total" "$((total*arms))" >> /work/chat/gpu-use.md
obs status=running "resources=gpu:$FIT_INDEX,lease:$owner,path:$q" 'log=Actual native PCM, original seeded HiFT, exact F0, and three learned waveform correction strengths.'
spk=/eval/fine-tuning-suite/sophon-voice/receipts/expressive-controls.Ikt529/whole-delivery-fit/matched-esd-four-affects.w3pL6w/esd-effort-source-expansion.YZpD4Q/codec-alignment.8aQqVU/contextual-affect-dynamics.IUK3Lx/speaker-identity-supervision.kT1w0s
export PYTHONPATH="$spk/current-library:$spk/dependencies:$PWD:$exp:/eval/fine-tuning-suite/sophon-omni-native/dependencies/native-runtime:/eval/fine-tuning-suite/sophon-voice/receipts/native-voice-grain.sxl5Bi/metrics-deps" OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 FTS_NO_AUTO_INSTALL=1
native=/eval/speech-to-speech/environments/sophon-32b-e2e/.venv/bin/python
touch "$q/render.log"
docker gpu run --owner "$owner" --gpu "$FIT_UUID" --vram-mib "$FIT_MIB" --ttl 120 --expected-duration 900 --ready-timeout 240 --ready-command "test -s $q/ready.json" --justification 'Actual full-band native waveform texture fitting candidate PCM qualification' -- \
    /bin/bash -c 'printf "%s\n" "$$" > "$1";shift;exec "$@"' _ "$q/worker.pid" \
    "$native" -u -c 'import runpy,sys;sys.path.append(sys.argv.pop(1));sys.argv.pop(0);runpy.run_path(sys.argv[0],run_name="__main__")' \
    "$PWD/.venv-test/lib/python3.12/site-packages" "$exp/qualify_native_hift_context_correction.py" capture --out "$q" --upstream "$PWD/runs/sophon-omni-native/intake/sophon" --plan-sha256 "$(sha256sum "$q/registration.json"|cut -d' ' -f1)" --gpu "$FIT_UUID" --memory-mib "$((FIT_MIB-500))" > "$q/render.log" 2>&1 &
worker=$!;ready=0
while kill -0 "$worker" 2>/dev/null;do
    if [[ $ready == 0 && -s "$q/ready.json" ]];then ready=1;printf '\n- %s: native waveform candidate renderer ready GPU%s, exact original PCM and F0 preflight.\n' "$(date '+%H:%M %Z')" "$FIT_INDEX" >> /work/chat/gpu-use.md;fi
    count=$(awk -F'[ /]' '/^render /{v=$2}END{print v+0}' "$q/render.log");obs "done=$count";sleep 5
done
code=0;wait "$worker" || code=$?
if [[ -s "$q/worker.pid" ]];then python3 -m training_suite.observatory.release_gpu_scope --owner "$owner" --gpu "$FIT_UUID" --worker-pid "$(cat "$q/worker.pid")" --out "$q/released.json" > "$q/release.log" 2>&1;fi
printf '\n- %s: native waveform candidate renderer exit %s; verified broker release.\n' "$(date '+%H:%M %Z')" "$code" >> /work/chat/gpu-use.md
((code==0))
sha256sum "$q/"{registration.json,inputs.sha256,capture.json,released.json} > "$q/render-evidence.sha256"
obs status=done "done=$total" "total=$total" 'log=Complete original exact native PCM and actual candidate waveforms; GPU released before recognition.'
