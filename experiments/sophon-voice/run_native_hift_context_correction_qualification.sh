#!/usr/bin/env bash
# Generate candidate native PCM under a small scope, then score on CPU.
set -Eeuo pipefail
umask 077
cd /work/fine_tuning_suite
q=$1;teacher=$2;stage=$3;prefix=$4
exp="$PWD/experiments/sophon-voice"
part=render
obs(){ local phase=$1;shift;python3 -m training_suite.observatory push "$prefix-$phase" curriculum=phosphor-voice stage="$stage" kind=eval "$@" >/dev/null 2>&1 || true; }
trap 'obs "$part" status=failed "resources=path:$q" "log=Actual native context correction qualification stopped at line $LINENO; evidence retained."' ERR
sha256sum --strict --status -c "$q/inputs.sha256"
total=$(jq '.rows|length' "$q/registration.json")
arms=$(jq '.strengths|length' "$q/registration.json")
obs render status=waiting done=0 "total=$total" "resources=path:$q" 'log=Await bounded native HiFT-only scope. Original approved cached mel and PCM registered; E2 weights remain on CPU.'
until docker gpu discover > "$q/broker-before.json" && place=$(python3 -m training_suite.observatory fit --want 4000 --floor 3000 --gpus 1,2 --shell);do
    obs render status=waiting 'log=Await broker capacity, preserving live voice, current training and peer scopes.';sleep 15
done
eval "$place";owner=$prefix-render
printf '\n## %s · Native contextual correction fitting qualification\n\n- Requesting %s MiB GPU%s for %s exact original HiFT PCM replays and %s new learned candidate PCM. Only original HiFT and tiny context correction GPU resident, original E2 CPU construction for exact excitation seed. Expected 4–7m, release before CPU recognition. Live, training and peer scopes retained.\n' "$(date '+%F %R %Z')" "$FIT_MIB" "$FIT_INDEX" "$total" "$((total*arms))" >> /work/chat/gpu-use.md
obs render status=running "resources=gpu:$FIT_INDEX,lease:$owner,path:$q" 'log=Original E2 mel features, actual original native F0/HiFT and native causal context layer. Exact PCM and pitch preflight precede candidates.'
spk=/eval/fine-tuning-suite/sophon-voice/receipts/expressive-controls.Ikt529/whole-delivery-fit/matched-esd-four-affects.w3pL6w/esd-effort-source-expansion.YZpD4Q/codec-alignment.8aQqVU/contextual-affect-dynamics.IUK3Lx/speaker-identity-supervision.kT1w0s
ecapa=/eval/speech-to-speech/cache/huggingface/hub/models--speechbrain--spkrec-ecapa-voxceleb/snapshots/0f99f2d0ebe89ac095bcc5903c4dd8f72b367286
export PYTHONPATH="$spk/current-library:$spk/dependencies:$PWD:$exp:/eval/fine-tuning-suite/sophon-omni-native/dependencies/native-runtime:/eval/fine-tuning-suite/sophon-voice/receipts/native-voice-grain.sxl5Bi/metrics-deps" OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 FTS_NO_AUTO_INSTALL=1
native=/eval/speech-to-speech/environments/sophon-32b-e2e/.venv/bin/python
pin=$(sha256sum "$q/registration.json"|cut -d' ' -f1)
touch "$q/render.log"
docker gpu run --owner "$owner" --gpu "$FIT_UUID" --vram-mib "$FIT_MIB" --ttl 120 --expected-duration 420 --ready-timeout 240 --ready-command "test -s $q/ready.json" --justification 'Native HiFT-only qualification of learned causal acoustic correction against exact approved waveform and F0' -- \
    /bin/bash -c 'printf "%s\n" "$$" > "$1";shift;exec "$@"' _ "$q/worker.pid" \
    "$native" -u -c 'import runpy,sys;sys.path.append(sys.argv.pop(1));sys.argv.pop(0);runpy.run_path(sys.argv[0],run_name="__main__")' \
    "$PWD/.venv-test/lib/python3.12/site-packages" "$exp/qualify_native_hift_context_correction.py" capture --out "$q" --upstream "$PWD/runs/sophon-omni-native/intake/sophon" \
    --plan-sha256 "$pin" --gpu "$FIT_UUID" --memory-mib "$((FIT_MIB-500))" > "$q/render.log" 2>&1 &
worker=$!;ready=0
while kill -0 "$worker" 2>/dev/null;do
    if [[ $ready == 0 && -s "$q/ready.json" ]];then ready=1;printf '\n- %s: native context qualification ready GPU%s with exact original PCM and zero-start/F0 preflight.\n' "$(date '+%H:%M %Z')" "$FIT_INDEX" >> /work/chat/gpu-use.md;fi
    n=$(awk -F'[ /]' '/^render /{v=$2}END{print v+0}' "$q/render.log");obs render "done=$n";sleep 5
done
code=0;wait "$worker" || code=$?
if [[ -s "$q/worker.pid" ]];then python3 -m training_suite.observatory.release_gpu_scope --owner "$owner" --gpu "$FIT_UUID" --worker-pid "$(cat "$q/worker.pid")" --out "$q/released.json" > "$q/release.log" 2>&1;fi
printf '\n- %s: native context qualification GPU render exit %s; verified broker release.\n' "$(date '+%H:%M %Z')" "$code" >> /work/chat/gpu-use.md
((code==0))
sha256sum "$q/"{registration.json,inputs.sha256,capture.json,released.json} > "$q/render-evidence.sha256"
obs render status=done "done=$total" "total=$total" 'log=Complete actual native candidate PCM and exact per-case original approved replay/pitch. GPU scope released.'
part=validate
/bin/bash "$exp/run_native_hift_context_score.sh" "$q" "$teacher" "$stage" "$prefix"
