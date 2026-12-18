#!/usr/bin/env bash
# Matched local derivative interventions through native E2 and HiFT.
set -Eeuo pipefail
umask 077
cd /work/fine_tuning_suite
q=$1;prior=$2
exp="$PWD/experiments/sophon-voice"
owner=phosphor-voice-native-e2-phase-source-gradient
stage=parity-native-e2-phase-source-gradient
obs(){ python3 -m training_suite.observatory push "$owner-probe" curriculum=phosphor-voice stage="$stage" kind=eval "$@" >/dev/null 2>&1 || true; }
trap 'obs status=failed "log=Actual phase source gradient diagnostic stopped at line $LINENO; preserve original and measured route receipts."' ERR
sha256sum --strict --status -c "$q/inputs.sha256"
n=$(jq '.rows|length' "$q/registration.json");count=$((3*n))
while ! place=$(python3 -m training_suite.observatory fit --want 15000 --floor 12000 --gpus 1 --shell);do
    obs status=waiting done=0 "total=$count" "resources=path:$q" 'log=Await scoped GPU1 diagnostic budget, preserve actual deployed and peer inference.';sleep 20
done
eval "$place"
docker gpu discover > "$q/broker-before.json"
printf '\n## %s · Native decoder/source phase attribution\n\n- Requesting %s MiB GPU%s for %s actual matched provider contexts and %s local waveform updates through fixed pitch, own pitch derivative and native HiFT output. Expected 10–20 minutes; no user-facing runtime change.\n' "$(date '+%F %R %Z')" "$FIT_MIB" "$FIT_INDEX" "$n" "$count" >> /work/chat/gpu-use.md
obs status=running done=0 "total=$count" "resources=gpu:$FIT_INDEX,lease:$owner,path:$q" 'log=Actual fitting-only local gradient interventions on byte-exact approved forward PCM, same optimizer step, original parameters restored for every route.'
source=$(cat "$prior/source.path")
spk=/eval/fine-tuning-suite/sophon-voice/receipts/expressive-controls.Ikt529/whole-delivery-fit/matched-esd-four-affects.w3pL6w/esd-effort-source-expansion.YZpD4Q/codec-alignment.8aQqVU/contextual-affect-dynamics.IUK3Lx/speaker-identity-supervision.kT1w0s
ecapa=/eval/speech-to-speech/cache/huggingface/hub/models--speechbrain--spkrec-ecapa-voxceleb/snapshots/0f99f2d0ebe89ac095bcc5903c4dd8f72b367286
phones=/eval/fine-tuning-suite/sophon-voice/receipts/expressive-controls.Ikt529/whole-delivery-fit/native-pause-support.Lka8p8/phonetic-protection.09nfT9/phone-model.json
export PYTHONPATH="$spk/current-library:$spk/dependencies:$PWD:$exp:/eval/fine-tuning-suite/sophon-omni-native/dependencies/native-runtime:/eval/fine-tuning-suite/sophon-voice/receipts/native-voice-grain.sxl5Bi/metrics-deps" OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 FTS_NO_AUTO_INSTALL=1
native=/eval/speech-to-speech/environments/sophon-32b-e2e/.venv/bin/python
touch "$q/probe.log"
docker gpu run --owner "$owner" --gpu "$FIT_UUID" --vram-mib "$FIT_MIB" --ttl 120 --expected-duration 1200 --ready-timeout 300 --ready-command "test -s $q/ready.json" --justification 'Actual matched local native E2 and HiFT phase gradient attribution on original approved voice and authentic fitting sources' -- \
    /bin/bash -c 'printf "%s\n" "$$" > "$1";shift;exec "$@"' _ "$q/worker.pid" \
    "$native" -u -c 'import runpy,sys;sys.path.append(sys.argv.pop(1));sys.argv.pop(0);runpy.run_path(sys.argv[0],run_name="__main__")' \
    "$PWD/.venv-test/lib/python3.12/site-packages" "$exp/probe_native_e2_phase_source_gradient.py" run --root "$q" --out "$q" --plan-sha256 "$(sha256sum "$q/registration.json"|cut -d' ' -f1)" \
    --targets "$source/targets/summary.json" --model "$(cat "$prior/model.path")" --audit "$prior/model-audit.json" --upstream "$PWD/runs/sophon-omni-native/intake/sophon" --gpu "$FIT_UUID" --memory-mib "$((FIT_MIB-500))" \
    --speaker-teacher "$ecapa" --speaker-manifest "$spk/teacher.json" --phones "$phones" > "$q/probe.log" 2>&1 &
worker=$!;ready=0
while kill -0 "$worker" 2>/dev/null;do
    if [[ $ready == 0 && -s "$q/ready.json" ]];then ready=1;printf '\n- %s: actual native phase source gradient evaluator ready GPU%s.\n' "$(date '+%H:%M %Z')" "$FIT_INDEX" >> /work/chat/gpu-use.md;fi
    done_count=$(grep -c '^route ' "$q/probe.log" || true);obs "done=$done_count" "log=$(tail -n1 "$q/probe.log")";sleep 5
done
code=0;wait "$worker" || code=$?
if [[ -s "$q/worker.pid" ]];then python3 -m training_suite.observatory.release_gpu_scope --owner "$owner" --gpu "$FIT_UUID" --worker-pid "$(cat "$q/worker.pid")" --out "$q/released.json" > "$q/release.log" 2>&1;fi
printf '\n- %s: native phase gradient intervention exit %s; verified broker release.\n' "$(date '+%H:%M %Z')" "$code" >> /work/chat/gpu-use.md
((code==0))
sha256sum "$q/"{inputs.sha256,registration.json,result.json,released.json} > "$q/evidence.sha256"
obs status=done "done=$count" "total=$count" "resources=path:$q" 'log=All57 actual local waveform interventions complete; compare paired phase response, gradient sensitivity and stock voice/phone preservation before choosing next shared model fit.'
