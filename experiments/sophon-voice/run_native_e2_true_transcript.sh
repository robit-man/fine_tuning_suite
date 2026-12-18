#!/usr/bin/env bash
# Actual native E2 transcript correction experiment after frozen HiFT render releases.
set -Eeuo pipefail
umask 077
cd /work/fine_tuning_suite
q=$1
prior=$2
teacher=$3
held=$4
exp="$PWD/experiments/sophon-voice"
owner=phosphor-voice-native-e2-true-transcript
stage=parity-native-e2-true-transcript
part=fit
obs(){ local name=$1; shift; python3 -m training_suite.observatory push "$owner-$name" curriculum=phosphor-voice stage="$stage" kind=train "$@" >/dev/null 2>&1 || true; }
trap 'obs "$part" status=failed "resources=path:$q" "log=Native true-transcript fit stopped at line $LINENO; preserve actual fitting evidence."' ERR
sha256sum --strict --status -c "$q/inputs.sha256"
n=$(jq '.groups|length' "$q/registration.json")
samples=$(jq '.rows|length' "$q/registration.json")
epochs=3
total=$((n*epochs))
validations=$((samples*(epochs+2)))
obs fit status=waiting done=0 "total=$total" "resources=path:$q" 'log=Verified original fitting transcript admission. Wait for the already queued frozen HiFT GPU1 renderer to release its broker scope.'
while [[ ! -s "$held/released.json" ]]; do
    if state=$(systemctl --user show phosphor-voice-native-hift-coherent-phase-qualification.service --property=ActiveState --value 2>/dev/null); then
        case "$state" in inactive|failed) break;; esac
    fi
    sleep 10
done
until docker gpu discover > "$q/broker-before.json" && place=$(python3 -m training_suite.observatory fit --want 16000 --floor 14000 --gpus 1 --shell); do
    obs fit status=waiting 'log=Wait for broker compatible native E2 plus frozen recognizer GPU1 memory; retain live service and peer leases.'
    sleep 20
done
eval "$place"
printf '\n## %s · Native E2 true fitting transcript correction\n\n- Requesting %s MiB GPU%s for %s actual optimizer groups, %s original approved fitting waveforms, independent training-only HuBERT. Expected 20–30 minutes. Live services and peer fixed scopes retained.\n' "$(date '+%F %R %Z')" "$FIT_MIB" "$FIT_INDEX" "$total" "$samples" >> /work/chat/gpu-use.md
obs fit status=running "resources=gpu:$FIT_INDEX,lease:$owner,path:$q" 'log=Native E2 shared actual transcript gradients, protected original voice and waveform continuity; each fitting epoch validates all source and rehearsal cases.'
obs prepare status=running done=0 "total=$samples" "resources=gpu:$FIT_INDEX,lease:$owner,path:$q" 'log=Reproduce all actual approved PCM before shared fitting and load frozen distinct HuBERT teacher.'
source=$(cat "$prior/source.path")
spk=/eval/fine-tuning-suite/sophon-voice/receipts/expressive-controls.Ikt529/whole-delivery-fit/matched-esd-four-affects.w3pL6w/esd-effort-source-expansion.YZpD4Q/codec-alignment.8aQqVU/contextual-affect-dynamics.IUK3Lx/speaker-identity-supervision.kT1w0s
ecapa=/eval/speech-to-speech/cache/huggingface/hub/models--speechbrain--spkrec-ecapa-voxceleb/snapshots/0f99f2d0ebe89ac095bcc5903c4dd8f72b367286
phones=/eval/fine-tuning-suite/sophon-voice/receipts/expressive-controls.Ikt529/whole-delivery-fit/native-pause-support.Lka8p8/phonetic-protection.09nfT9/phone-model.json
export PYTHONPATH="$spk/current-library:$spk/dependencies:$PWD:$exp:/eval/fine-tuning-suite/sophon-omni-native/dependencies/native-runtime:/eval/fine-tuning-suite/sophon-voice/receipts/native-voice-grain.sxl5Bi/metrics-deps" OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 FTS_NO_AUTO_INSTALL=1
native=/eval/speech-to-speech/environments/sophon-32b-e2e/.venv/bin/python
touch "$q/fit.log"
docker gpu run --owner "$owner" --gpu "$FIT_UUID" --vram-mib "$FIT_MIB" --ttl 120 --expected-duration 1800 --ready-timeout 300 --ready-command "test -s $q/ready.json" --justification 'Actual native E2 true written source transcript correction with independent frozen training teacher and protected approved voice' -- \
    /bin/bash -c 'printf "%s\n" "$$" > "$1";shift;exec "$@"' _ "$q/worker.pid" \
    "$native" -u -c 'import runpy,sys;sys.path.append(sys.argv.pop(1));sys.argv.pop(0);runpy.run_path(sys.argv[0],run_name="__main__")' \
    "$PWD/.venv-test/lib/python3.12/site-packages" "$exp/fit_native_e2_true_transcript.py" --source-fit "$prior" --teacher "$teacher" \
    --targets "$source/targets/summary.json" --out "$q" --plan-sha256 "$(sha256sum "$q/registration.json"|cut -d' ' -f1)" --gpu "$FIT_UUID" --memory-mib "$((FIT_MIB-500))" \
    --model "$(cat "$prior/model.path")" --audit "$prior/model-audit.json" --upstream "$PWD/runs/sophon-omni-native/intake/sophon" --speaker-teacher "$ecapa" --speaker-manifest "$spk/teacher.json" --phones "$phones" --epochs "$epochs" > "$q/fit.log" 2>&1 &
worker=$!;ready=0;prepared=0
while kill -0 "$worker" 2>/dev/null; do
    if [[ $ready == 0 && -s "$q/ready.json" ]]; then
        ready=1
        printf '\n- %s: native E2 and frozen HuBERT fitting models ready GPU%s.\n' "$(date '+%H:%M %Z')" "$FIT_INDEX" >> /work/chat/gpu-use.md
    fi
    p=$(awk -F'[ /]' '/^prepare /{v=$2}END{print v+0}' "$q/fit.log")
    u=$(awk -F'[ /]' '/^group /{v=$2}END{print v+0}' "$q/fit.log")
    v=$(awk '/^validate /{v++}END{print v+0}' "$q/fit.log")
    if ((p==samples)); then
        if [[ $prepared == 0 ]]; then obs prepare status=done "done=$samples" "total=$samples" 'log=All original approved fitting PCM reproduced exactly.';prepared=1;fi
    else obs prepare "done=$p";fi
    obs fit "done=$u" "log=$(tail -n1 "$q/fit.log")"
    if ((v>0)); then obs validation status=running "done=$v" "total=$validations" 'log=Actual fitting source transcript, speaker identity, phase and word-retention measurements at every epoch.';fi
    sleep 5
done
code=0;wait "$worker" || code=$?
if [[ -s "$q/worker.pid" ]]; then python3 -m training_suite.observatory.release_gpu_scope --owner "$owner" --gpu "$FIT_UUID" --worker-pid "$(cat "$q/worker.pid")" --out "$q/released.json" > "$q/release.log" 2>&1;fi
printf '\n- %s: native true-transcript fit exit %s; verified broker release.\n' "$(date '+%H:%M %Z')" "$code" >> /work/chat/gpu-use.md
((code==0))
sha256sum "$q/"{fit.json,transcript-retention.safetensors,zero-check.json,registration.json,inputs.sha256,released.json} "$q/epochs/"*.json > "$q/evidence.sha256"
obs fit status=done "done=$total" "total=$total" 'log=Complete actual matched optimizer exposures, preserve accepted and rejected epochs.'
if jq -e '.fitting_gates|all(.[];.)' "$q/fit.json" >/dev/null; then
    obs validation status=done "done=$validations" "total=$validations" "log=$(tail -n1 "$q/fit.log"); independent fixed held actual waveform gate remains."
else
    obs validation status=failed "done=$validations" "total=$validations" "log=$(tail -n1 "$q/fit.log"); fitting transcript or original acoustic guards were not met."
fi
