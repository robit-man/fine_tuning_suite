#!/usr/bin/env bash
# Matched actual approved E2 fitting with pooled coherent phase target.
set -Eeuo pipefail
umask 077
cd /work/fine_tuning_suite
q=$1;prior=$2;audit=$3;protected=$4
exp="$PWD/experiments/sophon-voice"
owner=phosphor-voice-native-e2-coherent-phase
stage=parity-native-e2-coherent-phase-fit
part=fit
obs(){ local name=$1;shift;python3 -m training_suite.observatory push "$owner-$name" curriculum=phosphor-voice stage="$stage" kind=train "$@" >/dev/null 2>&1 || true; }
trap 'obs "$part" status=failed "log=Coherent native E2 fit stopped at line $LINENO; preserve actual source and candidate evidence."' ERR
sha256sum --strict --status -c "$q/inputs.sha256"
n=$(jq '.groups|length' "$q/registration.json");samples=$(jq '.rows|length' "$q/registration.json")
while systemctl --user is-active --quiet phosphor-voice-protected-hidden-native-duration.service && [[ ! -s "$protected/released.json" ]];do
    obs fit status=waiting done=0 "total=$n" "resources=path:$q" 'log=Exact original measured common phase target registered; wait for earlier protected native fitting scope.';sleep 20
done
while ! place=$(python3 -m training_suite.observatory fit --want 15000 --floor 12000 --gpus 1 --shell);do
    obs fit status=waiting done=0 "total=$n" 'log=Wait for scoped native E2 budget while preserving live voice and peer leases.';sleep 20
done
eval "$place"
docker gpu discover > "$q/broker-before.json"
printf '\n## %s · Native coherent packet phase fit\n\n- Requesting %s MiB GPU%s for %s actual matched fitting groups, %s approved PCM source/rehearsal controls. Direct measured population phase residual with protected approved voice and phones. Expected 15–25 minutes.\n' "$(date '+%F %R %Z')" "$FIT_MIB" "$FIT_INDEX" "$n" "$samples" >> /work/chat/gpu-use.md
obs fit status=running done=0 "total=$n" "resources=gpu:$FIT_INDEX,lease:$owner,path:$q" 'log=Actual matched coherent residual objective and original native guard, zero-initialized candidate based on approved weights.'
obs prepare status=running done=0 "total=$samples" "resources=gpu:$FIT_INDEX,lease:$owner,path:$q" 'log=Verify exact regeneration of all prior actual approved PCM and measure original stock speaker and phone anchors.'
source=$(cat "$prior/source.path")
spk=/eval/fine-tuning-suite/sophon-voice/receipts/expressive-controls.Ikt529/whole-delivery-fit/matched-esd-four-affects.w3pL6w/esd-effort-source-expansion.YZpD4Q/codec-alignment.8aQqVU/contextual-affect-dynamics.IUK3Lx/speaker-identity-supervision.kT1w0s
ecapa=/eval/speech-to-speech/cache/huggingface/hub/models--speechbrain--spkrec-ecapa-voxceleb/snapshots/0f99f2d0ebe89ac095bcc5903c4dd8f72b367286
phones=/eval/fine-tuning-suite/sophon-voice/receipts/expressive-controls.Ikt529/whole-delivery-fit/native-pause-support.Lka8p8/phonetic-protection.09nfT9/phone-model.json
export PYTHONPATH="$spk/current-library:$spk/dependencies:$PWD:$exp:/eval/fine-tuning-suite/sophon-omni-native/dependencies/native-runtime:/eval/fine-tuning-suite/sophon-voice/receipts/native-voice-grain.sxl5Bi/metrics-deps" OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 FTS_NO_AUTO_INSTALL=1
native=/eval/speech-to-speech/environments/sophon-32b-e2e/.venv/bin/python
touch "$q/fit.log"
docker gpu run --owner "$owner" --gpu "$FIT_UUID" --vram-mib "$FIT_MIB" --ttl 120 --expected-duration 1500 --ready-timeout 300 --ready-command "test -s $q/ready.json" --justification 'Learn pooled systematic native packet phase residual from real same-voice PCM with original approved speech guard' -- \
    /bin/bash -c 'printf "%s\n" "$$" > "$1";shift;exec "$@"' _ "$q/worker.pid" \
    "$native" -u -c 'import runpy,sys;sys.path.append(sys.argv.pop(1));sys.argv.pop(0);runpy.run_path(sys.argv[0],run_name="__main__")' \
    "$PWD/.venv-test/lib/python3.12/site-packages" "$exp/fit_native_e2_coherent_phase.py" --source-fit "$prior" --coherent-audit "$audit/audit.json" --coherent-audit-sha256 "$(sha256sum "$audit/audit.json"|cut -d' ' -f1)" \
    --targets "$source/targets/summary.json" --out "$q" --plan-sha256 "$(sha256sum "$q/registration.json"|cut -d' ' -f1)" --gpu "$FIT_UUID" --memory-mib "$((FIT_MIB-500))" \
    --model "$(cat "$q/model.path")" --audit "$q/model-audit.json" --upstream "$PWD/runs/sophon-omni-native/intake/sophon" --speaker-teacher "$ecapa" --speaker-manifest "$spk/teacher.json" --phones "$phones" > "$q/fit.log" 2>&1 &
worker=$!;ready=0;prepared=0
while kill -0 "$worker" 2>/dev/null;do
    if [[ $ready == 0 && -s "$q/ready.json" ]];then ready=1;printf '\n- %s: coherent phase model and original anchors ready GPU%s.\n' "$(date '+%H:%M %Z')" "$FIT_INDEX" >> /work/chat/gpu-use.md;fi
    p=$(awk -F'[ /]' '/^prepare /{v=$2}END{print v+0}' "$q/fit.log");u=$(awk -F'[ /]' '/^group /{v=$2}END{print v+0}' "$q/fit.log");v=$(awk -F'[ /]' '/^evaluate /{v=$2}END{print v+0}' "$q/fit.log")
    if ((p==samples));then if [[ $prepared == 0 ]];then obs prepare status=done "done=$samples" "total=$samples" 'log=All original approved PCM reproduced exactly.';prepared=1;fi;else obs prepare "done=$p";fi
    obs fit "done=$u" "log=$(tail -n1 "$q/fit.log")"
    if ((v>0));then obs validation status=running "done=$v" "total=$samples" 'log=Actual complete fitting PCM and paired voice/phonetic/coherent phase measurements.';fi
    sleep 5
done
code=0;wait "$worker" || code=$?
if [[ -s "$q/worker.pid" ]];then python3 -m training_suite.observatory.release_gpu_scope --owner "$owner" --gpu "$FIT_UUID" --worker-pid "$(cat "$q/worker.pid")" --out "$q/released.json" > "$q/release.log" 2>&1;fi
printf '\n- %s: coherent native phase fit exit %s; verified broker release.\n' "$(date '+%H:%M %Z')" "$code" >> /work/chat/gpu-use.md
((code==0))
sha256sum "$q/"{fit.json,phase-retention.safetensors,zero-check.json,registration.json,inputs.sha256,released.json} > "$q/evidence.sha256"
obs fit status=done "done=$n" "total=$n" 'log=Complete matched actual optimizer and frozen candidate.'
if jq -e '.fitting_gates|all(.[];.)' "$q/fit.json" >/dev/null;then
    obs validation status=done "done=$samples" "total=$samples" "log=$(tail -n1 "$q/fit.log"); independent fixed held PCM and original speaker/word gates still required."
else
    obs validation status=failed "done=$samples" "total=$samples" "log=$(tail -n1 "$q/fit.log"); complete fitting evidence failed one or more acoustic guards."
fi
