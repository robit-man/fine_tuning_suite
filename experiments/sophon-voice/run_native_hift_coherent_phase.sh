#!/usr/bin/env bash
# Shared native vocoder spectral projection fit with actual approved waveform guards.
set -Eeuo pipefail
umask 077
cd /work/fine_tuning_suite
q=$1;prior=$2;audit=$3;probe=$4
exp="$PWD/experiments/sophon-voice"
owner=phosphor-voice-native-hift-coherent-phase
stage=parity-native-hift-coherent-phase
obs(){ local name=$1;shift;python3 -m training_suite.observatory push "$owner-$name" curriculum=phosphor-voice stage="$stage" "$@" >/dev/null 2>&1 || true; }
trap 'obs fit status=failed "log=Native HiFT coherent phase optimizer stopped line $LINENO; preserve actual source, epoch and release evidence."' ERR
sha256sum --strict --status -c "$q/inputs.sha256"
n=$(jq '.groups|length' "$q/registration.json");samples=$(jq '.rows|length' "$q/registration.json");epochs=5;total=$((n*epochs));validation=$(((epochs+2)*samples))
while ! place=$(python3 -m training_suite.observatory fit --want 15000 --floor 12000 --gpus 1 --shell);do
    obs fit kind=train status=waiting done=0 "total=$total" "resources=path:$q" 'log=Await shared GPU1 native HiFT fitting budget while peer and live speech scopes remain fixed.';sleep 20
done
eval "$place"
docker gpu discover > "$q/broker-before.json"
printf '\n## %s · Shared native HiFT spectral projection training\n\n- Requesting %s MiB GPU%s for %s actual optimizer groups, %s exact approved fitting-source waveforms, %s measured original-history evaluations. Expected 15–25 minutes.\n' "$(date '+%F %R %Z')" "$FIT_MIB" "$FIT_INDEX" "$total" "$samples" "$validation" >> /work/chat/gpu-use.md
obs fit kind=train status=running done=0 "total=$total" "resources=gpu:$FIT_INDEX,lease:$owner,path:$q" 'log=Shared original HiFT final convolution parameters; original E2 mel and native excitation clock fixed. Coherent target and original voice, phones, speech-band spectrum and level guard; reject original identity/phase regressions each epoch.'
obs prepare kind=eval status=running done=0 "total=$samples" "resources=gpu:$FIT_INDEX,lease:$owner,path:$q" 'log=Regenerate all76 original approved PCM and verify exact cached native mel/RNG boundary.'
source=$(cat "$prior/source.path")
spk=/eval/fine-tuning-suite/sophon-voice/receipts/expressive-controls.Ikt529/whole-delivery-fit/matched-esd-four-affects.w3pL6w/esd-effort-source-expansion.YZpD4Q/codec-alignment.8aQqVU/contextual-affect-dynamics.IUK3Lx/speaker-identity-supervision.kT1w0s
ecapa=/eval/speech-to-speech/cache/huggingface/hub/models--speechbrain--spkrec-ecapa-voxceleb/snapshots/0f99f2d0ebe89ac095bcc5903c4dd8f72b367286
phones=/eval/fine-tuning-suite/sophon-voice/receipts/expressive-controls.Ikt529/whole-delivery-fit/native-pause-support.Lka8p8/phonetic-protection.09nfT9/phone-model.json
export PYTHONPATH="$spk/current-library:$spk/dependencies:$PWD:$exp:/eval/fine-tuning-suite/sophon-omni-native/dependencies/native-runtime:/eval/fine-tuning-suite/sophon-voice/receipts/native-voice-grain.sxl5Bi/metrics-deps" OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 FTS_NO_AUTO_INSTALL=1
native=/eval/speech-to-speech/environments/sophon-32b-e2e/.venv/bin/python
touch "$q/fit.log"
docker gpu run --owner "$owner" --gpu "$FIT_UUID" --vram-mib "$FIT_MIB" --ttl 120 --expected-duration 1500 --ready-timeout 300 --ready-command "test -s $q/ready.json" --justification 'Shared native HiFT spectral output training on actual measured common phase residual with strict approved voice protection' -- \
    /bin/bash -c 'printf "%s\n" "$$" > "$1";shift;exec "$@"' _ "$q/worker.pid" \
    "$native" -u -c 'import runpy,sys;sys.path.append(sys.argv.pop(1));sys.argv.pop(0);runpy.run_path(sys.argv[0],run_name="__main__")' \
    "$PWD/.venv-test/lib/python3.12/site-packages" "$exp/fit_native_hift_coherent_phase.py" --source-fit "$prior" --coherent-audit "$audit/audit.json" --coherent-audit-sha256 "$(sha256sum "$audit/audit.json"|cut -d' ' -f1)" --gradient-probe "$probe" \
    --targets "$source/targets/summary.json" --out "$q" --plan-sha256 "$(sha256sum "$q/registration.json"|cut -d' ' -f1)" --gpu "$FIT_UUID" --memory-mib "$((FIT_MIB-500))" --epochs "$epochs" \
    --model "$(cat "$prior/model.path")" --audit "$prior/model-audit.json" --upstream "$PWD/runs/sophon-omni-native/intake/sophon" --speaker-teacher "$ecapa" --speaker-manifest "$spk/teacher.json" --phones "$phones" > "$q/fit.log" 2>&1 &
worker=$!;ready=0;prepared=0
while kill -0 "$worker" 2>/dev/null;do
    if [[ $ready == 0 && -s "$q/ready.json" ]];then ready=1;printf '\n- %s: native HiFT training and original teachers ready GPU%s.\n' "$(date '+%H:%M %Z')" "$FIT_INDEX" >> /work/chat/gpu-use.md;fi
    p=$(awk -F'[ /]' '/^prepare /{v=$2}END{print v+0}' "$q/fit.log");u=$(awk -F'[ /]' '/^group /{v=$2}END{print v+0}' "$q/fit.log");v=$(grep -c '^validate ' "$q/fit.log" || true)
    if ((p==samples));then if [[ $prepared == 0 ]];then obs prepare status=done "done=$samples" "total=$samples" 'log=All actual original approved PCM and cached native mel/source replay exact.';prepared=1;fi;else obs prepare "done=$p";fi
    obs fit "done=$u" "log=$(tail -n1 "$q/fit.log")"
    if ((v>0));then obs validation kind=eval status=running "done=$v" "total=$validation" "log=$(rg '^validate ' "$q/fit.log"|tail -1)";fi
    sleep 5
done
code=0;wait "$worker" || code=$?
if [[ -s "$q/worker.pid" ]];then python3 -m training_suite.observatory.release_gpu_scope --owner "$owner" --gpu "$FIT_UUID" --worker-pid "$(cat "$q/worker.pid")" --out "$q/released.json" > "$q/release.log" 2>&1;fi
printf '\n- %s: shared native HiFT optimizer exit %s; verified broker release.\n' "$(date '+%H:%M %Z')" "$code" >> /work/chat/gpu-use.md
((code==0))
sha256sum "$q/"{inputs.sha256,registration.json,fit.json,hift-output.safetensors,released.json} "$q/epochs/"*.json > "$q/evidence.sha256"
obs fit status=done "done=$total" "total=$total" 'log=All planned actual optimizer exposures completed with accepted and rejected epochs retained.'
if jq -e '.fitting_gates|all(.[];.)' "$q/fit.json" >/dev/null;then
    obs validation status=done "done=$validation" "total=$validation" "log=$(tail -n1 "$q/fit.log"); independent held native PCM and speaker/word gates remain required."
else
    obs validation status=failed "done=$validation" "total=$validation" "log=$(tail -n1 "$q/fit.log"); original speaker or phase improvement prerequisite failed."
fi
