#!/usr/bin/env bash
# Scoped shared native hidden fitting with protected original-code epoch acceptance.
set -Eeuo pipefail
umask 077
cd /work/fine_tuning_suite
q=$1
fractional=$2
exp="$PWD/experiments/sophon-voice"
owner=phosphor-voice-protected-hidden-native-duration
stage=parity-protected-hidden-native-duration
obs(){ python3 -m training_suite.observatory push "$owner" curriculum=phosphor-voice stage="$stage" kind=train "$@" >/dev/null 2>&1 || true; }
trap 'obs status=failed "log=Protected native hidden fit stopped at line $LINENO; preserve actual original inputs and checkpoint history."' ERR
sha256sum --strict --status -c "$q/inputs.sha256"
mapfile -t panels < "$q/feedback.paths"
[[ ${#panels[@]} -gt 0 ]]
count=0;args=()
for panel in "${panels[@]}";do
    sha256sum --strict --status -c "$panel/evidence.sha256"
    source=$(cat "$panel/source.path")
    count=$((count+$(jq '.registered' "$panel/feedback.json")))
    args+=(--feedback "$panel/feedback.json" --feedback-sha256 "$(sha256sum "$panel/feedback.json"|cut -d' ' -f1)" --capture "$source/capture/summary.json")
done
epochs=20;updates=$((epochs*count))
while systemctl --user is-active --quiet phosphor-voice-native-fractional-acoustic-timing.service && [[ ! -s "$fractional/released.json" ]];do
    obs status=waiting done=0 "total=$updates" "resources=path:$q" 'log=All original 19 admitted native timing trajectories registered; wait for earlier phase/routing acoustic comparisons to release GPU1.';sleep 20
done
while ! place=$(python3 -m training_suite.observatory fit --want 11000 --floor 9000 --gpus 1 --shell);do
    obs status=waiting done=0 "total=$updates" 'log=Wait for exact GPU1 shared lease; deployed voice and peer scopes stay active.';sleep 20
done
eval "$place"
docker gpu discover > "$q/broker-before.json"
printf '\n## %s · Protected native hidden and duration fitting\n\n- Requesting %s MiB GPU%s for %s admitted actual timing/codec trajectories, %s planned fitting exposures plus complete original-history checks each epoch. Estimated 10–20 minutes.\n' "$(date '+%F %R %Z')" "$FIT_MIB" "$FIT_INDEX" "$count" "$updates" >> /work/chat/gpu-use.md
obs status=running done=0 "total=$updates" "resources=gpu:$FIT_INDEX,lease:$owner,path:$q" 'log=Actual shared hidden/advance fit through frozen native acoustic heads. Project conflicting original-history gradient and reject entire epochs with any lost original protected code or neutral regression.'
native=/eval/speech-to-speech/environments/sophon-32b-e2e/.venv/bin/python
export PYTHONPATH="$PWD:$exp:/eval/fine-tuning-suite/sophon-voice/receipts/native-voice-grain.sxl5Bi/metrics-deps" OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 FTS_NO_AUTO_INSTALL=1
probe=$(cat "$q/speaker-probe.path")
first=${panels[0]};model=$(cat "$first/model.path")
touch "$q/fit.log"
docker gpu run --owner "$owner" --gpu "$FIT_UUID" --vram-mib "$FIT_MIB" --ttl 120 --expected-duration 1200 --ready-timeout 300 --ready-command "test -s $q/fit/ready.json" --justification 'Actual shared native hidden training, guarded original codec retention on all admitted fitting trajectories' -- \
    /bin/bash -c 'printf "%s\n" "$$" > "$1";shift;exec "$@"' _ "$q/worker.pid" \
    "$native" -u -c 'import runpy,sys;sys.path.append(sys.argv.pop(1));sys.argv.pop(0);runpy.run_path(sys.argv[0],run_name="__main__")' \
    "$PWD/.venv-test/lib/python3.12/site-packages" "$exp/fit_protected_hidden_native_duration.py" "${args[@]}" \
    --profile "$first/profile.json" --audit "$first/model-audit.json" --model "$model" --upstream "$PWD/runs/sophon-omni-native/intake/sophon" \
    --speaker-probe "$probe" --speaker-probe-sha256 "$(sha256sum "$probe"|cut -d' ' -f1)" --out "$q/fit" --epochs "$epochs" --gpu "$FIT_UUID" --memory-mib "$((FIT_MIB-500))" > "$q/fit.log" 2>&1 &
worker=$!;ready=0
while kill -0 "$worker" 2>/dev/null;do
    if [[ $ready == 0 && -s "$q/fit/ready.json" ]];then ready=1;printf '\n- %s: guarded native hidden optimizer ready GPU%s.\n' "$(date '+%H:%M %Z')" "$FIT_INDEX" >> /work/chat/gpu-use.md;fi
    n=$(awk -F'[ /]' '/^update /{v=$2}END{print v+0}' "$q/fit.log");obs "done=$n" "log=$(tail -n1 "$q/fit.log")";sleep 5
done
code=0;wait "$worker" || code=$?
if [[ -s "$q/worker.pid" ]];then python3 -m training_suite.observatory.release_gpu_scope --owner "$owner" --gpu "$FIT_UUID" --worker-pid "$(cat "$q/worker.pid")" --out "$q/released.json" > "$q/release.log" 2>&1;fi
printf '\n- %s: guarded native hidden training exit %s; verified broker release.\n' "$(date '+%H:%M %Z')" "$code" >> /work/chat/gpu-use.md
((code==0))
sha256sum "$q/inputs.sha256" "$q/fit/"{fit.json,protected-hidden-readout.safetensors} "$q/released.json" > "$q/evidence.sha256"
if jq -e '(.accepted_updates>0) and ([.after[].rehearsal_protected_lost]|add)==0 and (([.after[].directed_code_exact]|add) > ([.before[].directed_code_exact]|add))' "$q/fit/fit.json" >/dev/null;then
    obs status=done "done=$updates" "total=$updates" "log=$(tail -n1 "$q/fit.log"); independent native free generation and voice gates still required."
else
    obs status=failed "done=$updates" "total=$updates" "log=$(tail -n1 "$q/fit.log"); original code protection or directed component improvement gate not satisfied."
fi
