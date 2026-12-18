#!/usr/bin/env bash
# Evaluate the frozen native history plan after the complete paired optimizer.
set -Eeuo pipefail
umask 077
cd /work/fine_tuning_suite
q=$1;fit=$2;parent=$3
exp="$PWD/experiments/phosphor-prism"
stage=parity-ornith-history-frozen;owner=phosphor-voice-ornith-history-frozen-generation
obs(){ python3 -m training_suite.observatory push "$owner" curriculum=phosphor-voice stage="$stage" kind=eval "$@" >/dev/null 2>&1 || true; }
trap 'obs status=failed "resources=path:$q" "log=Frozen native history generation stopped at line $LINENO; all independent case receipts retained."' ERR
sha256sum --strict --status -c "$q/inputs.sha256"
total=$(jq '.logical_generations' "$q/registration.json");reused=$(jq '.exact_reused_generations' "$q/registration.json")
obs status=waiting "done=$reused" "total=$total" "resources=path:$q" 'log=Await completed paired native history optimizer and parent frozen records; exact earlier generations reserved for reuse.'
while [[ ! -s "$fit/fit-evidence.sha256" ]];do
    state=$(systemctl --user show phosphor-voice-ornith-paired-history.service -p ActiveState --value 2>/dev/null || true)
    case "$state" in inactive|failed) test -s "$fit/fit-evidence.sha256";;esac
    sleep 30
done
sha256sum --strict --status -c "$q/inputs.sha256" "$fit/fit-evidence.sha256"
until docker gpu discover > "$q/broker-before.json" && place=$(python3 -m training_suite.observatory fit --want 22500 --floor 21000 --gpus 2 --shell);do
    obs status=waiting 'log=Await full-resident native Ornith frozen generation scope without evicting peer inference.';sleep 20
done
eval "$place"
printf '\n## %s · Frozen native Ornith paired histories\n\n- Requesting %s MiB GPU%s for%s new actual frozen history/ordinary/action generations, with%s exact original records reused. Provisional 2–3h from prior generation, measure actual pace. All other peer and live scopes retained.\n' "$(date '+%F %R %Z')" "$FIT_MIB" "$FIT_INDEX" "$((total-reused))" "$reused" >> /work/chat/gpu-use.md
obs status=running "resources=gpu:$FIT_INDEX,lease:$owner,path:$q" 'log=Generate frozen canonical, preceding and current actual native adapters on all226 held contexts,36 paired histories in both tool contexts, and original action targets.'
export PYTHONPATH="$PWD:$exp:/eval/fine-tuning-suite/phosphor-prism/receipts/ornith-fresh-receipt-fit-retry.FN844a/fit-deps" PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=1
touch "$q/generate.log"
docker gpu run --owner "$owner" --gpu "$FIT_UUID" --vram-mib "$FIT_MIB" --ttl 120 --expected-duration 10800 --ready-timeout 300 --ready-command "test -f $q/resident" --justification 'Actual full-resident native history preference generation and original action retention qualification' -- \
    /bin/bash -c 'printf "%s\n" "$$" > "$1";shift;exec "$@"' _ "$q/worker.pid" \
    .venv-bridge/bin/python -u "$exp/evaluate_ornith_history_continuation.py" generate --plan "$fit/plan" --fit "$fit" --parent "$parent" --out "$q" \
    --registration-sha256 "$(sha256sum "$q/registration.json"|cut -d' ' -f1)" --snapshot "$(cat "$fit/snapshot.path")" --catalog "$(cat "$q/catalog.path")" \
    --harness "$(cat "$q/harness.path")" --harness-deps "$(cat "$q/harness-deps.path")" --allocator-mib "$((FIT_MIB-500))" > "$q/generate.log" 2>&1 &
worker=$!;ready=0
while kill -0 "$worker" 2>/dev/null;do
    if [[ $ready == 0 && -f "$q/resident" ]];then ready=1;printf '\n- %s: native history frozen generation ready GPU%s.\n' "$(date '+%H:%M %Z')" "$FIT_INDEX" >> /work/chat/gpu-use.md;fi
    count=$(awk '/^(reference-new|parent-new|candidate) complete |^action candidate complete /{v++}END{print v+0}' "$q/generate.log")
    obs "done=$((reused+count))";sleep 10
done
code=0;wait "$worker" || code=$?
if [[ -s "$q/worker.pid" ]];then python3 -m training_suite.observatory.release_gpu_scope --owner "$owner" --gpu "$FIT_UUID" --worker-pid "$(cat "$q/worker.pid")" --out "$q/released.json" > "$q/release.log" 2>&1;fi
printf '\n- %s: frozen native paired history generation exit %s; verified broker GPU release.\n' "$(date '+%H:%M %Z')" "$code" >> /work/chat/gpu-use.md
((code==0))
sha256sum "$q/"{inputs.sha256,registration.json,recipe.json,summary.json,affect-reference.json,affect-parent.json,affect-candidate.json,actions-reference.json,actions-parent.json,actions-candidate.json,released.json} > "$q/evidence.sha256"
if jq -e '.gates|all(.[])' "$q/summary.json" >/dev/null;then obs status=done "done=$total" "total=$total" 'log=All native typed independent history/ordinary and original action gates pass. Emitted speech and deployed voice qualification remain.'
else obs status=failed "done=$total" "total=$total" 'log=Complete native history frozen comparison. One or more strict contextual/action gates missed; preserve all generations.';fi
