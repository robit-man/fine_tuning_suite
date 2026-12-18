#!/usr/bin/env bash
# Generate three frozen native contextual/action arms after actual continuation fit.
set -Eeuo pipefail
umask 077
cd /work/fine_tuning_suite
q=$1
fit=$2
parent=${3:-}
exp="$PWD/experiments/phosphor-prism"
owner=phosphor-voice-ornith-conversation-continuation-generation
stage=parity-ornith-conversation-continuation
obs(){ python3 -m training_suite.observatory push "$owner" curriculum=phosphor-voice stage="$stage" kind=eval "$@" >/dev/null 2>&1 || true; }
trap 'obs status=failed "resources=path:$q" "log=Frozen native contextual/action continuation evaluation stopped line $LINENO; preserve actual partial generations."' ERR
sha256sum --strict --status -c "$q/inputs.sha256"
parent_plan_pin=$(jq -r '.parent_plan_sha256' "$q/registration.json")
mapfile -t parent_plans < <(awk -v pin="$parent_plan_pin" '$1==pin {print substr($0,length($1)+3)}' "$q/inputs.sha256")
[[ ${#parent_plans[@]} == 1 && "${parent_plans[0]}" == */plan/plan.json ]]
resolved_parent=$(dirname "$(dirname "${parent_plans[0]}")")
if [[ -n "$parent" && "$parent" != "$resolved_parent" ]];then
    obs status=waiting "log=Resolved preceding actual fit from its pinned original plan; supplied parent path was $parent."
fi
parent=$resolved_parent
sha256sum --strict --status -c "$parent/fit-evidence.sha256"
reuse=$(jq '.reused_generations' "$q/registration.json")
total=$(jq '.logical_generations' "$q/registration.json")
fresh=$((total-reuse))
while [[ ! -s "$fit/fit-evidence.sha256" ]]; do
    if state=$(systemctl --user show phosphor-voice-ornith-conversation-continuation-fit.service -p ActiveState --value 2>/dev/null); then
        case "$state" in inactive|failed) test -s "$fit/fit-evidence.sha256";; esac
    fi
    obs status=waiting done=0 "total=$total" "resources=path:$q" "log=Registered three-arm frozen contextual and action validation. $reuse prior exact responses eligible for reuse after completed preceding evaluation; wait for actual continuation optimizer."
    sleep 30
done
sha256sum --strict --status -c "$fit/fit-evidence.sha256"
while ! place=$(python3 -m training_suite.observatory fit --want 23000 --floor 22500 --gpus 2 --shell); do
    obs status=waiting 'log=Actual continuation fit completed; wait for full resident native GPU2 budget with peer inference retained.'
    sleep 20
done
eval "$place"
docker gpu discover > "$q/broker-before.json"
printf '\n## %s · Conversational continuation Ornith frozen generation\n\n- Requesting %s MiB GPU%s for %s new actual native greedy contextual and action generations, %s exact previous frozen responses reused. Expected 60–120 minutes; peer fixed scope retained.\n' "$(date '+%F %R %Z')" "$FIT_MIB" "$FIT_INDEX" "$fresh" "$reuse" >> /work/chat/gpu-use.md
obs status=running "done=$reuse" "total=$total" "resources=gpu:$FIT_INDEX,lease:$owner,path:$q" 'log=Actual original canonical, previous neutral-expanded and newly continued adapters, same frozen context/input IDs. Existing internal paired action/non-action turns also generated and parsed using pinned native harness.'
export PYTHONPATH="$PWD:$exp:/eval/fine-tuning-suite/phosphor-prism/receipts/ornith-fresh-receipt-fit-retry.FN844a/fit-deps" PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=1
touch "$q/generate.log"
docker gpu run --owner "$owner" --gpu "$FIT_UUID" --vram-mib "$FIT_MIB" --ttl 120 --expected-duration 7200 --ready-timeout 300 --ready-command "test -f $q/resident" --justification 'Complete paired deterministic original, preceding and continued native contextual and action qualification with exact inherited response reuse' -- \
    /bin/bash -c 'printf "%s\n" "$$" > "$1";shift;exec "$@"' _ "$q/worker.pid" \
    .venv-bridge/bin/python -u "$exp/evaluate_ornith_conversation_continuation.py" generate --plan "$fit/plan" --fit "$fit" --parent "$parent" --out "$q" \
    --registration-sha256 "$(sha256sum "$q/registration.json"|cut -d' ' -f1)" --snapshot "$(cat "$fit/snapshot.path")" \
    --catalog "$(cat "$q/catalog.path")" --harness "$(cat "$q/harness.path")" --harness-deps "$(cat "$q/harness-deps.path")" --allocator-mib "$((FIT_MIB-500))" > "$q/generate.log" 2>&1 &
worker=$!;ready=0
while kill -0 "$worker" 2>/dev/null; do
    if [[ $ready == 0 && -f "$q/resident" ]]; then ready=1;printf '\n- %s: native conversational continuation evaluator ready GPU%s.\n' "$(date '+%H:%M %Z')" "$FIT_INDEX" >> /work/chat/gpu-use.md;fi
    n=$(grep -Ec '^(reference-new|parent-new|candidate) complete |^action (reference|parent|candidate) complete ' "$q/generate.log" || true)
    obs "done=$((reuse+n))" "log=$reuse exact prior responses, $n/$fresh actual new context/action generations. $(tail -n1 "$q/generate.log")"
    sleep 5
done
code=0;wait "$worker" || code=$?
if [[ -s "$q/worker.pid" ]]; then python3 -m training_suite.observatory.release_gpu_scope --owner "$owner" --gpu "$FIT_UUID" --worker-pid "$(cat "$q/worker.pid")" --out "$q/released.json" > "$q/release.log" 2>&1;fi
printf '\n- %s: conversational continuation native frozen evaluation exit %s; verified scoped release.\n' "$(date '+%H:%M %Z')" "$code" >> /work/chat/gpu-use.md
((code==0))
sha256sum "$q/"{inputs.sha256,registration.json,recipe.json,affect-reference.json,affect-parent.json,affect-candidate.json,actions-reference.json,actions-parent.json,actions-candidate.json,summary.json,released.json} \
    "$q/generations/"*/affect-*.json "$q/actions/"*/*.json > "$q/evidence.sha256"
if jq -e '.gates|all(.[];.)' "$q/summary.json" >/dev/null; then
    obs status=done "done=$total" "total=$total" 'log=All fixed typed contextual and internal native action gates passed; deployed physical speech and autonomy qualification remain.'
else
    obs status=failed "done=$total" "total=$total" 'log=Complete fixed typed contextual and internal native action evaluation; one or more gates missed. Preserve original and preceding comparisons.'
fi
