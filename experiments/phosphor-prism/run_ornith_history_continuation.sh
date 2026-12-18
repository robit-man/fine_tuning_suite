#!/usr/bin/env bash
# Continue the experimental native Ornith adapter after its current frozen evaluation.
set -Eeuo pipefail
umask 077
cd /work/fine_tuning_suite
q=$1;parent=$2;parent_frozen=$3
exp="$PWD/experiments/phosphor-prism"
stage=parity-ornith-paired-history-continuation;prefix=phosphor-voice-ornith-paired-history
part=offload
obs(){ local name=$1;shift;python3 -m training_suite.observatory push "$prefix-$name" curriculum=phosphor-voice stage="$stage" "$@" >/dev/null 2>&1 || true; }
trap 'obs "$part" status=failed "resources=path:$q" "log=Native paired history continuation stopped at line $LINENO; original plan, reference records and optimizer state retained."' ERR
sha256sum --strict --status -c "$q/inputs.sha256"
plan="$q/plan";snapshot=$(cat "$q/snapshot.path");pin=$(sha256sum "$plan/plan.json"|cut -d' ' -f1)
updates=$(jq '.updates|length' "$plan/plan.json");validation=$(jq '.fit_validation|length' "$plan/plan.json")
references=$(jq '.preference_pairs|length*2' "$plan/plan.json")
obs offload kind=eval status=waiting done=0 total=3 "resources=path:$q" 'log=Await the preceding completed native fit and frozen generation before the new full-resident exact placement proof.'
while [[ ! -s "$parent/fit-evidence.sha256" || ! -s "$parent_frozen/evidence.sha256" ]];do
    state=$(systemctl --user show phosphor-voice-ornith-conversation-continuation-generation.service -p ActiveState --value 2>/dev/null || true)
    case "$state" in inactive|failed) test -s "$parent_frozen/evidence.sha256";;esac
    sleep 30
done
sha256sum --strict --status -c "$q/inputs.sha256" "$parent/fit-evidence.sha256" "$parent_frozen/evidence.sha256"
initial="$parent/fit/adapter/adapter_model.safetensors";initial_pin=$(sha256sum "$initial"|cut -d' ' -f1)
export PYTHONPATH="$PWD:$exp:/eval/fine-tuning-suite/phosphor-prism/receipts/ornith-fresh-receipt-fit-retry.FN844a/fit-deps" PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
until docker gpu discover > "$q/probe-broker-before.json" && place=$(python3 -m training_suite.observatory fit --want 22500 --floor 21000 --gpus 2 --shell);do
    obs offload kind=eval status=waiting 'log=Await exact full-resident BF16 comparison scope; existing live and peer allocations retained.';sleep 20
done
eval "$place";owner=$prefix-offload
printf '\n## %s · Native Ornith paired history placement proof\n\n- Requesting %s MiB GPU%s for exact preceding adapter resident/host-frozen proof and longest actual registered chosen or opposite native target. Expected 5–10m. Keep all other peer and live scopes.\n' "$(date '+%F %R %Z')" "$FIT_MIB" "$FIT_INDEX" >> /work/chat/gpu-use.md
obs offload kind=eval status=running done=0 total=3 "resources=gpu:$FIT_INDEX,lease:$owner,path:$q" 'log=Deterministic native full-resident versus20-layer host-frozen exact comparison, including longest chosen/opposite fitting target.'
touch "$q/probe.log"
docker gpu run --owner "$owner" --gpu "$FIT_UUID" --vram-mib "$FIT_MIB" --ttl 120 --expected-duration 600 --ready-timeout 300 --ready-command "test -s $q/probe/ready.json" --justification 'Deterministic exact native Ornith placement qualification of the completed predecessor and paired history plan' -- \
    /bin/bash -c 'printf "%s\n" "$$" > "$1";shift;exec "$@"' _ "$q/probe.pid" \
    .venv-bridge/bin/python -u "$exp/deterministic_ornith_entrypoint.py" "$exp/verify_ornith_continuation_offload.py" --starting-adapter "$initial" --starting-adapter-sha256 "$initial_pin" --plan "$plan" --plan-sha256 "$pin" --snapshot "$snapshot" --out "$q/probe" --memory-mib "$((FIT_MIB-500))" --host-frozen-layers 20 > "$q/probe.log" 2>&1 &
worker=$!;ready=0
while kill -0 "$worker" 2>/dev/null;do
    if [[ $ready == 0 && -s "$q/probe/ready.json" ]];then ready=1;printf '\n- %s: native Ornith paired history placement proof ready GPU%s.\n' "$(date '+%H:%M %Z')" "$FIT_INDEX" >> /work/chat/gpu-use.md;fi
    if rg -q '^\{"exact_logits"' "$q/probe.log";then obs offload done=2;elif rg -q '^full reference ' "$q/probe.log";then obs offload done=1;fi;sleep 5
done
code=0;wait "$worker" || code=$?
if [[ -s "$q/probe.pid" ]];then python3 -m training_suite.observatory.release_gpu_scope --owner "$owner" --gpu "$FIT_UUID" --worker-pid "$(cat "$q/probe.pid")" --out "$q/probe-released.json" > "$q/probe-release.log" 2>&1;fi
printf '\n- %s: native Ornith paired history placement proof exit %s; verified GPU release.\n' "$(date '+%H:%M %Z')" "$code" >> /work/chat/gpu-use.md
((code==0))
decision="$q/probe/decision.json";qualified_initial="$q/probe/initial-adapter.safetensors"
sha256sum "$q/"{inputs.sha256,probe/decision.json,probe/initial-adapter.safetensors,probe-released.json} > "$q/probe-evidence.sha256"
obs offload status=done done=3 total=3 'log=Exact native logits, gradients, loss, generation and actual longest chosen/opposite tokens proven.'
part=fit
minimum=$(jq '.peak_reserved_mib|ceil+1000' "$decision");want=$((minimum>16000 ? minimum : 16000))
until docker gpu discover > "$q/fit-broker-before.json" && place=$(python3 -m training_suite.observatory fit --want "$want" --floor "$minimum" --gpus 2 --shell);do
    obs fit kind=train status=waiting done=0 "total=$updates" 'log=Await measured qualified native host-frozen scope while preserving peer inference.';sleep 20
done
eval "$place";owner=$prefix-fit
printf '\n## %s · Native Ornith paired history training\n\n- Requesting %s MiB GPU%s for %s frozen-parent preference reference scores, %s matched native optimizer groups and %s actual calibration targets twice. Provisional 3–4 hours; refine from live throughput. All peer and live allocations retained.\n' "$(date '+%F %R %Z')" "$FIT_MIB" "$FIT_INDEX" "$references" "$updates" "$validation" >> /work/chat/gpu-use.md
obs reference kind=eval status=running done=0 "total=$references" "resources=gpu:$FIT_INDEX,lease:$owner,path:$q" 'log=Score matched chosen/opposite responses with exact frozen preceding native adapter and original prefixes.'
obs fit kind=train status=running done=0 "total=$updates" unit=updates "resources=gpu:$FIT_INDEX,lease:$owner,path:$q" 'log=Native model startup, frozen-parent reference and initial validation precede actual preference optimizer updates.'
obs validation kind=eval status=waiting done=0 "total=$validation" "resources=path:$q" 'log=Original action/single-turn calibration plus paired history chosen/opposite targets; separate held excluded.'
touch "$q/fit.log"
docker gpu run --owner "$owner" --gpu "$FIT_UUID" --vram-mib "$FIT_MIB" --ttl 120 --expected-duration 14400 --ready-timeout 300 --ready-command "test -s $q/fit/reference-ready.json || test -f $q/fit/resident" --justification 'Native paired history preference and complete original matched action/single-turn rehearsal, exact frozen parent' -- \
    /bin/bash -c 'printf "%s\n" "$$" > "$1";shift;exec "$@"' _ "$q/fit.pid" \
    .venv-bridge/bin/python -u "$exp/deterministic_ornith_entrypoint.py" "$exp/fit_ornith_history_continuation.py" --plan "$plan" --plan-sha256 "$pin" --snapshot "$snapshot" --out "$q/fit" \
    --allocator-mib "$((FIT_MIB-500))" --host-frozen-layers 20 --offload-decision "$decision" --offload-decision-sha256 "$(sha256sum "$decision"|cut -d' ' -f1)" \
    --initial-adapter "$qualified_initial" --initial-adapter-sha256 "$initial_pin" --learning-rate .0001 > "$q/fit.log" 2>&1 &
worker=$!;ready=0;attached=0
while kill -0 "$worker" 2>/dev/null;do
    if [[ $ready == 0 && -s "$q/fit/reference-ready.json" ]];then ready=1;printf '\n- %s: native paired history frozen-parent reference resident GPU%s.\n' "$(date '+%H:%M %Z')" "$FIT_INDEX" >> /work/chat/gpu-use.md;fi
    process="fit_ornith_history_continuation.py.*--out $q/fit"
    if [[ $attached == 0 && -s "$q/fit.pid" ]] && ps -p "$(cat "$q/fit.pid")" -o args= | rg -q "$process";then
        spec=$(jq -nc --arg name "$prefix-fit" --arg path "$q/fit.log" --arg process "$process" --arg stage "$stage" --argjson total "$updates" '{id:$name,workflow:$name,type:"jsonl",path:$path,require:"update",process:$process,total:$total,curriculum:"phosphor-voice",stage:$stage,kind:"train",unit:"updates",complete_on_total:false}')
        python3 -m training_suite.observatory attach "$spec" >/dev/null 2>&1 || true;attached=1
    fi
    count=$(awk '/^\{"update"/{v++}END{print v+0}' "$q/fit.log")
    ref=$(rg '^\{"phase": "preference_reference"' "$q/fit.log"|tail -1 || true)
    if [[ -s "$q/fit/reference.json" ]];then obs reference status=done "done=$references" "total=$references";elif [[ -n "$ref" ]];then obs reference "done=$(jq -r .done <<< "$ref")";fi
    last=$(rg '^\{"phase": "validation"' "$q/fit.log"|tail -1 || true)
    if [[ -n "$last" ]] && { [[ $count == 0 ]] || [[ $count == "$updates" ]]; };then
        obs validation status=running "done=$(jq -r .done <<< "$last")" "total=$(jq -r .total <<< "$last")" "log=Actual $(jq -r .label <<< "$last") calibration loss."
    elif ((count>0));then obs validation status=waiting 'log=Await final fixed calibration.';fi
    obs fit "done=$count";sleep 10
done
code=0;wait "$worker" || code=$?
if [[ $attached == 1 ]];then python3 -m training_suite.observatory detach "$prefix-fit" >/dev/null 2>&1 || true;fi
if [[ -s "$q/fit.pid" ]];then python3 -m training_suite.observatory.release_gpu_scope --owner "$owner" --gpu "$FIT_UUID" --worker-pid "$(cat "$q/fit.pid")" --out "$q/fit-released.json" > "$q/fit-release.log" 2>&1;fi
printf '\n- %s: native paired history training exit %s; verified GPU release.\n' "$(date '+%H:%M %Z')" "$code" >> /work/chat/gpu-use.md
((code==0))
sha256sum "$q/"{inputs.sha256,probe-evidence.sha256,fit/reference.json,fit/recipe.json,fit/summary.json,fit/adapter/adapter_model.safetensors,fit-released.json} > "$q/fit-evidence.sha256"
obs reference status=done "done=$references" "total=$references"
obs validation status=done "done=$validation" "total=$validation"
obs fit status=done "done=$updates" "total=$updates" 'log=Complete actual paired history preference optimizer with retained original action/single-turn targets. Frozen independent native generations, actions and emitted speech remain.'
