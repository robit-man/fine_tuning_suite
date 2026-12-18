#!/usr/bin/env bash
# Retry exact native offload proof with deterministic CUDA, preserving the first failed proof.
set -Eeuo pipefail
umask 077
cd /work/fine_tuning_suite
q=$1;parent=$2;parent_frozen=$3
exp="$PWD/experiments/phosphor-prism";stage=parity-ornith-conversation-continuation;prefix=phosphor-voice-ornith-conversation-continuation
part=offload
obs(){ local name=$1;shift;python3 -m training_suite.observatory push "$prefix-$name" curriculum=phosphor-voice stage="$stage" "$@" >/dev/null 2>&1 || true; }
trap 'obs "$part" status=failed "log=Deterministic retry stopped line $LINENO. Original nondeterministic failure and retry evidence retained."' ERR
sha256sum --strict --status -c "$q/inputs.sha256" "$q/deterministic-inputs.sha256" "$parent/fit-evidence.sha256" "$parent_frozen/evidence.sha256"
plan="$q/plan";snapshot=$(cat "$q/snapshot.path");pin=$(sha256sum "$plan/plan.json"|cut -d' ' -f1)
updates=$(jq '.updates|length' "$plan/plan.json");validation=$(jq '.validation|length' "$plan/plan.json")
initial="$parent/fit/adapter/adapter_model.safetensors";initial_pin=$(sha256sum "$initial"|cut -d' ' -f1)
export PYTHONPATH="$PWD:$exp:/eval/fine-tuning-suite/phosphor-prism/receipts/ornith-fresh-receipt-fit-retry.FN844a/fit-deps" PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
until docker gpu discover > "$q/deterministic-probe-broker-before.json" && place=$(python3 -m training_suite.observatory fit --want 22500 --floor 21000 --gpus 2 --shell);do
    obs offload kind=eval status=waiting done=0 total=3 "resources=path:$q" 'log=Wait for deterministic exact resident/offload proof GPU2.';sleep 20
done
eval "$place";owner=$prefix-offload
printf '\n## %s · Deterministic Ornith offload retry\n\n- Requesting %s MiB GPU%s, exact original adapter, deterministic CUDA workspace and operations. First proof logits/loss/tokens exact, q-projection gradients differed at ~1e-9. Expected 5–10 minutes.\n' "$(date '+%F %R %Z')" "$FIT_MIB" "$FIT_INDEX" >> /work/chat/gpu-use.md
obs offload kind=eval status=running done=0 total=3 "resources=gpu:$FIT_INDEX,lease:$owner,path:$q" 'log=Repeat exact original parent full and offloaded BF16 proof with deterministic CUDA algorithms. First proof preserved.'
touch "$q/deterministic-probe.log"
docker gpu run --owner "$owner" --gpu "$FIT_UUID" --vram-mib "$FIT_MIB" --ttl 120 --expected-duration 600 --ready-timeout 300 --ready-command "test -s $q/deterministic-probe/ready.json" --justification 'Repeat exact native resident/offload proof with deterministic CUDA operations' -- \
    /bin/bash -c 'printf "%s\n" "$$" > "$1";shift;exec "$@"' _ "$q/deterministic-probe.pid" \
    .venv-bridge/bin/python -u "$exp/deterministic_ornith_entrypoint.py" "$exp/verify_ornith_continuation_offload.py" --starting-adapter "$initial" --starting-adapter-sha256 "$initial_pin" --plan "$plan" --plan-sha256 "$pin" --snapshot "$snapshot" --out "$q/deterministic-probe" --memory-mib "$((FIT_MIB-500))" --host-frozen-layers 20 > "$q/deterministic-probe.log" 2>&1 &
worker=$!
while kill -0 "$worker" 2>/dev/null;do
    if rg -q '^\{"exact_logits"' "$q/deterministic-probe.log";then obs offload done=2 'log=Deterministic short comparison completed; check exact gates and longest actual target.';elif rg -q '^full reference ' "$q/deterministic-probe.log";then obs offload done=1 'log=Deterministic full native reference completed.';fi
    sleep 5
done
code=0;wait "$worker" || code=$?
if [[ -s "$q/deterministic-probe.pid" ]];then python3 -m training_suite.observatory.release_gpu_scope --owner "$owner" --gpu "$FIT_UUID" --worker-pid "$(cat "$q/deterministic-probe.pid")" --out "$q/deterministic-probe-released.json" > "$q/deterministic-probe-release.log" 2>&1;fi
printf '\n- %s: deterministic Ornith placement proof exit %s; verified scope release.\n' "$(date '+%H:%M %Z')" "$code" >> /work/chat/gpu-use.md
((code==0))
decision="$q/deterministic-probe/decision.json";qualified_initial="$q/deterministic-probe/initial-adapter.safetensors"
sha256sum "$q/"{inputs.sha256,deterministic-inputs.sha256,deterministic-probe/decision.json,deterministic-probe/initial-adapter.safetensors,deterministic-probe-released.json} > "$q/probe-evidence.sha256"
obs offload status=done done=3 total=3 'log=Deterministic native resident/offloaded logits, loss, gradient and greedy tokens exact; longest actual fitting target verified.'
part=fit
minimum=$(jq '.peak_reserved_mib|ceil+1000' "$decision");want=$((minimum>16000?minimum:16000))
until docker gpu discover > "$q/fit-broker-before.json" && place=$(python3 -m training_suite.observatory fit --want "$want" --floor "$minimum" --gpus 2 --shell);do
    obs fit kind=train status=waiting done=0 "total=$updates" "resources=path:$q" 'log=Await verified deterministic host-offload optimizer budget.';sleep 20
done
eval "$place";owner=$prefix-fit
printf '\n## %s · Deterministically qualified Ornith conversational fit\n\n- Requesting %s MiB GPU%s for%s matched native optimizer batches with completed parent. Estimated45–75min; peer scope retained.\n' "$(date '+%F %R %Z')" "$FIT_MIB" "$FIT_INDEX" "$updates" >> /work/chat/gpu-use.md
obs fit kind=train status=running done=0 "total=$updates" "resources=gpu:$FIT_INDEX,lease:$owner,path:$q" 'log=Actual native continuation optimizer using deterministic qualified placement, exact parent, original action rehearsal and expanded contextual data.'
obs validation kind=eval status=running done=0 "total=$validation" 'log=Initial fixed native validation running.'
touch "$q/fit.log"
docker gpu run --owner "$owner" --gpu "$FIT_UUID" --vram-mib "$FIT_MIB" --ttl 120 --expected-duration 7200 --ready-timeout 300 --ready-command "test -f $q/fit/resident" --justification 'Deterministically qualified native contextual conversational continuation' -- \
    /bin/bash -c 'printf "%s\n" "$$" > "$1";shift;exec "$@"' _ "$q/fit.pid" \
    .venv-bridge/bin/python -u "$exp/deterministic_ornith_entrypoint.py" "$exp/fit_ornith_affect_selection.py" fit --plan "$plan" --plan-sha256 "$pin" --snapshot "$snapshot" --out "$q/fit" --allocator-mib "$((FIT_MIB-500))" --host-frozen-layers 20 --offload-decision "$decision" --offload-decision-sha256 "$(sha256sum "$decision"|cut -d' ' -f1)" --initial-adapter "$qualified_initial" --initial-adapter-sha256 "$initial_pin" --learning-rate .0001 --defer-generation-eval > "$q/fit.log" 2>&1 &
worker=$!
while kill -0 "$worker" 2>/dev/null;do
    n=$(awk '/^\{"update"/{v++}END{print v+0}' "$q/fit.log");last=$(rg '^\{"phase": "validation"' "$q/fit.log"|tail -1 || true)
    if [[ -n "$last" ]] && { [[ $n == 0 ]] || [[ $n == "$updates" ]]; };then obs validation kind=eval status=running "done=$(jq -r .done <<< "$last")" "total=$(jq -r .total <<< "$last")";elif ((n>0));then obs validation status=waiting 'log=Await final fixed native validation.';fi
    obs fit "done=$n" "log=Deterministic native optimizer $n/$updates; worker $(cat "$q/fit.pid" 2>/dev/null || true).";sleep 10
done
code=0;wait "$worker" || code=$?
if [[ -s "$q/fit.pid" ]];then python3 -m training_suite.observatory.release_gpu_scope --owner "$owner" --gpu "$FIT_UUID" --worker-pid "$(cat "$q/fit.pid")" --out "$q/fit-released.json" > "$q/fit-release.log" 2>&1;fi
printf '\n- %s: deterministic conversational fit exit %s; verified broker release.\n' "$(date '+%H:%M %Z')" "$code" >> /work/chat/gpu-use.md
((code==0))
sha256sum "$q/"{inputs.sha256,probe-evidence.sha256,fit/recipe.json,fit/summary.json,fit/adapter/adapter_model.safetensors,fit-released.json} > "$q/fit-evidence.sha256"
obs fit status=done "done=$updates" "total=$updates" 'log=Actual native continuation completed; frozen generation/action qualification follows.'
obs validation status=done "done=$validation" "total=$validation" 'log=Both fixed native validation clocks complete.'
