#!/usr/bin/env bash
# Qualify exact native frozen-layer placement at the completed parent and continue fitting.
set -Eeuo pipefail
umask 077
cd /work/fine_tuning_suite
q=$1;parent=$2;parent_frozen=$3
exp="$PWD/experiments/phosphor-prism"
stage=parity-ornith-conversation-continuation
prefix=phosphor-voice-ornith-conversation-continuation
part=offload
obs(){ local name=$1;shift;python3 -m training_suite.observatory push "$prefix-$name" curriculum=phosphor-voice stage="$stage" "$@" >/dev/null 2>&1 || true; }
trap 'obs "$part" status=failed "log=Conversational Ornith continuation stopped line $LINENO. Preserve the native plan, evidence and any optimizer state."' ERR
sha256sum --strict --status -c "$q/inputs.sha256"
plan="$q/plan";snapshot=$(cat "$q/snapshot.path");pin=$(sha256sum "$plan/plan.json"|cut -d' ' -f1)
updates=$(jq '.updates|length' "$plan/plan.json");validation=$(jq '.validation|length' "$plan/plan.json")
while [[ ! -s "$parent/fit-evidence.sha256" || ! -s "$parent_frozen/evidence.sha256" ]]; do
    obs offload kind=eval status=waiting done=0 total=3 "resources=path:$q" 'log=Await complete preceding native fit and frozen evaluation, which retain the original parent comparison.'
    if state=$(systemctl --user show phosphor-voice-ornith-neutral-expanded-generation.service -p ActiveState --value 2>/dev/null); then
        case "$state" in inactive|failed) test -s "$parent_frozen/evidence.sha256";; esac
    fi
    sleep 30
done
sha256sum --strict --status -c "$parent/fit-evidence.sha256" "$parent_frozen/evidence.sha256"
previous_initial="$parent/fit/adapter/adapter_model.safetensors"
previous_pin=$(sha256sum "$previous_initial"|cut -d' ' -f1)
export PYTHONPATH="$PWD:$exp:/eval/fine-tuning-suite/phosphor-prism/receipts/ornith-fresh-receipt-fit-retry.FN844a/fit-deps" PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=1
while ! place=$(python3 -m training_suite.observatory fit --want 22500 --floor 21000 --gpus 2 --shell);do
    obs offload kind=eval status=waiting done=0 total=3 "resources=path:$q" 'log=Wait for exact full-resident BF16 equivalence budget without evicting peer inference.';sleep 20
done
eval "$place"
docker gpu discover > "$q/probe-broker-before.json"
owner=$prefix-offload
printf '\n## %s · Conversational continuation Ornith exact BF16 offload proof\n\n- Requesting %s MiB GPU%s for exact canonical resident/offloaded equivalence and longest new registered target. Expected 5–10 minutes, peer fixed lease retained.\n' "$(date '+%F %R %Z')" "$FIT_MIB" "$FIT_INDEX" >> /work/chat/gpu-use.md
obs offload kind=eval status=running done=0 total=3 "resources=gpu:$FIT_INDEX,lease:$owner,path:$q" 'log=Exact preceding native adapter full resident versus 20-layer host offload, actual longest fitting target.'
touch "$q/probe.log"
docker gpu run --owner "$owner" --gpu "$FIT_UUID" --vram-mib "$FIT_MIB" --ttl 120 --expected-duration 600 --ready-timeout 300 --ready-command "test -s $q/probe/ready.json" --justification 'Actual exact native BF16 frozen-layer placement qualification at completed contextual parent' -- \
    /bin/bash -c 'printf "%s\n" "$$" > "$1";shift;exec "$@"' _ "$q/probe.pid" \
    .venv-bridge/bin/python -u "$exp/verify_ornith_continuation_offload.py" --starting-adapter "$previous_initial" --starting-adapter-sha256 "$previous_pin" --plan "$plan" --plan-sha256 "$pin" --snapshot "$snapshot" --out "$q/probe" --memory-mib "$((FIT_MIB-500))" --host-frozen-layers 20 > "$q/probe.log" 2>&1 &
worker=$!;ready=0
while kill -0 "$worker" 2>/dev/null;do
    if [[ $ready == 0 && -s "$q/probe/ready.json" ]];then ready=1;printf '\n- %s: expanded Ornith native reference resident GPU%s.\n' "$(date '+%H:%M %Z')" "$FIT_INDEX" >> /work/chat/gpu-use.md;fi
    if rg -q '^\{"exact_logits"' "$q/probe.log";then obs offload done=2 'log=Exact short native comparison complete; longest actual fitting query underway.';elif rg -q '^full reference ' "$q/probe.log";then obs offload done=1 'log=Full native reference completed.';fi
    sleep 5
done
code=0;wait "$worker" || code=$?
if [[ -s "$q/probe.pid" ]];then python3 -m training_suite.observatory.release_gpu_scope --owner "$owner" --gpu "$FIT_UUID" --worker-pid "$(cat "$q/probe.pid")" --out "$q/probe-released.json" > "$q/probe-release.log" 2>&1;fi
printf '\n- %s: expanded Ornith placement proof exit %s; verified scoped release.\n' "$(date '+%H:%M %Z')" "$code" >> /work/chat/gpu-use.md
((code==0))
initial="$q/probe/initial-adapter.safetensors";decision="$q/probe/decision.json"
.venv-bridge/bin/python - "$previous_initial" "$initial" <<'PY' > "$q/initial-comparison.log"
import sys,torch
from safetensors.torch import load_file
a,b=(load_file(p) for p in sys.argv[1:]);assert a.keys()==b.keys() and all(torch.equal(a[k],b[k]) for k in a);print('Continuation adapter matches every actual predecessor tensor.')
PY
sha256sum "$q/"{inputs.sha256,probe/decision.json,probe/initial-adapter.safetensors,initial-comparison.log,probe-released.json} > "$q/probe-evidence.sha256"
obs offload status=done done=3 total=3 'log=All resident/offload native logits, loss, gradients and generation exactly equal; longest real target passed. Initial adapter exactly matches the actual completed predecessor.'

part=fit
minimum=$(jq '.peak_reserved_mib|ceil+1000' "$decision")
want=$((minimum>16000 ? minimum : 16000))
while ! place=$(python3 -m training_suite.observatory fit --want "$want" --floor "$minimum" --gpus 2 --shell);do
    obs fit kind=train status=waiting done=0 "total=$updates" "resources=path:$q" 'log=Wait for measured qualified frozen BF16 fit memory scope; peer placement and live speech retained.';sleep 20
done
eval "$place"
docker gpu discover > "$q/fit-broker-before.json"
owner=$prefix-fit
printf '\n## %s · Conversational continuation native Ornith fit\n\n- Requesting %s MiB GPU%s for %s exact native optimizer batches, 20 audited frozen host layers, %s fixed validation targets twice. Estimated 45–75 minutes; measured pace will replace estimate.\n' "$(date '+%F %R %Z')" "$FIT_MIB" "$FIT_INDEX" "$updates" "$validation" >> /work/chat/gpu-use.md
obs fit kind=train status=running done=0 "total=$updates" "resources=gpu:$FIT_INDEX,lease:$owner,path:$q" 'log=Continue actual completed neutral-expanded adapter. 82 new expressive conversational batches and114 original balanced rehearsal batches, including native action pairs.'
obs validation kind=eval status=running done=0 "total=$validation" "resources=gpu:$FIT_INDEX,lease:$owner,path:$q" 'log=Actual initial fixed native loss validation.'
touch "$q/fit.log"
docker gpu run --owner "$owner" --gpu "$FIT_UUID" --vram-mib "$FIT_MIB" --ttl 120 --expected-duration 7200 --ready-timeout 300 --ready-command "test -s $q/fit/resident || test -f $q/fit/resident" --justification 'Native contextual conversational continuation with exact warm-start placement and retained original matched action rehearsal' -- \
    /bin/bash -c 'printf "%s\n" "$$" > "$1";shift;exec "$@"' _ "$q/fit.pid" \
    .venv-bridge/bin/python -u "$exp/fit_ornith_affect_selection.py" fit --plan "$plan" --plan-sha256 "$pin" --snapshot "$snapshot" --out "$q/fit" \
    --allocator-mib "$((FIT_MIB-500))" --host-frozen-layers 20 --offload-decision "$decision" --offload-decision-sha256 "$(sha256sum "$decision"|cut -d' ' -f1)" \
    --initial-adapter "$initial" --initial-adapter-sha256 "$(sha256sum "$initial"|cut -d' ' -f1)" --learning-rate .0001 --defer-generation-eval > "$q/fit.log" 2>&1 &
worker=$!;ready=0
while kill -0 "$worker" 2>/dev/null;do
    if [[ $ready == 0 && -f "$q/fit/resident" ]];then ready=1;printf '\n- %s: conversational continuation Ornith optimizer resident GPU%s.\n' "$(date '+%H:%M %Z')" "$FIT_INDEX" >> /work/chat/gpu-use.md;fi
    n=$(awk '/^\{"update"/{v++}END{print v+0}' "$q/fit.log")
    last=$(rg '^\{"phase": "validation"' "$q/fit.log"|tail -1 || true)
    if [[ -n "$last" ]] && { [[ $n == 0 ]] || [[ $n == "$updates" ]]; };then
        obs validation kind=eval status=running "done=$(jq -r .done <<< "$last")" "total=$(jq -r .total <<< "$last")" "log=Actual $(jq -r .label <<< "$last") fixed native loss validation."
    elif ((n>0));then obs validation status=waiting 'log=Await fixed final typed loss validation.';fi
    obs fit "done=$n" "log=Native optimizer $n/$updates; initial and final fixed loss validation separately tracked."
    sleep 10
done
code=0;wait "$worker" || code=$?
if [[ -s "$q/fit.pid" ]];then python3 -m training_suite.observatory.release_gpu_scope --owner "$owner" --gpu "$FIT_UUID" --worker-pid "$(cat "$q/fit.pid")" --out "$q/fit-released.json" > "$q/fit-release.log" 2>&1;fi
printf '\n- %s: conversational continuation Ornith optimizer exit %s; verified release.\n' "$(date '+%H:%M %Z')" "$code" >> /work/chat/gpu-use.md
((code==0))
sha256sum "$q/"{inputs.sha256,probe-evidence.sha256,fit/recipe.json,fit/summary.json,fit/adapter/adapter_model.safetensors,fit-released.json} > "$q/fit-evidence.sha256"
obs fit status=done "done=$updates" "total=$updates" 'log=All196 actual matched native continuation batches complete. Frozen canonical, previous, and continuation generation and action/speech qualification remain.'
obs validation status=done "done=$validation" "total=$validation" 'log=Actual reference and final fixed validation losses sealed.'
