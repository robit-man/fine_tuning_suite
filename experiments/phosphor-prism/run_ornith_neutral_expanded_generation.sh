#!/usr/bin/env bash
# Frozen full-resident native generation after the complete expanded fit.
set -Eeuo pipefail
umask 077
cd /work/fine_tuning_suite
q=$1;fit=$2
exp="$PWD/experiments/phosphor-prism"
owner=phosphor-voice-ornith-neutral-expanded-generation
stage=parity-ornith-neutral-expanded-fit
obs(){ python3 -m training_suite.observatory push "$owner" curriculum=phosphor-voice stage="$stage" kind=eval "$@" >/dev/null 2>&1 || true; }
trap 'obs status=failed "log=Expanded frozen native contextual generation stopped line $LINENO; preserve completed exact per-case receipts."' ERR
sha256sum --strict --status -c "$q/inputs.sha256"
reused=$(jq '.reused_reference_ids|length' "$q/registration.json");total=$(jq '.logical_generations' "$q/registration.json")
while [[ ! -s "$fit/fit-evidence.sha256" ]];do
    if state=$(systemctl --user show phosphor-voice-ornith-neutral-expanded-fit.service --property=ActiveState --value 2>/dev/null);then
        case "$state" in inactive|failed) test -s "$fit/fit-evidence.sha256";;esac
    fi
    obs status=waiting done="$reused" "total=$total" "resources=path:$q" "log=Verified $reused original deterministic reference responses. Await completion of the actual expanded native optimizer.";sleep 30
done
sha256sum --strict --status -c "$fit/fit-evidence.sha256"
while ! place=$(python3 -m training_suite.observatory fit --want 23000 --floor 22500 --gpus 2 --shell);do
    obs status=waiting 'log=Completed actual native fit; wait for exact full-resident frozen generation budget with peer inference retained.';sleep 20
done
eval "$place"
docker gpu discover > "$q/broker-before.json"
fresh=$((total-reused))
printf '\n## %s · Neutral-expanded native Ornith frozen generation\n\n- Requesting %s MiB GPU%s for %s actual fresh greedy native held generations and %s exact earlier original reference results. Estimate 45–90 minutes; peer fixed inference remains in its existing scope.\n' "$(date '+%F %R %Z')" "$FIT_MIB" "$FIT_INDEX" "$fresh" "$reused" >> /work/chat/gpu-use.md
obs status=running done="$reused" "total=$total" "resources=gpu:$FIT_INDEX,lease:$owner,path:$q" 'log=Exact canonical original BF16 reference and completed expanded adapter, original held and newly registered neutral contexts.'
export PYTHONPATH="$PWD:$exp:/eval/fine-tuning-suite/phosphor-prism/receipts/ornith-fresh-receipt-fit-retry.FN844a/fit-deps" PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=1
touch "$q/generate.log"
docker gpu run --owner "$owner" --gpu "$FIT_UUID" --vram-mib "$FIT_MIB" --ttl 120 --expected-duration 5400 --ready-timeout 300 --ready-command "test -f $q/resident" --justification 'Complete frozen native neutral-expanded candidate contextual generation with exact prior reference result reuse' -- \
    /bin/bash -c 'printf "%s\n" "$$" > "$1";shift;exec "$@"' _ "$q/worker.pid" \
    .venv-bridge/bin/python -u "$exp/evaluate_ornith_neutral_expansion.py" generate --plan "$fit/plan" --fit "$fit/fit" --out "$q" --registration-sha256 "$(sha256sum "$q/registration.json"|cut -d' ' -f1)" \
    --snapshot "$(cat "$fit/snapshot.path")" --initial-adapter "$fit/probe/initial-adapter.safetensors" --allocator-mib "$((FIT_MIB-500))" > "$q/generate.log" 2>&1 &
worker=$!;ready=0
while kill -0 "$worker" 2>/dev/null;do
    if [[ $ready == 0 && -f "$q/resident" ]];then ready=1;printf '\n- %s: neutral-expanded native full resident evaluator ready GPU%s.\n' "$(date '+%H:%M %Z')" "$FIT_INDEX" >> /work/chat/gpu-use.md;fi
    n=$(grep -Ec '^(reference-new|candidate) complete ' "$q/generate.log" || true)
    obs "done=$((reused+n))" "log=$reused exact archived original reference cases, $n/$fresh fresh actual native held generations. $(tail -n1 "$q/generate.log")";sleep 5
done
code=0;wait "$worker" || code=$?
if [[ -s "$q/worker.pid" ]];then python3 -m training_suite.observatory.release_gpu_scope --owner "$owner" --gpu "$FIT_UUID" --worker-pid "$(cat "$q/worker.pid")" --out "$q/released.json" > "$q/release.log" 2>&1;fi
printf '\n- %s: expanded native frozen evaluation exit %s; verified release.\n' "$(date '+%H:%M %Z')" "$code" >> /work/chat/gpu-use.md
((code==0))
sha256sum "$q/"{inputs.sha256,registration.json,recipe.json,affect-reference.json,affect-candidate.json,summary.json,released.json} "$q/generations/reference-new/"affect-*.json "$q/generations/candidate/"affect-*.json > "$q/evidence.sha256"
if jq -e '.gates|all(.[];.)' "$q/summary.json" >/dev/null;then
    obs status=done "done=$total" "total=$total" "log=$(jq -c '.groups' "$q/summary.json"); actual deployed speech and action qualification still required."
else
    obs status=failed "done=$total" "total=$total" "log=$(jq -c '.groups' "$q/summary.json"); one or more frozen contextual gate misses retained."
fi
