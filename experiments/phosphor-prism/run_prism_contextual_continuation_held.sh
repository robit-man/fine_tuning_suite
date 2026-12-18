#!/usr/bin/env bash
# Frozen independent native held evaluation following complete continuation fitting.
set -Eeuo pipefail
umask 077
cd /work/fine_tuning_suite
q=$1;fit=$2;prior=$3
owner=phosphor-voice-prism-contextual-continuation-held-generation;stage=parity-prism-contextual-continuation-held
obs(){ python3 -m training_suite.observatory push "$owner" curriculum=phosphor-voice stage="$stage" kind=eval "$@" >/dev/null 2>&1 || true; }
trap 'obs status=failed "log=Frozen contextual continuation evaluation stopped line $LINENO; all actual attempts retained."' ERR
sha256sum --strict --status -c "$q/inputs.sha256"
native_total=$(jq '.native_generations' "$q/registration.json");typed_total=$(jq '.typed_generations' "$q/registration.json");total=$((native_total+typed_total))
reused=$(jq '.planned_exact_reuses' "$q/registration.json");fresh=$(jq '.new_generations' "$q/registration.json")
held_history=$(jq -r '.held_history_source.root // empty' "$q/registration.json");history_args=()
if [[ -n "$held_history" ]];then history_args=(--held-history "$held_history");fi
while systemctl --user is-active --quiet phosphor-voice-prism-contextual-continuation.service;do
    obs status=waiting done=0 "total=$total" "resources=path:$q" 'log=Prospective full held panel registered; wait for actual completed candidate and broker release.';sleep 60
done
if [[ ! -s "$fit/fit/summary.json" ]] || ! jq -e '.selected_candidate==true' "$fit/fit/summary.json" >/dev/null;then
    obs status=failed 'log=Continuation fitting produced no completed calibration-selected adapter; frozen panel remains registered.';exit 1
fi
test -s "$prior/generation-evidence.sha256"
source /eval/fine-tuning-suite/phosphor-prism/receipts/prism-image-spoken-intent-fit.Do8Lev/env.sh
cd /work/fine_tuning_suite
runtime=/eval/fine-tuning-suite/phosphor-harness-runtime
export PYTHONPATH="$PWD:$PWD/experiments/phosphor-prism:$PWD/experiments/sophon-omni-native:$runtime/releases/0.4.51:$runtime/sources-89bb8798bc5bc3ac/qwen_omni_adapters/src:$PYTHONPATH"
export OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2
floor=23000;attempt=0
while :;do
    until docker gpu discover > "$q/broker-before.json" && place=$(python3 -m training_suite.observatory fit --want 30000 --floor "$floor" --gpus 0,2,1 --shell);do
        obs status=waiting "total=$total" "log=Await bounded native inference budget $floor–30000 MiB; keep live and peer scopes.";sleep 30
    done
    eval "$place";attempt=$((attempt+1))
    printf '\n## %s · Native Prism continuation frozen evaluation\n\n- Requesting %s MiB GPU%s for%s actual new held generations (%s exact prior attempts reused). Provisional single-worker 10h at prior measured native generation pace. Live and peers retained.\n' "$(date '+%F %R %Z')" "$FIT_MIB" "$FIT_INDEX" "$fresh" "$reused" >> /work/chat/gpu-use.md
    obs status=running "total=$total" "resources=gpu:$FIT_INDEX,lease:$owner,path:$q" 'log=Evaluate same canonical, parent and continued native model contexts; reuse exact prior generation and typed action attempts with matching seeds.'
    if [[ -f "$q/ready.json" ]];then mv "$q/ready.json" "$q/ready-before-$attempt.json";fi
    touch "$q/generate-$attempt.log"
    docker gpu run --owner "$owner" --gpu "$FIT_UUID" --vram-mib "$FIT_MIB" --ttl 120 --expected-duration 36000 --ready-timeout 900 --ready-command "test -s $q/ready.json" --justification 'Full frozen independent native Prism delivery, paired history and original typed action qualification' -- \
        /bin/bash -c 'printf "%s\n" "$$" > "$1";shift;exec "$@"' _ "$q/worker.pid" \
        "$server" -u experiments/phosphor-prism/eval_prism_contextual_continuation.py generate --fit "$fit" --prior "$prior" --out "$q" --cuda-memory-limit-mib "$((FIT_MIB-500))" "${history_args[@]}" > "$q/generate-$attempt.log" 2>&1 &
    worker=$!;ready=0
    while kill -0 "$worker" 2>/dev/null;do
        if [[ $ready == 0 && -s "$q/ready.json" ]];then ready=1;printf '\n- %s: native continued Prism frozen evaluator ready GPU%s.\n' "$(date '+%H:%M %Z')" "$FIT_INDEX" >> /work/chat/gpu-use.md;fi
        n=0;if [[ -f "$q/native-attempts.jsonl" ]];then n=$(wc -l < "$q/native-attempts.jsonl");fi
        typed=0;if [[ -d "$q/continued-typed-actions" ]];then typed=$(find "$q/continued-typed-actions" -maxdepth 1 -name '*.jsonl' ! -name '*.interrupted-*' | wc -l);fi
        if [[ -s "$q/candidate.json" ]];then typed=$((typed+48));fi
        obs "done=$((n+typed))" "log=Actual logical native $n/$native_total and typed $typed/$typed_total attempts, includes exact pinned previous results."
        sleep 10
    done
    code=0;wait "$worker" || code=$?
    if [[ -s "$q/worker.pid" ]];then python3 -m training_suite.observatory.release_gpu_scope --owner "$owner" --gpu "$FIT_UUID" --worker-pid "$(cat "$q/worker.pid")" --out "$q/released-$attempt.json" > "$q/release-$attempt.log" 2>&1;fi
    printf '\n- %s: frozen continued Prism evaluation exit %s; verified broker release.\n' "$(date '+%H:%M %Z')" "$code" >> /work/chat/gpu-use.md
    if ((code==0));then break;fi
    if rg -qi 'OutOfMemoryError|CUDA out of memory' "$q/generate-$attempt.log" && ((FIT_MIB<30000));then floor=$((FIT_MIB+2000));if ((floor>30000));then floor=30000;fi;obs status=waiting "log=Actual scoped CUDA out of memory at $FIT_MIB MiB; retain attempts, await $floor MiB and resume.";continue;fi
    exit "$code"
done
sha256sum "$q/"{registration.json,inputs.sha256,candidate.json,native-attempts.jsonl,generation-summary.json} > "$q/evidence.sha256"
obs status=done "done=$total" "total=$total" 'log=Complete independent native logical generation and typed action comparisons; actual selected reply PCM, independent words and listening qualification remain.'
