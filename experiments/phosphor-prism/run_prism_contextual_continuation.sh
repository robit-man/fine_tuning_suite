#!/usr/bin/env bash
# Full-exposure native Prism contextual delivery training after the preceding frozen evaluation.
set -Eeuo pipefail
umask 077
cd /work/fine_tuning_suite
q=$1;prior_frozen=$2
owner=phosphor-voice-prism-contextual-continuation;stage=parity-prism-contextual-continuation
obs(){ python3 -m training_suite.observatory push "$owner-fit" curriculum=phosphor-voice stage="$stage" kind=train "$@" >/dev/null 2>&1 || true; }
validation(){ python3 -m training_suite.observatory push "$owner-validation" curriculum=phosphor-voice stage="$stage" kind=eval "$@" >/dev/null 2>&1 || true; }
trap 'obs status=failed "log=Native Prism continuation stopped line $LINENO; preserve actual optimizer state, schedule and validation."' ERR
sha256sum --strict --status -c "$q/inputs.sha256"
total=$(jq '.updates' "$q/registration.json")
obs status=waiting done=0 "total=$total" "resources=path:$q" 'log=Complete full-exposure continuation registered. Wait for preceding native frozen generation GPU0 release.'
while systemctl --user is-active --quiet phosphor-voice-contextual-affect-frozen-eval.service;do
    obs status=waiting 'log=Prior independent native frozen generation still active; all original evaluation attempts retained.';sleep 30
done
test -s "$prior_frozen/generation-evidence.sha256" || obs 'log=Prior native evaluator stopped with partial diagnostics; experimental continuation remains isolated.'
until docker gpu discover > "$q/broker-before.json" && place=$(python3 -m training_suite.observatory fit --want 30000 --floor 28000 --gpus 0 --shell);do
    obs status=waiting 'log=Await GPU0 broker budget 28–30 GiB, preserving live voice and peer allocations.';sleep 30
done
eval "$place"
printf '\n## %s · Native Prism full-coverage contextual continuation\n\n- Requesting %s MiB GPU%s for%s actual optimizer groups, all admitted single/history acoustic and text exposures and320 original action/acoustic replay updates. Provisional 4–6h scope; refine with actual progress. Live speech and peer scopes retained.\n' "$(date '+%F %R %Z')" "$FIT_MIB" "$FIT_INDEX" "$total" >> /work/chat/gpu-use.md
obs status=running "resources=gpu:$FIT_INDEX,lease:$owner,path:$q" 'log=Load prior experimental adapter; pack all admitted single and paired-history final-turn targets in both acoustic contexts and exact text, plus native replay.'
validation status=waiting done=0 total=1 'log=Complete initial, midpoint and final fixed internal calibration with actual native logits and exact cache verification.'
source /eval/fine-tuning-suite/phosphor-prism/receipts/prism-image-spoken-intent-fit.Do8Lev/env.sh
cd /work/fine_tuning_suite
runtime=/eval/fine-tuning-suite/phosphor-harness-runtime
export PYTHONPATH="$PWD:$PWD/experiments/phosphor-prism:$PWD/experiments/sophon-omni-native:$runtime/releases/0.4.51:$runtime/sources-89bb8798bc5bc3ac/qwen_omni_adapters/src:$PYTHONPATH"
export OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2
resume=();if [[ -s "$q/fit/state.pt" ]];then resume=(--resume);fi
touch "$q/fit.log"
docker gpu run --owner "$owner" --gpu "$FIT_UUID" --vram-mib "$FIT_MIB" --ttl 120 --expected-duration 21600 --ready-timeout 900 --ready-command "test -s $q/fit/ready.json" --justification 'Native Prism contextual delivery continuation with paired multi-turn control supervision and original action retention' -- \
    /bin/bash -c 'printf "%s\n" "$$" > "$1";shift;exec "$@"' _ "$q/worker.pid" \
    "$server" -u experiments/phosphor-prism/fit_prism_contextual_continuation.py --root "$q" --plan-sha256 "$(sha256sum "$q/registration.json"|cut -d' ' -f1)" --cuda-memory-limit-mib "$((FIT_MIB-500))" "${resume[@]}" > "$q/fit.log" 2>&1 &
worker=$!;ready=0
while kill -0 "$worker" 2>/dev/null;do
    if [[ $ready == 0 && -s "$q/fit/ready.json" ]];then ready=1;printf '\n- %s: actual native Prism continuation worker ready GPU%s.\n' "$(date '+%H:%M %Z')" "$FIT_INDEX" >> /work/chat/gpu-use.md;fi
    progress=$(python3 - "$q" <<'PY'
import json,sys
from pathlib import Path
p=Path(sys.argv[1]);journal=p/'fit/steps.jsonl';n=0
if journal.exists():
    with journal.open('rb') as stream:
        stream.seek(0,2);stream.seek(max(0,stream.tell()-32768));lines=stream.read().splitlines()
    for line in reversed(lines):
        try:n=json.loads(line)['step'];break
        except (ValueError,KeyError):pass
with (p/'fit.log').open('rb') as stream:
    stream.seek(0,2);stream.seek(max(0,stream.tell()-32768));lines=stream.read().splitlines()
phase={}
for line in reversed(lines):
    try:row=json.loads(line)
    except (ValueError,UnicodeDecodeError):continue
    if isinstance(row,dict) and ('phase' in row or 'step' in row):phase=row;break
print(json.dumps({'step':n,'last':phase}))
PY
)
    n=$(jq -r .step <<< "$progress");phase=$(jq -r '.last.phase // "optimizer"' <<< "$progress")
    if [[ "$phase" == validation ]];then
        vd=$(jq -r '.last.done' <<< "$progress");vt=$(jq -r '.last.total' <<< "$progress");vu=$(jq -r '.last.update' <<< "$progress")
        validation status=running "done=$vd" "total=$vt" "log=Actual fixed internal validation at optimizer update $vu; worker $(cat "$q/worker.pid" 2>/dev/null || true)."
        obs "done=$n" "log=Actual validation $vd/$vt at update $vu."
    else
        validation status=waiting 'log=Next fixed internal validation follows optimizer progress.'
        obs "done=$n" "log=Actual $phase; optimizer $n/$total, worker $(cat "$q/worker.pid" 2>/dev/null || true)."
    fi
    sleep 10
done
code=0;wait "$worker" || code=$?
if [[ -s "$q/worker.pid" ]];then python3 -m training_suite.observatory.release_gpu_scope --owner "$owner" --gpu "$FIT_UUID" --worker-pid "$(cat "$q/worker.pid")" --out "$q/released.json" > "$q/release.log" 2>&1;fi
printf '\n- %s: full native Prism continuation exit %s; verified broker release.\n' "$(date '+%H:%M %Z')" "$code" >> /work/chat/gpu-use.md
((code==0))
sha256sum "$q/"{inputs.sha256,registration.json,profile.json,released.json} "$q/fit/"{recipe.json,summary.json,steps.jsonl} > "$q/evidence.sha256"
if [[ -s "$q/fit/attention.safetensors" ]];then sha256sum "$q/fit/attention.safetensors" >> "$q/evidence.sha256";status=done;else status=failed;fi
obs "status=$status" "done=$total" "total=$total" "log=Actual native fit complete; selected candidate $(jq -r '.selected_candidate' "$q/fit/summary.json"). Independent held native and PCM qualification remains."
validation status=done 'log=All fixed internal native calibration completed.'
