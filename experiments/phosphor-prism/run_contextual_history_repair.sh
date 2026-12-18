#!/usr/bin/env bash
# Repair the rejected original caller recordings, preserving both history branches.
set -Eeuo pipefail
umask 077
cd /work/fine_tuning_suite
q=$1
history=$2
exp="$PWD/experiments/phosphor-prism"
voice_exp="$PWD/experiments/sophon-voice"
owner=phosphor-voice-contextual-history-repair
stage=parity-contextual-history-repair
part=capture
obs(){ local name=$1;shift;python3 -m training_suite.observatory push "$owner-$name" curriculum=phosphor-voice stage="$stage" kind=eval "$@" >/dev/null 2>&1 || true; }
trap 'obs "$part" status=failed "log=Caller repair stopped line $LINENO. Original registration and all attempts preserved."' ERR
sha256sum --strict --status -c "$q/inputs.sha256"
model_source=$(cat "$history/model-source.path")
pin=$(sha256sum "$history/lexical-evidence.sha256"|cut -d' ' -f1)
count=$(jq '.attempts|length' "$q/repair-plan.json")
obs capture status=waiting done=0 "total=$count" "resources=path:$q" 'log=Registered alternate phrasing with original caller words, voice and partition. Await compatible broker scope.'
until docker gpu discover > "$q/broker-before.json" && place=$(python3 -m training_suite.observatory fit --want 8500 --floor 7500 --gpus 1 --shell); do
    obs capture status=waiting 'log=Await compatible original Talker GPU1 scope, retaining existing live and peer leases.';sleep 20
done
eval "$place"
printf '\n## %s · Multi-turn caller source repair\n\n- Requesting %s MiB GPU%s for%s original-word alternate phrase recordings and separate CPU admission. Expected 5–10 minutes; live voice and peers retain scopes.\n' "$(date '+%F %R %Z')" "$FIT_MIB" "$FIT_INDEX" "$count" >> /work/chat/gpu-use.md
obs capture status=running done=0 "total=$count" "resources=gpu:$FIT_INDEX,lease:$owner,port:19789,path:$q" 'log=Original native caller recordings with unchanged words, voice and family splits. Both paired histories share any selected exact repair.'
touch "$q/collection.log" "$q/repair.log"
docker gpu run --owner "$owner" --gpu "$FIT_UUID" --vram-mib "$FIT_MIB" --ttl 120 --expected-duration 600 --ready-timeout 180 --ready-command "test -s $q/ready" --justification 'Repair independently misheard native conversational history source recordings with exact original words' -- \
    /bin/bash -c '
        set -Eeuo pipefail
        q=$1;history=$2;model_source=$3;budget=$4;exp=$5;pin=$6
        printf "%s\n" "$$" > "$q/worker.pid"
        sha256sum --strict --status -c "$model_source/model-evidence.sha256"
        export PYTHONPATH="$PWD:$exp" SOPHON_MODEL_DIR="$model_source/model" S220_SLOTS=1 S220_KVC_WARM=0 S220_AD_GRAPH=0 S220_HIFT_GRAPH=0 S220_PREP_WARM=0 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=3
        export T32_LOG="$q/talker-trace.jsonl"
        worker="$PWD/runs/sophon-omni-native/intake/sophon/sophon_expressive/talker220_server.py"
        printf "5773ee9fb78709e34bd3b9b5574fa1f49010445c1a7f3cc3012c908f83336f93  %s\n" "$worker" | sha256sum --strict -c
        /eval/speech-to-speech/environments/sophon-32b-e2e/.venv/bin/python - "$model_source" "$worker" "$budget" > "$q/talker.log" 2>&1 <<'"'"'PY'"'"' &
from pathlib import Path
import sys
import torch
from aiohttp import web
from training_suite.sophon_voice_profiles import VoicePrompt, _launch
root,worker=map(Path,sys.argv[1:3]); budget=int(sys.argv[3])
assert torch.cuda.device_count()==1
torch.cuda.set_per_process_memory_fraction((budget-500)*1024**2/torch.cuda.get_device_properties(0).total_memory,device=0)
profiles={f.stem:VoicePrompt.from_baked_payload(f.read_bytes()) for f in (root/"presets").glob("*.safetensors")}
original=web.run_app
def loopback(*args,**kwargs):
    kwargs["host"]="127.0.0.1"
    return original(*args,**kwargs)
web.run_app=loopback
_launch(worker.parent,root/"model",profiles,19789)
PY
        pid=$!
        trap '"'"'kill -TERM "$pid" 2>/dev/null || true;wait "$pid" 2>/dev/null || true'"'"' EXIT
        for n in $(seq 1 120);do
            if curl --noproxy "*" --fail --silent --max-time 2 http://127.0.0.1:19789/health > "$q/ready.tmp" && jq -e .ok "$q/ready.tmp" >/dev/null;then mv "$q/ready.tmp" "$q/ready";break;fi
            kill -0 "$pid";sleep 1
        done
        test -s "$q/ready"
        .venv-test/bin/python -u "$exp/repair_affect_selection_recordings.py" capture --source "$history" --source-sha256 "$pin" --out "$q" --worker-url ws://127.0.0.1:19789/tts > "$q/repair.log" 2>&1
    ' _ "$q" "$history" "$model_source" "$FIT_MIB" "$exp" "$pin" > "$q/collection.log" 2>&1 &
worker=$!;ready=0
while kill -0 "$worker" 2>/dev/null;do
    if [[ $ready == 0 && -s "$q/ready" ]];then ready=1;printf '\n- %s: original multi-turn repair Talker ready GPU%s.\n' "$(date '+%H:%M %Z')" "$FIT_INDEX" >> /work/chat/gpu-use.md;fi
    n=$(awk -F'[ /]' '/^repair /{v=$2}END{print v+0}' "$q/repair.log");obs capture "done=$n";sleep 5
done
code=0;wait "$worker" || code=$?
if [[ -s "$q/worker.pid" ]];then python3 -m training_suite.observatory.release_gpu_scope --owner "$owner" --gpu "$FIT_UUID" --worker-pid "$(cat "$q/worker.pid")" --out "$q/released.json" > "$q/release.log" 2>&1;fi
printf '\n- %s: history repair capture exit %s; verified broker release.\n' "$(date '+%H:%M %Z')" "$code" >> /work/chat/gpu-use.md
((code==0))
obs capture status=done "done=$count" "total=$count" "resources=path:$q" 'log=All original caller alternate recording attempts captured or failure recorded; GPU released.'
part=words
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2 PYTHONPATH="$PWD:$exp:/eval/fine-tuning-suite/sophon-voice/receipts/native-voice-grain.sxl5Bi/metrics-deps"
source "$voice_exp/native_affect_scoring_assets.sh";verify_affect_scoring_assets > "$q/scoring-assets.log"
args=(--root "$q" --source "$history" --source-sha256 "$pin")
.venv-test/bin/python "$exp/reuse_caller_word_audit.py" prepare "${args[@]}" > "$q/reuse.log"
total=$(jq '.logical_cases' "$q/word-reuse.json");fresh=$(jq '.distinct_new' "$q/word-reuse.json");reused=$((total-fresh))
obs words status=running "done=$reused" "total=$total" "resources=cpu,path:$q" "log=$total logical repair attempts, $fresh distinct new caller recordings to recognize, $reused exact reuse members."
if ((fresh>0));then
    touch "$q/whisper.log"
    .venv-test/bin/python -u "$voice_exp/shard_playback_word_audit.py" --workers 2 --catalog "$q/fresh-whisper-input.json" --catalog-sha256 "$(sha256sum "$q/fresh-whisper-input.json"|cut -d' ' -f1)" --asr "$asr" --asr-sha256 "$asr_sha" --out "$q/fresh-whisper.json" > "$q/whisper.log" 2>&1 &
    worker=$!;while kill -0 "$worker" 2>/dev/null;do n=$(awk -F'[ /]' '/Whisper recordings/{v=$3}END{print v+0}' "$q/whisper.log");obs words "done=$((n+reused))";sleep 5;done;wait "$worker"
fi
.venv-test/bin/python "$exp/reuse_caller_word_audit.py" merge "${args[@]}"
.venv-test/bin/python "$exp/repair_affect_selection_recordings.py" merge --source "$history" --source-sha256 "$pin" --out "$q" > "$q/merge.log" 2>&1
obs words status=done "done=$total" "total=$total" "log=$(cat "$q/merge.log"); exact caller replay across both context branches."
part=coverage
.venv-test/bin/python - "$q/admitted" > "$q/coverage.log" <<'PY'
from pathlib import Path
import json,sys
from collections import Counter
from prepare_contextual_history_alignment import load_history_examples
from prepare_affect_selection_curriculum import digest
p=Path(sys.argv[1]); x=load_history_examples(p,digest(p/'lexical-evidence.sha256'))
print(json.dumps({name:{'logical_cases':len(values),'families':len(values)//2,'styles':dict(Counter(s.style for s in values))} for name,values in x.items()}))
PY
sha256sum "$q/"{inputs.sha256,repair-plan.json,repair-captures.json,repair-whisper-input.json,word-reuse.json,fresh-whisper-input.json,repair-whisper.json,merge.log,coverage.log,released.json} "$q/admitted/lexical-evidence.sha256" > "$q/evidence.sha256"
obs coverage status=done done=1 total=1 "log=$(cat "$q/coverage.log"); preserve all unadmitted original and replacement attempts."
