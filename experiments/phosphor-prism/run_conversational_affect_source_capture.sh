#!/usr/bin/env bash
# Collect actual original-Talker caller audio for independently registered expressive conversational contexts.
set -Eeuo pipefail
umask 077
cd /work/fine_tuning_suite
q=$1
exp="$PWD/experiments/phosphor-prism"
voice_exp="$PWD/experiments/sophon-voice"
owner=phosphor-voice-contextual-conversation-extension
stage=parity-contextual-conversation-extension
part=capture
obs(){ local name=$1;shift;python3 -m training_suite.observatory push "$owner-$name" curriculum=phosphor-voice stage="$stage" kind=eval "$@" >/dev/null 2>&1 || true; }
trap 'obs "$part" status=failed "log=Conversational native caller capture stopped line $LINENO. Preserve original registration and actual recordings."' ERR
sha256sum --strict --status -c "$q/inputs.sha256"
source_receipt=$(cat "$q/source.path");model_source=$(cat "$q/model-source.path")
count=$(jq '.rows|length' "$q/registration.json")
while ! place=$(python3 -m training_suite.observatory fit --want 8500 --floor 7500 --gpus 1 --shell);do
    obs capture status=waiting done=0 "total=$count" "resources=path:$q" 'log=Wait for compatible original Talker GPU1 scope while live voice and other agents retain their allocations.';sleep 20
done
eval "$place"
docker gpu discover > "$q/broker-before.json"
printf '\n## %s · Expressive conversational voice source expansion\n\n- Requesting %s MiB GPU%s for %s actual original-Talker 16k caller recordings, two training callers and distinct held caller. Expected 8–15 minutes; live speech retained.\n' "$(date '+%F %R %Z')" "$FIT_MIB" "$FIT_INDEX" "$count" >> /work/chat/gpu-use.md
obs capture status=running done=0 "total=$count" "resources=gpu:$FIT_INDEX,lease:$owner,port:19789,path:$q" 'log=Actual original native Talker source capture of 72 new fitting,36 calibration and36 held expressive conversations.'
touch "$q/collection.log"
docker gpu run --owner "$owner" --gpu "$FIT_UUID" --vram-mib "$FIT_MIB" --ttl 120 --expected-duration 900 --ready-timeout 180 --ready-command "test -s $q/ready" --justification 'Collect genuine original native Talker caller PCM for independent expressive conversational delivery augmentation' -- \
    /bin/bash -c '
        set -Eeuo pipefail
        q=$1;model_source=$2;budget=$3;source_receipt=$4;exp=$5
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
        for attempt in 1 2;do
            .venv-test/bin/python -u "$exp/extend_conversational_affect_selection.py" capture --source "$source_receipt" --source-sha256 "$(sha256sum "$source_receipt/lexical-evidence.sha256"|cut -d" " -f1)" --out "$q" --dialogue "$exp/affect_selection_conversation_extension.tsv" --voice-map "$q/voice-map.json" --worker-url ws://127.0.0.1:19789/tts
            if jq -e "all(.rows[];.status==\"captured\")" "$q/requests.json" >/dev/null;then break;fi
        done
        jq -e "all(.rows[];.status==\"captured\")" "$q/requests.json" >/dev/null
    ' _ "$q" "$model_source" "$FIT_MIB" "$source_receipt" "$exp" > "$q/collection.log" 2>&1 &
worker=$!;ready=0
while kill -0 "$worker" 2>/dev/null;do
    if [[ $ready == 0 && -s "$q/ready" ]];then ready=1;printf '\n- %s: original conversational source Talker ready on GPU%s.\n' "$(date '+%H:%M %Z')" "$FIT_INDEX" >> /work/chat/gpu-use.md;fi
    if [[ -s "$q/requests.json" ]];then n=$(jq '[.rows[]|select(.status=="captured")]|length' "$q/requests.json");obs capture "done=$n";fi;sleep 5
done
code=0;wait "$worker" || code=$?
if [[ -s "$q/worker.pid" ]];then python3 -m training_suite.observatory.release_gpu_scope --owner "$owner" --gpu "$FIT_UUID" --worker-pid "$(cat "$q/worker.pid")" --out "$q/released.json" > "$q/release.log" 2>&1;fi
printf '\n- %s: expressive conversational source capture exit %s; verified broker scope release.\n' "$(date '+%H:%M %Z')" "$code" >> /work/chat/gpu-use.md
((code==0))
obs capture status=done "done=$count" "total=$count" "resources=path:$q" 'log=Complete actual independent expressive conversational source recordings.'
part=words
python3 - "$q" <<'PY'
import json,sys
from pathlib import Path
p=Path(sys.argv[1]);rows=json.load(open(p/'requests.json'))['rows'];expected=json.load(open(p/'registration.json'))['rows'];assert len(rows)==len(expected) and all(row['status']=='captured' for row in rows)
cases=[{'id':row['id'],'file':str(Path(row['file']).relative_to(p)),'text':row['request'],'waveform_sha256':row['sha256'],'samples':row['samples'],'sample_rate_hz':16000,'language':'en','max_arrival_gap_ms':None} for row in rows]
(p/'whisper-input.json').write_text(json.dumps({'cases':cases},indent=2)+'\n')
PY
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2 PYTHONPATH="$PWD:$exp:/eval/fine-tuning-suite/sophon-voice/receipts/native-voice-grain.sxl5Bi/metrics-deps"
source "$voice_exp/native_affect_scoring_assets.sh";verify_affect_scoring_assets > "$q/scoring-assets.log"
obs words status=running done=0 "total=$count" "resources=cpu,path:$q" 'log=Only the 144 distinct new context recordings need independent exact caller-word recognition. All prior source recognizer results stay archived.'
touch "$q/whisper.log"
.venv-test/bin/python -u "$voice_exp/shard_playback_word_audit.py" --workers 2 --catalog "$q/whisper-input.json" --catalog-sha256 "$(sha256sum "$q/whisper-input.json"|cut -d' ' -f1)" --asr "$asr" --asr-sha256 "$asr_sha" --out "$q/whisper.json" > "$q/whisper.log" 2>&1 &
worker=$!;while kill -0 "$worker" 2>/dev/null;do n=$(awk -F'[ /]' '/Whisper recordings/{v=$3}END{print v+0}' "$q/whisper.log");obs words "done=$n";sleep 5;done;wait "$worker"
.venv-test/bin/python "$exp/extend_conversational_affect_selection.py" merge --source "$source_receipt" --source-sha256 "$(sha256sum "$source_receipt/lexical-evidence.sha256"|cut -d' ' -f1)" --out "$q" --dialogue "$exp/affect_selection_conversation_extension.tsv" > "$q/merge.log" 2>&1
obs words status=done "done=$count" "total=$count" "log=$(cat "$q/merge.log"); prior exact caller recognition retained."
part=coverage
obs coverage status=running done=0 total=1 'log=Preserve original expressive and action context corpus, quantify newly admitted varied expressive conversational families.'
.venv-test/bin/python - "$q/admitted" <<'PY' > "$q/coverage.log"
import json,sys
from pathlib import Path
from collections import Counter
p=Path(sys.argv[1]);r=json.load(open(p/'registration.json'))['rows'];allowed=set(json.load(open(p/'lexical-admission.json'))['accepted']);a=[row for row in r if row['id'] in allowed];print(json.dumps({'all_actual_admitted':len(a),'expressive_conversations_by_partition':Counter(row['partition'] for row in a if row['style']!='neutral' and row['mode']=='conversation'),'admitted_by_partition':Counter(row['partition'] for row in a)}))
PY
sha256sum "$q/inputs.sha256" "$q/"{registration.json,requests.json,whisper-input.json,whisper.json,admitted/lexical-evidence.sha256,coverage.log,released.json} > "$q/evidence.sha256"
obs coverage status=done done=1 total=1 "log=$(cat "$q/coverage.log"); independent contextual model fitting and held evaluation pending."
