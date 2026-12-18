#!/usr/bin/env bash
# Collect the remaining held history family with an isolated original Talker.
set -Eeuo pipefail
umask 077
cd /work/fine_tuning_suite
q=$1;source=$2;history=$3;dependency=$4
exp="$PWD/experiments/phosphor-prism";voice_exp="$PWD/experiments/sophon-voice"
owner=phosphor-voice-contextual-history-held-completion;stage=parity-contextual-history-held-completion;part=capture
obs(){ local name=$1;shift;python3 -m training_suite.observatory push "$owner-$name" curriculum=phosphor-voice stage="$stage" kind=eval "$@" >/dev/null 2>&1 || true; }
trap 'obs "$part" status=failed "log=Held history source completion stopped line $LINENO; previous independent attempts retained."' ERR
sha256sum --strict --status -c "$q/inputs.sha256"
model_source=$(cat "$history/model-source.path")
obs capture status=waiting done=0 total=1 "resources=path:$q" 'log=Prospective held-only final caller request registered. Await native acoustic fit scope release.'
while [[ ! -s "$dependency/released.json" ]];do
    state=$(systemctl --user show phosphor-voice-native-hift-source-conv-pre.service -p ActiveState --value 2>/dev/null || true)
    case "$state" in inactive|failed) break;;esac
    sleep 5
done
until docker gpu discover > "$q/broker-before.json" && place=$(python3 -m training_suite.observatory fit --want 8500 --floor 7500 --gpus 1 --shell);do
    obs capture status=waiting 'log=Await broker budget for a brief held-caller source capture.';sleep 20
done
eval "$place"
printf '\n## %s · Complete final held history family\n\n- Requesting %s MiB GPU%s for one newly registered held strong-sigh caller utterance using the original held caller voice. Expected 1–3 minutes; all other scopes retained.\n' "$(date '+%F %R %Z')" "$FIT_MIB" "$FIT_INDEX" >> /work/chat/gpu-use.md
obs capture status=running "resources=gpu:$FIT_INDEX,lease:$owner,path:$q" 'log=Original native Talker, held omni-male voice, actual single final caller recording.'
docker gpu run --owner "$owner" --gpu "$FIT_UUID" --vram-mib "$FIT_MIB" --ttl 120 --expected-duration 180 --ready-timeout 180 --ready-command "test -s $q/ready" --justification 'Complete separate-validation strong-sigh history family through original Talker and independent word audit' -- \
    /bin/bash -c '
        set -Eeuo pipefail
        q=$1;history=$2;model_source=$3;budget=$4;exp=$5
        printf "%s\n" "$$" > "$q/worker.pid"
        sha256sum --strict --status -c "$model_source/model-evidence.sha256"
        export PYTHONPATH="$PWD:$exp" SOPHON_MODEL_DIR="$model_source/model" S220_SLOTS=1 S220_KVC_WARM=0 S220_AD_GRAPH=0 S220_HIFT_GRAPH=0 S220_PREP_WARM=0 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=3 T32_LOG="$q/talker-trace.jsonl"
        worker="$PWD/runs/sophon-omni-native/intake/sophon/sophon_expressive/talker220_server.py"
        printf "5773ee9fb78709e34bd3b9b5574fa1f49010445c1a7f3cc3012c908f83336f93  %s\n" "$worker" | sha256sum --strict -c
        port=$(.venv-test/bin/python -c "import socket;s=socket.socket();s.bind((\"127.0.0.1\",0));print(s.getsockname()[1]);s.close()")
        /eval/speech-to-speech/environments/sophon-32b-e2e/.venv/bin/python "$exp/serve_pinned_caller_talker.py" --model-source "$model_source" --worker "$worker" --memory-mib "$budget" --port "$port" > "$q/talker.log" 2>&1 &
        pid=$!;trap '"'"'kill -TERM "$pid" 2>/dev/null || true;wait "$pid" 2>/dev/null || true'"'"' EXIT
        for n in $(seq 1 120);do
            if curl --noproxy "*" --fail --silent --max-time 2 "http://127.0.0.1:$port/health" > "$q/ready.tmp" && jq -e .ok "$q/ready.tmp" >/dev/null;then mv "$q/ready.tmp" "$q/ready";break;fi
            kill -0 "$pid";sleep 1
        done
        test -s "$q/ready"
        .venv-test/bin/python -u "$exp/prepare_contextual_history_alignment.py" capture --out "$q" --voice-map "$history/voice-map.json" --worker-url "ws://127.0.0.1:$port/tts"
    ' _ "$q" "$history" "$model_source" "$FIT_MIB" "$exp" > "$q/capture.log" 2>&1 &
worker=$!;code=0;wait "$worker" || code=$?
if [[ -s "$q/worker.pid" ]];then python3 -m training_suite.observatory.release_gpu_scope --owner "$owner" --gpu "$FIT_UUID" --worker-pid "$(cat "$q/worker.pid")" --out "$q/released.json" > "$q/release.log" 2>&1;fi
printf '\n- %s: final held caller source capture exit %s; verified GPU release.\n' "$(date '+%H:%M %Z')" "$code" >> /work/chat/gpu-use.md
((code==0))
obs capture status=done done=1 total=1 "resources=path:$q" 'log=Actual isolated original held caller utterance captured; GPU released.'
part=words
python3 - "$q" <<'PY'
import json,sys
from pathlib import Path
p=Path(sys.argv[1]);row,=json.load(open(p/'requests.json'))['rows'];assert row['status']=='captured'
case={'id':row['id'],'file':str(Path(row['file']).relative_to(p)),'text':row['request'],'waveform_sha256':row['sha256'],'samples':row['samples'],'sample_rate_hz':16000,'language':'en','max_arrival_gap_ms':None}
(p/'whisper-input.json').write_text(json.dumps({'cases':[case]},indent=2)+'\n')
PY
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2 PYTHONPATH="$PWD:$exp:/eval/fine-tuning-suite/sophon-voice/receipts/native-voice-grain.sxl5Bi/metrics-deps"
source "$voice_exp/native_affect_scoring_assets.sh";verify_affect_scoring_assets > "$q/scoring-assets.log"
obs words status=running done=0 total=1 "resources=cpu,path:$q" 'log=Independent pinned original caller word recognition.'
.venv-test/bin/python -u "$voice_exp/shard_playback_word_audit.py" --workers 1 --catalog "$q/whisper-input.json" --catalog-sha256 "$(sha256sum "$q/whisper-input.json"|cut -d' ' -f1)" --asr "$asr" --asr-sha256 "$asr_sha" --out "$q/whisper.json" > "$q/whisper.log" 2>&1
.venv-test/bin/python "$exp/prepare_contextual_history_alignment.py" admit --out "$q" > "$q/admission.log"
.venv-test/bin/python "$exp/replace_history_caller_sources.py" merge --source "$source" --source-sha256 "$(sha256sum "$source/lexical-evidence.sha256"|cut -d' ' -f1)" --out "$q" --replacement-evidence-sha256 "$(sha256sum "$q/lexical-evidence.sha256"|cut -d' ' -f1)" > "$q/merge.log"
sha256sum "$q/"{inputs.sha256,registration.json,requests.json,whisper-input.json,whisper.json,lexical-evidence.sha256,merge.log,released.json} "$q/admitted/lexical-evidence.sha256" > "$q/evidence.sha256"
accepted=$(jq '.accepted_families' "$q/merge.log");status=done;if ((accepted!=108));then status=failed;fi
obs words "status=$status" done=1 total=1 "log=$(cat "$q/merge.log"); prior approved held recordings and original source misses preserved."
