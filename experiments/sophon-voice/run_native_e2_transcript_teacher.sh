#!/usr/bin/env bash
# Acquire a pinned training-only transcript teacher and evaluate actual fitting PCM.
set -Eeuo pipefail
umask 077
cd /work/fine_tuning_suite
q=$1
fit=$2
foundation=$3
coherent=$4
exp="$PWD/experiments/sophon-voice"
prefix=phosphor-voice-native-e2-transcript-teacher
stage=parity-native-e2-transcript-teacher
part=assets
obs(){ local name=$1; shift; python3 -m training_suite.observatory push "$prefix-$name" curriculum=phosphor-voice stage="$stage" kind=eval "$@" >/dev/null 2>&1 || true; }
trap 'obs "$part" status=failed "resources=cpu,path:$q" "log=Training transcript teacher stopped line $LINENO; preserve download and actual measurement receipt."' ERR
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=4 PYTHONPATH="$PWD:$exp"
sha256sum --strict --status -c "$q/inputs.sha256"
obs assets status=running done=0 total=6 "resources=path:$q" 'log=Acquire pinned independent HuBERT only for true fitting transcript supervision; existing evaluation word clocks stay fixed.'
touch "$q/fetch.log"
.venv-test/bin/python -u "$exp/prepare_native_e2_transcript_teacher.py" fetch --root "$q" > "$q/fetch.log" 2>&1 &
pid=$!
while kill -0 "$pid" 2>/dev/null; do
    count=$(awk -F'[ /]' '/^asset /{v=$2}END{print v+0}' "$q/fetch.log")
    obs assets "done=$count"
    sleep 5
done
wait "$pid"
obs assets status=done done=6 total=6 'log=Exact pinned model and tokenizer assets acquired; distinct training teacher receipt sealed.'
part=measure
count=$(jq '.rows|length' "$fit/registration.json")
obs measure status=running done=0 "total=$count" "resources=cpu,path:$q" 'log=Actual authentic speaker-matched fitting sources and exact approved fitting PCM. Recognizer support for written source transcript and candidate lexical errors; no held rows.'
touch "$q/measure.log"
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 .venv-test/bin/python -u "$exp/prepare_native_e2_transcript_teacher.py" measure --root "$q" --fit "$fit" --foundation "$foundation" --coherent-audit "$coherent" > "$q/measure.log" 2>&1 &
pid=$!
while kill -0 "$pid" 2>/dev/null; do
    n=$(awk -F'[ /]' '/^measure /{v=$2}END{print v+0}' "$q/measure.log")
    obs measure "done=$n"
    sleep 5
done
wait "$pid"
sha256sum "$q/inputs.sha256" "$q/teacher.json" "$q/measurement.json" > "$q/evidence.sha256"
obs measure status=done "done=$count" "total=$count" "log=$(jq -c '.summary' "$q/measurement.json")"
