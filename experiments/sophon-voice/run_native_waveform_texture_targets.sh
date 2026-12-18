#!/usr/bin/env bash
# Capture measured full-corpus waveform-level texture and coherent phase targets.
set -Eeuo pipefail
umask 077
cd /work/fine_tuning_suite
q=$1
exp="$PWD/experiments/sophon-voice";owner=phosphor-voice-native-waveform-texture-targets;stage=parity-native-waveform-texture-targets
obs(){ python3 -m training_suite.observatory push "$owner-capture" curriculum=phosphor-voice stage="$stage" kind=dataset "$@" >/dev/null 2>&1 || true; }
trap 'obs status=failed "resources=path:$q" "log=Native source texture target capture failed at line $LINENO; exact source/audio and completed per-case records retained."' ERR
sha256sum --strict --status -c "$q/inputs.sha256"
total=$(jq '.rows|length' "$q/registration.json")
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$PWD:$exp:/eval/fine-tuning-suite/sophon-voice/receipts/native-voice-grain.sxl5Bi/metrics-deps"
obs status=running done=0 "total=$total" "resources=cpu,path:$q" 'log=Measure authentic matched source and approved native PCM on the original frame clock. Independent pitch, voiced/unvoiced texture, periodicity and packet phase target measurements.'
touch "$q/capture.log"
.venv-test/bin/python -u "$exp/prepare_native_waveform_texture_targets.py" capture --out "$q" --plan-sha256 "$(sha256sum "$q/registration.json"|cut -d' ' -f1)" > "$q/capture.log" 2>&1 &
worker=$!;printf '%s\n' "$worker" > "$q/worker.pid"
while kill -0 "$worker" 2>/dev/null;do
    count=$(awk -F'[ /]' '/^case /{v=$2}END{print v+0}' "$q/capture.log");obs "done=$count";sleep 5
done
code=0;wait "$worker" || code=$?
((code==0))
sha256sum "$q/"{registration.json,inputs.sha256,targets.json} > "$q/evidence.sha256"
obs status=done "done=$total" "total=$total" 'log=All original fitting waveform texture targets and measured coherent source residuals recorded. Learned native waveform correction follows.'
