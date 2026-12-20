#!/usr/bin/env bash
set -Eeuo pipefail
umask 077
cd /work/fine_tuning_suite
texture=$1;out=$2;stage=parity-native-hift-supported-waveform-fit;owner=phosphor-voice-native-hift-supported-targets
exp="$PWD/experiments/sophon-voice"
obs(){ python3 -m training_suite.observatory push "$owner" curriculum=phosphor-voice stage="$stage" kind=dataset "$@" >/dev/null 2>&1 || true; }
trap 'obs status=failed "resources=path:$out" "log=Actual source bandwidth target extraction stopped at line $LINENO; preserve completed measurements."' ERR
sha256sum --strict --status -c "$out/inputs.sha256" "$texture/evidence.sha256"
total=$(jq '.rows|length' "$texture/registration.json")
obs status=running done=0 "total=$total" "resources=cpu,path:$out" 'log=Measure genuine source cutoff and supported spectrum on every admitted original waveform; exact original high-band preservation target for limited sources.'
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2 PYTHONPATH="$PWD:$exp:/eval/fine-tuning-suite/sophon-voice/receipts/native-voice-grain.sxl5Bi/metrics-deps"
touch "$out/capture.log"
.venv-test/bin/python -u "$exp/prepare_native_supported_texture_targets.py" --texture "$texture" --out "$out" > "$out/capture.log" 2>&1 &
worker=$!
while kill -0 "$worker" 2>/dev/null;do n=$(awk -F'[ /]' '/^case /{v=$2}END{print v+0}' "$out/capture.log");obs "done=$n";sleep 5;done
code=0;wait "$worker" || code=$?
((code==0))
sha256sum "$out/inputs.sha256" "$texture/evidence.sha256" "$out/targets.json" > "$out/evidence.sha256"
obs status=done "done=$total" "total=$total" 'log=Full authentic fitting source bandwidth evidence and complementary original texture targets pinned. Original independent evaluation gates unchanged.'
