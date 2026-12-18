#!/usr/bin/env bash
# Audit actual emitted fitted PCM while independent recognition proceeds.
set -Eeuo pipefail
umask 077
cd /work/fine_tuning_suite
q=$1;texture=$2;out=$3;stage=$4;owner=$5;supervisor=$6
exp="$PWD/experiments/sophon-voice"
obs(){ python3 -m training_suite.observatory push "$owner" curriculum=phosphor-voice stage="$stage" kind=eval "$@" >/dev/null 2>&1 || true; }
trap 'obs status=failed "resources=path:$out" "log=Native emitted waveform objective audit stopped at line $LINENO; preserved completed measurement records."' ERR
total=$(jq '.rows|length' "$q/registration.json")
obs status=waiting done=0 "total=$total" "resources=path:$out" 'log=Await exact complete native PCM capture before decomposing measured phase and voiced/unvoiced spectral errors.'
while [[ ! -s "$q/render-evidence.sha256" ]];do
    state=$(systemctl --user show "$supervisor" -p ActiveState --value 2>/dev/null || true)
    case "$state" in inactive|failed) test -s "$q/render-evidence.sha256";;esac
    sleep 10
done
sha256sum --strict --status -c "$out/inputs.sha256" "$q/render-evidence.sha256" "$texture/evidence.sha256"
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2 PYTHONPATH="$PWD:$exp:/eval/fine-tuning-suite/sophon-voice/receipts/native-voice-grain.sxl5Bi/metrics-deps"
obs status=running done=0 "total=$total" "resources=cpu,path:$out" 'log=Compute actual source residual projections and separate voicing/frequency texture errors on the native emitted waveforms. No recognizer work repeated.'
touch "$out/audit.log"
.venv-test/bin/python -u "$exp/audit_native_waveform_objective.py" --root "$q" --texture "$texture" --out "$out" > "$out/audit.log" 2>&1 &
worker=$!
while kill -0 "$worker" 2>/dev/null;do n=$(awk -F'[ /]' '/^case /{v=$2}END{print v+0}' "$out/audit.log");obs "done=$n";sleep 5;done
code=0;wait "$worker" || code=$?
((code==0))
sha256sum "$out/inputs.sha256" "$q/render-evidence.sha256" "$out/objective-audit.json" > "$out/evidence.sha256"
obs status=done "done=$total" "total=$total" 'log=Full emitted fitting objective attribution complete. Independent native PCM, held and listener qualification remain separate.'
