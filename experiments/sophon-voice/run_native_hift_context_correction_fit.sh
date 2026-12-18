#!/usr/bin/env bash
# Fit the prospectively registered acoustic feature correction on CPU.
set -Eeuo pipefail
umask 077
cd /work/fine_tuning_suite
q=$1
workflow=$2
stage=$3
exp="$PWD/experiments/sophon-voice"
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$PWD:$exp"
obs(){ python3 -m training_suite.observatory push "$workflow" curriculum=phosphor-voice stage="$stage" kind=train "$@" >/dev/null 2>&1 || true; }
trap 'obs status=failed "resources=path:$q" "log=Actual native acoustic feature fit stopped at line $LINENO; see fit.log."' ERR
sha256sum --strict --status -c "$q/inputs.sha256"
epochs=$(jq '.epochs' "$q/registration.json")
obs status=running done=0 "total=$epochs" "resources=cpu,path:$q" 'log=Actual native context correction optimizer; original window features, balanced source and native rehearsal targets.'
touch "$q/fit.log"
.venv-test/bin/python -u "$exp/fit_native_hift_context_correction.py" fit --out "$q" --plan-sha256 "$(sha256sum "$q/registration.json"|cut -d' ' -f1)" > "$q/fit.log" 2>&1 &
worker=$!
printf '%s\n' "$worker" > "$q/worker.pid"
while kill -0 "$worker" 2>/dev/null;do
    count=$(awk -F'[ /]' '/^epoch /{v=$2}END{print v+0}' "$q/fit.log")
    obs "done=$count"
    sleep 5
done
code=0;wait "$worker" || code=$?
((code==0))
sha256sum "$q/"{registration.json,inputs.sha256,fit.json,context-correction.safetensors} > "$q/evidence.sha256"
obs status=done "done=$epochs" "total=$epochs" 'log=Completed actual feature optimizer. Learned context checkpoint and full fitting feature denominator pinned; native PCM qualification follows.'
