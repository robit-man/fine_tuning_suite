#!/usr/bin/env bash
# Measure the actual native fitting candidate grain and coherent phase gates.
set -Eeuo pipefail
umask 077
cd /work/fine_tuning_suite
q=$1;texture=$2;stage=$3;owner=$4;supervisor=$5
exp="$PWD/experiments/sophon-voice"
obs(){ python3 -m training_suite.observatory push "$owner" curriculum=phosphor-voice stage="$stage" kind=eval "$@" >/dev/null 2>&1 || true; }
trap 'obs status=failed "resources=path:$q" "log=Actual native source texture score stopped at line $LINENO; retain all case records."' ERR
obs status=waiting done=0 total=767 "resources=path:$q" 'log=Await complete actual native PCM word, pitch, phase and identity qualification before matched-source texture gate.'
while [[ ! -s "$q/evidence.sha256" ]];do
    state=$(systemctl --user show "$supervisor" -p ActiveState --value 2>/dev/null || true)
    case "$state" in inactive|failed) test -s "$q/evidence.sha256";;esac
    sleep 20
done
sha256sum --strict --status -c "$q/evidence.sha256" "$texture/evidence.sha256"
total=$(jq '.rows|length' "$q/registration.json")
obs status=running done=0 "total=$total" "resources=cpu,path:$q" 'log=Actual multiresolution matched-source texture, stable periodicity and independent Praat HNR error on all emitted candidate PCM.'
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 PYTHONPATH="$PWD:$exp:/eval/fine-tuning-suite/sophon-voice/receipts/native-voice-grain.sxl5Bi/metrics-deps"
touch "$q/texture-score.log"
.venv-test/bin/python -u "$exp/score_native_waveform_texture_candidates.py" --root "$q" --texture "$texture" > "$q/texture-score.log" 2>&1 &
worker=$!
while kill -0 "$worker" 2>/dev/null;do n=$(awk -F'[ /]' '/^texture /{v=$2}END{print v+0}' "$q/texture-score.log");obs "done=$n";sleep 5;done
code=0;wait "$worker" || code=$?
((code==0))
sha256sum "$q/evidence.sha256" "$texture/evidence.sha256" "$exp/score_native_waveform_texture_candidates.py" "$PWD/training_suite/training/sophon_voice/native_texture_loss.py" "$q/texture-decision.json" > "$q/texture-evidence.sha256"
if jq -e '.selected_candidate!=null' "$q/texture-decision.json" >/dev/null;then obs status=done "done=$total" "total=$total" 'log=Actual native fitting PCM and measured source texture gates passed; independent held and perceptual qualification remain.'
else obs status=failed "done=$total" "total=$total" 'log=Complete actual source texture comparison; no candidate satisfies all fitting PCM and texture gates. Preserve evidence and continue training.';fi
