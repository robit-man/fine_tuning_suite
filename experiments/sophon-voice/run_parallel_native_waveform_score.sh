#!/usr/bin/env bash
# Evaluate disjoint tail shards on CPU while the original full scorer runs.
set -Eeuo pipefail
umask 077
cd /work/fine_tuning_suite
q=$1;teacher=$2;out=$3;stage=$4;owner=$5;start=$6
exp="$PWD/experiments/sophon-voice"
obs(){ python3 -m training_suite.observatory push "$owner" curriculum=phosphor-voice stage="$stage" kind=eval "$@" >/dev/null 2>&1 || true; }
trap 'obs status=failed "resources=cpu,path:$out" "log=Auxiliary native score shard stopped at line $LINENO; the full sequential score retains all unmeasured cases."' ERR
sha256sum --strict --status -c "$out/inputs.sha256" "$q/render-evidence.sha256" "$teacher/evidence.sha256"
total=$(( $(jq '.rows|length' "$q/registration.json") - start ))
spk=/eval/fine-tuning-suite/sophon-voice/receipts/expressive-controls.Ikt529/whole-delivery-fit/matched-esd-four-affects.w3pL6w/esd-effort-source-expansion.YZpD4Q/codec-alignment.8aQqVU/contextual-affect-dynamics.IUK3Lx/speaker-identity-supervision.kT1w0s
ecapa=/eval/speech-to-speech/cache/huggingface/hub/models--speechbrain--spkrec-ecapa-voxceleb/snapshots/0f99f2d0ebe89ac095bcc5903c4dd8f72b367286
export CUDA_VISIBLE_DEVICES='' PYTHONPATH="$spk/current-library:$spk/dependencies:$PWD:$exp:/eval/fine-tuning-suite/sophon-omni-native/dependencies/native-runtime:/eval/fine-tuning-suite/sophon-voice/receipts/native-voice-grain.sxl5Bi/metrics-deps" OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 FTS_NO_AUTO_INSTALL=1
native=/eval/speech-to-speech/environments/sophon-32b-e2e/.venv/bin/python
common=(--root "$q" --out "$out" --teacher "$teacher" --speaker-manifest "$spk/teacher.json" --scorer "$exp/qualify_native_hift_context_correction.py")
obs status=running done=0 "total=$total" "resources=cpu,path:$out" 'log=Register disjoint auxiliary native actual PCM scoring shards. Full parent prefix remains active.'
.venv-test/bin/python "$exp/parallel_native_waveform_score.py" register "${common[@]}" --start "$start" --workers 3 > "$out/register.log" 2>&1
touch "$out/run.log"
.venv-test/bin/python -u "$exp/parallel_native_waveform_score.py" run "${common[@]}" --native "$native" --deps "$PWD/.venv-test/lib/python3.12/site-packages" --speaker-teacher "$ecapa" --threads 2 > "$out/run.log" 2>&1 &
worker=$!
while kill -0 "$worker" 2>/dev/null;do n=$(awk -F'[ /]' '/^rebound /{v=$2}END{print v+0}' "$out/run.log");obs "done=$n";sleep 5;done
code=0;wait "$worker" || code=$?
((code==0))
obs status=done "done=$total" "total=$total" 'log=All exact auxiliary native waveform score records verified and rebound to full run; parent aggregates the original complete denominator.'
