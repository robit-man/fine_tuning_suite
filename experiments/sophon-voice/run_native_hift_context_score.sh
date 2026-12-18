#!/usr/bin/env bash
# Score already captured native PCM on CPU, preserving completed case records.
set -Eeuo pipefail
umask 077
cd /work/fine_tuning_suite
q=$1;teacher=$2;stage=$3;prefix=$4
exp="$PWD/experiments/sophon-voice"
obs(){ python3 -m training_suite.observatory push "$prefix-validate" curriculum=phosphor-voice stage="$stage" kind=eval "$@" >/dev/null 2>&1 || true; }
trap 'obs status=failed "resources=path:$q" "log=Actual native context PCM scoring stopped at line $LINENO; captured audio and completed case records retained."' ERR
sha256sum --strict --status -c "$q/render-evidence.sha256"
if [[ -s "$q/score-retry-inputs.sha256" ]];then sha256sum --strict --status -c "$q/score-retry-inputs.sha256";fi
total=$(jq '.rows|length' "$q/registration.json")
pin=$(sha256sum "$q/registration.json"|cut -d' ' -f1)
spk=/eval/fine-tuning-suite/sophon-voice/receipts/expressive-controls.Ikt529/whole-delivery-fit/matched-esd-four-affects.w3pL6w/esd-effort-source-expansion.YZpD4Q/codec-alignment.8aQqVU/contextual-affect-dynamics.IUK3Lx/speaker-identity-supervision.kT1w0s
ecapa=/eval/speech-to-speech/cache/huggingface/hub/models--speechbrain--spkrec-ecapa-voxceleb/snapshots/0f99f2d0ebe89ac095bcc5903c4dd8f72b367286
export CUDA_VISIBLE_DEVICES='' PYTHONPATH="$spk/current-library:$spk/dependencies:$PWD:$exp:/eval/fine-tuning-suite/sophon-omni-native/dependencies/native-runtime:/eval/fine-tuning-suite/sophon-voice/receipts/native-voice-grain.sxl5Bi/metrics-deps" OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 FTS_NO_AUTO_INSTALL=1
native=/eval/speech-to-speech/environments/sophon-32b-e2e/.venv/bin/python
obs status=running done=0 "total=$total" "resources=cpu,path:$q" 'log=Actual training-only word recognition, paired identity and 320/160/80ms original source residuals; exact recognition evidence reused.'
touch "$q/score.log"
"$native" -u -c 'import runpy,sys;sys.path.append(sys.argv.pop(1));sys.argv.pop(0);runpy.run_path(sys.argv[0],run_name="__main__")' \
    "$PWD/.venv-test/lib/python3.12/site-packages" "$exp/qualify_native_hift_context_correction.py" score --out "$q" --plan-sha256 "$pin" \
    --teacher "$teacher" --speaker-teacher "$ecapa" --speaker-manifest "$spk/teacher.json" > "$q/score.log" 2>&1 &
worker=$!
while kill -0 "$worker" 2>/dev/null;do n=$(awk -F'[ /]' '/^score /{v=$2}END{print v+0}' "$q/score.log");obs "done=$n";sleep 5;done
code=0;wait "$worker" || code=$?
((code==0))
files=("$q/registration.json" "$q/inputs.sha256" "$q/render-evidence.sha256" "$q/decision.json")
if [[ -s "$q/score-retry-inputs.sha256" ]];then files+=("$q/score-retry-inputs.sha256");fi
sha256sum "${files[@]}" > "$q/evidence.sha256"
if jq -e '.selected_candidate!=null' "$q/decision.json" >/dev/null;then
    obs status=done "done=$total" "total=$total" 'log=Actual fitting-only native candidate passed word, pitch, identity, period and native rehearsal guards. Independent held qualification still required.'
else
    obs status=failed "done=$total" "total=$total" 'log=All actual candidates evaluated; strict fitting guard missed. Preserve all original measured results.'
fi
