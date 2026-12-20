#!/usr/bin/env bash
# Freeze and evaluate the earlier fixed fitting monitor while a full fit runs.
set -Eeuo pipefail
umask 077
cd /work/fine_tuning_suite
root=$1;fit=$2;monitor=$3;source=$4;texture=$5;teacher=$6;previous_feature=$7;previous_waveform=$8;previous_supported=$9
exp="$PWD/experiments/sophon-voice";stage=parity-native-hift-band-waveform-fit;prefix=phosphor-voice-native-hift-band-interim
snapshot="$root/snapshot";q="$root/qualification";archive="$root/recognition-archive";part=register
threshold=24
total=$(jq '.rows|length' "$monitor/registration.json")
obs(){ local name=$1;shift;python3 -m training_suite.observatory push "$prefix-$name" curriculum=phosphor-voice stage="$stage" "$@" >/dev/null 2>&1 || true; }
trap 'obs "$part" kind=eval status=failed "resources=path:$root" "log=Interim actual native fitting monitor stopped at line $LINENO; preserve all evidence."' ERR
sha256sum --strict --status -c "$root/inputs.sha256"
obs register kind=dataset status=waiting done=0 total=1 "resources=path:$root" 'log=Freeze first available atomic native optimizer snapshot at or beyond matched group24. Earlier fixed76 fitting cases; no independent held input.'
while true;do
    groups=$(awk -F'[ /]' '/^group /{v=$2}END{print v+0}' "$fit/fit.log")
    if ((groups>=threshold));then break;fi
    state=$(systemctl --user show phosphor-voice-native-hift-band-waveform-fit.service -p ActiveState --value 2>/dev/null || true)
    case "$state" in inactive|failed) ((groups>=threshold));;esac
    sleep 5
done
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2 PYTHONPATH="$PWD:$exp"
obs register kind=dataset status=running 'log=Freeze exact actual intermediate weights and fixed earlier fitting monitor registration.'
.venv-test/bin/python "$exp/prepare_native_waveform_interim_monitor.py" --fit "$fit" --monitor "$monitor" --after-groups "$threshold" --out "$snapshot" > "$root/snapshot.log" 2>&1
.venv-test/bin/python "$exp/qualify_native_hift_context_correction.py" register --fit "$snapshot" --source-fit "$source" --out "$q" > "$root/qualification-register.log" 2>&1
sha256sum "$q/registration.json" "$exp/run_native_hift_context_candidate_render.sh" "$exp/run_native_hift_context_score.sh" "$exp/qualify_native_hift_context_correction.py" "$PWD/training_suite/training/sophon_voice/native_hift_context.py" "$snapshot/evidence.sha256" "$source/evidence.sha256" "$teacher/evidence.sha256" > "$q/inputs.sha256"
obs register status=done done=1 total=1 'log=Actual intermediate checkpoint pinned; fixed earlier76 fitting-only PCM monitor, full trainer remains active.'
part=render
/bin/bash "$exp/run_native_hift_context_candidate_render.sh" "$q" "$stage" "$prefix" > "$root/render-supervisor.log" 2>&1
part=validate
.venv-test/bin/python "$exp/prepare_native_texture_recognition_archive.py" --teacher "$teacher" --previous "$previous_feature" --previous "$previous_waveform" --previous "$previous_supported" --previous "$monitor" --out "$archive" > "$root/recognition-archive.log" 2>&1
sha256sum "$q/render-evidence.sha256" "$archive/evidence.sha256" "$exp/prepare_native_texture_recognition_archive.py" > "$q/score-inputs.sha256"
/bin/bash "$exp/run_native_hift_context_score.sh" "$q" "$archive" "$stage" "$prefix" > "$root/qualification-supervisor.log" 2>&1
part=texture
obs texture kind=eval status=running done=0 "total=$total" "resources=cpu,path:$q" 'log=Independent actual matched acoustic texture, stable periodicity and Praat HNR on fixed interim fitting monitor.'
export PYTHONPATH="$PYTHONPATH:/eval/fine-tuning-suite/sophon-voice/receipts/native-voice-grain.sxl5Bi/metrics-deps"
touch "$q/texture-score.log"
.venv-test/bin/python -u "$exp/score_native_waveform_texture_candidates.py" --root "$q" --texture "$texture" > "$q/texture-score.log" 2>&1 &
worker=$!
while kill -0 "$worker" 2>/dev/null;do count=$(awk -F'[ /]' '/^texture /{v=$2}END{print v+0}' "$q/texture-score.log");obs texture "done=$count";sleep 5;done
code=0;wait "$worker" || code=$?
((code==0))
sha256sum "$root/inputs.sha256" "$snapshot/evidence.sha256" "$q/evidence.sha256" "$q/texture-decision.json" "$archive/evidence.sha256" > "$root/evidence.sha256"
if jq -e '.selected_candidate!=null' "$q/texture-decision.json" >/dev/null;then
    obs texture status=done "done=$total" 'log=Actual fixed interim fitting monitor passed all lexical, identity, phase, native rehearsal and texture gates. Full qualification and operator listening remain separate.'
else
    obs texture status=failed "done=$total" 'log=Interim fitting waveform monitor missed at least one actual acoustic or content criterion. Preserve measured outcomes; full optimizer continues.'
fi
