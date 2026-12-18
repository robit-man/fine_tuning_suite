#!/usr/bin/env bash
# Qualify actual full-band trained weights; refresh exact recognition evidence after rendering.
set -Eeuo pipefail
umask 077
cd /work/fine_tuning_suite
root=$1;fit=$2;source=$3;texture=$4;teacher=$5;previous=$6
exp="$PWD/experiments/sophon-voice";stage=parity-native-hift-waveform-qualification;prefix=phosphor-voice-native-hift-waveform-qualification
q="$root/qualification";archive="$root/recognition-archive";part=register
obs(){ local name=$1;shift;python3 -m training_suite.observatory push "$prefix-$name" curriculum=phosphor-voice stage="$stage" "$@" >/dev/null 2>&1 || true; }
trap 'obs "$part" status=failed "resources=path:$root" "log=Native full-band waveform qualification stopped at line $LINENO; preserve all current candidate and recognition evidence."' ERR
sha256sum --strict --status -c "$root/inputs.sha256"
obs register kind=dataset status=waiting done=0 total=1 "resources=path:$root" 'log=Await actual full-corpus continuous waveform optimizer before the three predeclared strengths are rendered.'
while [[ ! -s "$fit/evidence.sha256" ]];do
    state=$(systemctl --user show phosphor-voice-native-hift-waveform-texture-fit.service -p ActiveState --value 2>/dev/null || true)
    case "$state" in inactive|failed) test -s "$fit/evidence.sha256";;esac
    sleep 30
done
sha256sum --strict --status -c "$root/inputs.sha256" "$fit/evidence.sha256" "$texture/evidence.sha256"
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2 PYTHONPATH="$PWD:$exp"
obs register kind=dataset status=running 'log=Pin the completed actual waveform fit and all three prospective native emitted strengths.'
.venv-test/bin/python "$exp/qualify_native_hift_context_correction.py" register --fit "$fit" --source-fit "$source" --out "$q" > "$root/qualification-register.log" 2>&1
sha256sum "$q/registration.json" "$exp/run_native_hift_context_candidate_render.sh" "$exp/run_native_hift_context_score.sh" "$exp/qualify_native_hift_context_correction.py" "$PWD/training_suite/training/sophon_voice/native_hift_context.py" "$fit/evidence.sha256" "$source/evidence.sha256" "$teacher/evidence.sha256" > "$q/inputs.sha256"
obs register status=done done=1 total=1 'log=Actual waveform-trained checkpoint and complete original source roster pinned.'
part=render
/bin/bash "$exp/run_native_hift_context_candidate_render.sh" "$q" "$stage" "$prefix" > "$root/render-supervisor.log" 2>&1
part=validate
obs validate kind=eval status=waiting done=0 total=767 'log=GPU capture complete. Resolve all exact previously completed CPU recognition records immediately before scoring.'
.venv-test/bin/python "$exp/prepare_native_texture_recognition_archive.py" --teacher "$teacher" --previous "$previous" --out "$archive" > "$root/recognition-archive.log" 2>&1
sha256sum "$q/render-evidence.sha256" "$archive/evidence.sha256" "$exp/prepare_native_texture_recognition_archive.py" > "$q/score-inputs.sha256"
sha256sum --strict --status -c "$q/score-inputs.sha256"
/bin/bash "$exp/run_native_hift_context_score.sh" "$q" "$archive" "$stage" "$prefix" > "$root/qualification-supervisor.log" 2>&1
part=texture
/bin/bash "$exp/run_native_waveform_texture_score.sh" "$q" "$texture" "$stage" "$prefix-texture" phosphor-voice-native-hift-waveform-qualification.service > "$root/texture-supervisor.log" 2>&1
sha256sum "$root/inputs.sha256" "$q/evidence.sha256" "$q/score-inputs.sha256" "$q/texture-evidence.sha256" "$archive/evidence.sha256" > "$root/evidence.sha256"
