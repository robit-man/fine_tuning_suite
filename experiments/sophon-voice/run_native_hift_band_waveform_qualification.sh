#!/usr/bin/env bash
# Capture actual trained native PCM and reuse exact completed recognition records.
set -Eeuo pipefail
umask 077
cd /work/fine_tuning_suite
root=$1;fit=$2;source=$3;texture=$4;teacher=$5;previous_feature=$6;previous_waveform=$7;previous_balanced=$8;previous_supported=$9
exp="$PWD/experiments/sophon-voice";stage=parity-native-hift-band-waveform-qualification;prefix=phosphor-voice-native-hift-band-qualification
q="$root/qualification";archive="$root/recognition-archive";part=register
obs(){ local name=$1;shift;python3 -m training_suite.observatory push "$prefix-$name" curriculum=phosphor-voice stage="$stage" "$@" >/dev/null 2>&1 || true; }
trap 'obs "$part" status=failed "resources=path:$root" "log=Multiobjective native waveform qualification stopped at line $LINENO; actual evidence preserved."' ERR
sha256sum --strict --status -c "$root/inputs.sha256"
obs register kind=dataset status=waiting done=0 total=1 "resources=path:$root" 'log=Await completed actual full-corpus native multiobjective continuation checkpoint.'
while [[ ! -s "$fit/evidence.sha256" ]];do
    state=$(systemctl --user show phosphor-voice-native-hift-band-waveform-fit.service -p ActiveState --value 2>/dev/null || true)
    case "$state" in inactive|failed) test -s "$fit/evidence.sha256";;esac
    sleep 30
done
sha256sum --strict --status -c "$root/inputs.sha256" "$fit/evidence.sha256" "$texture/evidence.sha256"
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2 PYTHONPATH="$PWD:$exp"
obs register kind=dataset status=running 'log=Pin complete actual native multiobjective checkpoint and all three prospective candidate strengths.'
.venv-test/bin/python "$exp/qualify_native_hift_context_correction.py" register --fit "$fit" --source-fit "$source" --out "$q" > "$root/qualification-register.log" 2>&1
sha256sum "$q/registration.json" "$exp/run_native_hift_context_candidate_render.sh" "$exp/run_native_hift_context_score.sh" "$exp/qualify_native_hift_context_correction.py" "$PWD/training_suite/training/sophon_voice/native_hift_context.py" "$fit/evidence.sha256" "$source/evidence.sha256" "$teacher/evidence.sha256" > "$q/inputs.sha256"
obs register status=done done=1 total=1 'log=Complete actual prior fit, native checkpoint and original fitting roster pinned.'
part=render
/bin/bash "$exp/run_native_hift_context_candidate_render.sh" "$q" "$stage" "$prefix" > "$root/render-supervisor.log" 2>&1
part=validate
obs validate kind=eval status=waiting done=0 total=767 'log=Actual capture complete. Resolve original exact prior CPU recognition records from all completed native candidate qualification journals.'
.venv-test/bin/python "$exp/prepare_native_texture_recognition_archive.py" --teacher "$teacher" --previous "$previous_feature" --previous "$previous_waveform" --previous "$previous_balanced" --previous "$previous_supported" --out "$archive" > "$root/recognition-archive.log" 2>&1
sha256sum "$q/render-evidence.sha256" "$archive/evidence.sha256" "$exp/prepare_native_texture_recognition_archive.py" > "$q/score-inputs.sha256"
sha256sum --strict --status -c "$q/score-inputs.sha256"
parallel="$root/parallel-score";objective="$root/objective-audit"
mkdir -p "$parallel" "$objective" "$q/scored-cases"
sha256sum "$q/render-evidence.sha256" "$archive/evidence.sha256" "$exp/parallel_native_waveform_score.py" "$exp/run_parallel_native_waveform_score.sh" "$exp/qualify_native_hift_context_correction.py" > "$parallel/inputs.sha256"
sha256sum "$q/render-evidence.sha256" "$texture/evidence.sha256" "$exp/audit_native_waveform_objective.py" "$exp/run_native_waveform_objective_audit.sh" > "$objective/inputs.sha256"
/bin/bash "$exp/run_parallel_native_waveform_score.sh" "$q" "$archive" "$parallel" "$stage" "$prefix-parallel-score" 250 > "$root/parallel-supervisor.log" 2>&1 &
parallel_pid=$!
/bin/bash "$exp/run_native_waveform_objective_audit.sh" "$q" "$texture" "$objective" "$stage" "$prefix-objective" phosphor-voice-native-hift-band-qualification.service > "$root/objective-supervisor.log" 2>&1 &
objective_pid=$!
/bin/bash "$exp/run_native_hift_context_score.sh" "$q" "$archive" "$stage" "$prefix" > "$root/qualification-supervisor.log" 2>&1
if ! wait "$parallel_pid";then
    obs parallel-score status=failed 'log=Auxiliary scoring stopped; complete parent sequential evidence retained.'
fi
if ! wait "$objective_pid";then
    obs objective status=failed 'log=Auxiliary source attribution stopped; complete parent independent gates proceed.'
fi
part=texture
/bin/bash "$exp/run_native_waveform_texture_score.sh" "$q" "$texture" "$stage" "$prefix-texture" phosphor-voice-native-hift-band-qualification.service > "$root/texture-supervisor.log" 2>&1
sha256sum "$root/inputs.sha256" "$q/evidence.sha256" "$q/score-inputs.sha256" "$q/texture-evidence.sha256" "$archive/evidence.sha256" > "$root/evidence.sha256"
