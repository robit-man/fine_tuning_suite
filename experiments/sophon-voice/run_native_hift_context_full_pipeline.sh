#!/usr/bin/env bash
# Continue the learned context correction across the complete admitted fitting corpus.
set -Eeuo pipefail
umask 077
cd /work/fine_tuning_suite
root=$1;capture=$2;source_fit=$3;teacher=$4
exp="$PWD/experiments/sophon-voice"
stage=parity-native-hift-context-full
prefix=phosphor-voice-native-hift-context-full
fit="$root/fit";qualification="$root/qualification"
part=register
obs(){ local name=$1;shift;python3 -m training_suite.observatory push "$prefix-$name" curriculum=phosphor-voice stage="$stage" "$@" >/dev/null 2>&1 || true; }
trap 'obs "$part" status=failed "resources=path:$root" "log=Full native context correction workflow stopped at line $LINENO; original fitting evidence retained."' ERR
sha256sum --strict --status -c "$root/inputs.sha256"
obs register kind=dataset status=waiting done=0 total=1 "resources=path:$root" 'log=Await completed exact original fitting source feature capture and GPU release.'
while [[ ! -s "$capture/evidence.sha256" ]];do
    state=$(systemctl --user show phosphor-voice-native-hift-expanded-source-features.service -p ActiveState --value 2>/dev/null || true)
    case "$state" in inactive|failed) test -s "$capture/evidence.sha256";;esac
    sleep 30
done
sha256sum --strict --status -c "$root/inputs.sha256" "$capture/evidence.sha256"
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2
export PYTHONPATH="$PWD:$exp"
obs register kind=dataset status=running 'log=Register all completed authentic fitting features against their exact prospective roster; original protected sources excluded.'
.venv-test/bin/python "$exp/fit_native_hift_context_correction.py" register --capture "$capture" --roster "$capture/registration.json" --out "$fit" > "$root/fit-register.log" 2>&1
sha256sum "$fit/registration.json" "$exp/fit_native_hift_context_correction.py" "$PWD/training_suite/training/sophon_voice/native_hift_context.py" "$capture/evidence.sha256" > "$fit/inputs.sha256"
obs register status=done done=1 total=1 'log=Complete expanded fitting-only native source/PCM/mel features verified.'
part=fit
/bin/bash "$exp/run_native_hift_context_correction_fit.sh" "$fit" "$prefix-fit" "$stage" > "$root/fit-supervisor.log" 2>&1
part=validate-register
obs validate-register kind=dataset status=running done=0 total=1 "resources=cpu,path:$root" 'log=Freeze actual full-corpus learned context checkpoint and both prospective native candidate strengths.'
.venv-test/bin/python "$exp/qualify_native_hift_context_correction.py" register --fit "$fit" --source-fit "$source_fit" --out "$qualification" > "$root/qualification-register.log" 2>&1
sha256sum "$qualification/registration.json" "$exp/run_native_hift_context_correction_qualification.sh" "$exp/run_native_hift_context_score.sh" "$exp/qualify_native_hift_context_correction.py" "$PWD/training_suite/training/sophon_voice/native_hift_context.py" "$fit/evidence.sha256" "$source_fit/evidence.sha256" "$teacher/evidence.sha256" > "$qualification/inputs.sha256"
obs validate-register status=done done=1 total=1 'log=Full original PCM, native pitch and two candidate renders prospectively registered.'
part=render
/bin/bash "$exp/run_native_hift_context_correction_qualification.sh" "$qualification" "$teacher" "$stage" "$prefix" > "$root/qualification-supervisor.log" 2>&1
sha256sum "$root/inputs.sha256" "$fit/evidence.sha256" "$qualification/evidence.sha256" > "$root/evidence.sha256"
