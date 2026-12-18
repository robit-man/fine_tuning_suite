#!/usr/bin/env bash
# Freeze the prospectively declared context candidate after fitting qualification.
set -Eeuo pipefail
umask 077
cd /work/fine_tuning_suite
q=$1;teacher=$2;archive=$3;models=$4;ecapa=$5;speaker_assets=$6;scorer_runner=$7;supervisor=$8
exp="$PWD/experiments/sophon-voice"
arm=$(jq -r '.arm' "$q/prospective-contract.json");prefix=phosphor-voice-native-e2-acoustic-retention-$arm;stage=parity-native-e2-acoustic-retention-$arm
fit=$(jq -r '.fit' "$q/prospective-contract.json");prior=$(jq -r '.previous' "$q/prospective-contract.json");qualification=$(jq -r '.qualification' "$q/prospective-contract.json")
part=bind
obs(){ local name=$1;shift;python3 -m training_suite.observatory push "$prefix-$name" curriculum=phosphor-voice stage="$stage" kind=eval "$@" >/dev/null 2>&1 || true; }
trap 'obs "$part" status=failed "resources=path:$q" "log=Frozen native context held qualification stopped at line $LINENO; actual records preserved."' ERR
sha256sum --strict --status -c "$q/inputs.sha256"
export PYTHONPATH="$PWD:$exp:/eval/fine-tuning-suite/sophon-omni-native/dependencies/native-runtime:/eval/fine-tuning-suite/sophon-voice/receipts/native-voice-grain.sxl5Bi/metrics-deps" OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 FTS_NO_AUTO_INSTALL=1
n=$(jq '.rows|length' "$q/registration.json")
receipt="$qualification/evidence.sha256"
if jq -e '.texture_required' "$q/prospective-contract.json" >/dev/null;then receipt="$qualification/texture-evidence.sha256";fi
obs bind status=waiting done=0 total=1 "resources=path:$q" 'log=Frozen original panel excludes every fitting source, family and transcript. Await prospectively specified fitting candidate gates.'
while [[ ! -s "$receipt" ]];do
    state=$(systemctl --user show "$supervisor" -p ActiveState --value 2>/dev/null || true)
    case "$state" in inactive|failed) test -s "$receipt";;esac
    sleep 30
done
sha256sum --strict --status -c "$q/inputs.sha256" "$receipt"
if [[ ! -s "$q/qualification-contract.json" ]];then
    code=0;.venv-test/bin/python "$exp/qualify_native_hift_context_held.py" bind --root "$q" > "$q/bind.log" 2>&1 || code=$?
    if ((code==3));then obs bind status=failed done=1 total=1 'log=No actual fitting candidate passed all required waveform and texture gates. Independent held panel remains sealed for the next qualified model.';exit 0;fi
    ((code==0))
fi
sha256sum "$q/prospective-contract.json" "$q/qualification-contract.json" "$fit/evidence.sha256" "$qualification/evidence.sha256" "$receipt" > "$q/binding-evidence.sha256"
obs bind status=done done=1 total=1 'log=Actual fitting-only selected candidate and weights sealed against the prospective independent panel.'
part=render;owner=$prefix-render
obs render status=waiting "done=$((2*n))" "total=$((3*n))" "resources=path:$q" 'log=Original stock and approved production PCM controls reused; await small HiFT-only scope for independent actual native context rendering.'
until docker gpu discover > "$q/broker-before.json" && place=$(python3 -m training_suite.observatory fit --want 4000 --floor 3000 --gpus 1,2 --shell);do
    obs render status=waiting 'log=Await broker capacity for native HiFT-only production waveform replay; keep current live, training and peer scopes.';sleep 20
done
eval "$place"
printf '\n## %s · Independent native context held waveform replay\n\n- Requesting %s MiB GPU%s to reproduce %s original production PCM and render unchanged E2/F0 with fitted global native context correction; %s archived stock/approved controls. Expected 4–8m. Live, training and peer scopes retained.\n' "$(date '+%F %R %Z')" "$FIT_MIB" "$FIT_INDEX" "$n" "$((2*n))" >> /work/chat/gpu-use.md
obs render status=running "resources=gpu:$FIT_INDEX,lease:$owner,path:$q" 'log=Actual native production causal HiFT batch replay, original mel/code schedule, exact original PCM and per-case F0, candidate context correction.'
native=/eval/speech-to-speech/environments/sophon-32b-e2e/.venv/bin/python
touch "$q/render.log"
if [[ -s "$q/$arm/ready.json" ]];then mv "$q/$arm/ready.json" "$q/$arm/ready.$(date +%s).json";fi
docker gpu run --owner "$owner" --gpu "$FIT_UUID" --vram-mib "$FIT_MIB" --ttl 120 --expected-duration 480 --ready-timeout 240 --ready-command "test -s $q/$arm/ready.json" --justification 'Actual independent native production HiFT context correction held PCM and original pitch verification' -- \
    /bin/bash -c 'printf "%s\n" "$$" > "$1";shift;exec "$@"' _ "$q/worker.pid" \
    "$native" -u -c 'import runpy,sys;sys.path.append(sys.argv.pop(1));sys.argv.pop(0);runpy.run_path(sys.argv[0],run_name="__main__")' \
    "$PWD/.venv-test/lib/python3.12/site-packages" "$exp/qualify_native_hift_context_held.py" capture --root "$q" --upstream "$PWD/runs/sophon-omni-native/intake/sophon" --gpu "$FIT_UUID" --memory-mib "$((FIT_MIB-500))" > "$q/render.log" 2>&1 &
worker=$!;ready=0
while kill -0 "$worker" 2>/dev/null;do
    if [[ $ready == 0 && -s "$q/$arm/ready.json" ]];then ready=1;printf '\n- %s: independent native context held renderer ready GPU%s; actual original/zero correction replay exact.\n' "$(date '+%H:%M %Z')" "$FIT_INDEX" >> /work/chat/gpu-use.md;fi
    count=$(awk -F'[ /]' '/^render /{v=$2}END{print v+0}' "$q/render.log");obs render "done=$((2*n+count))";sleep 5
done
code=0;wait "$worker" || code=$?
if [[ -s "$q/worker.pid" ]];then python3 -m training_suite.observatory.release_gpu_scope --owner "$owner" --gpu "$FIT_UUID" --worker-pid "$(cat "$q/worker.pid")" --out "$q/released.json" > "$q/release.log" 2>&1;fi
printf '\n- %s: native context held render exit %s; verified broker release.\n' "$(date '+%H:%M %Z')" "$code" >> /work/chat/gpu-use.md
((code==0))
sha256sum "$q/inputs.sha256" "$q/binding-evidence.sha256" "$q/"{base/summary.json,provider-rich-final/summary.json,"$arm"/summary.json,released.json} > "$q/render-evidence.sha256"
obs render status=done "done=$((3*n))" "total=$((3*n))" 'log=All actual held native context production PCM and source/pitch/clock proofs complete. GPU released.'
part=words;export CUDA_VISIBLE_DEVICES=''
obs words status=running "resources=cpu,path:$q" 'log=Resolve exact original and inherited independent word clocks for stock, approved and candidate native PCM.'
.venv-test/bin/python "$exp/prepare_e2_evaluation_with_archive_cache.py" --root "$q" --teacher "$teacher" --native "$archive" --previous-words "$prior/lexical" --candidate provider-rich-final --candidate "$arm"
fresh=$(jq '.new_unique_wavs' "$q/lexical/plan.json")
obs words done=0 "total=$((2*fresh))" "log=$((3*n)) logical original PCM members; $fresh distinct new pairs per recognizer. Exact recognition archives reused."
.venv-test/bin/python "$exp/qualify_approved_e2_packet_phase.py" direct-plan --root "$q" --candidate-arm "$arm"
sha256sum "$exp/prepare_e2_evaluation_with_archive_cache.py" "$q/lexical/plan.json" "$q/approved-relative/lexical/plan.json" > "$q/clock-preparation-evidence.sha256"
declare -A workers;part=decision
for name in words speaker quality mel;do
    obs "$name" status=waiting "resources=cpu,path:$q" 'log=Actual independent native context candidate captured; complete independently pinned scoring.'
    /bin/bash "$scorer_runner" "$name" "$q" "$fit" "$prior" "$teacher" "$archive" "$models" "$ecapa" "$speaker_assets" > "$q/$name-worker.log" 2>&1 & workers[$name]=$!
done
obs physical status=running done=0 "total=$n" "resources=cpu,path:$q" 'log=Actual matched independent coherent 320ms source residual across original cohorts.'
.venv-test/bin/python -u "$exp/score_native_hift_coherent_held.py" --root "$q" > "$q/coherent-held-physical.log" 2>&1 & workers[physical]=$!
obs texture status=running done=0 "total=$n" "resources=cpu,path:$q" 'log=Independent actual original and candidate source spectral texture, stable periodicity and Praat HNR.'
.venv-test/bin/python -u "$exp/score_held_native_context_texture.py" --root "$q" > "$q/held-texture.log" 2>&1 & workers[texture]=$!
source "$exp/native_affect_scoring_assets.sh";verify_affect_scoring_assets > "$q/approved-relative/scoring-assets.log"
export PYTHONPATH="$speaker_assets/current-library:$speaker_assets/dependencies:$PYTHONPATH"
obs approved-identity status=running done=0 "total=$n" "resources=cpu,path:$q/approved-relative" 'log=Direct paired approved-to-candidate CAM++ and ECAPA comparisons.'
.venv-test/bin/python -u "$exp/score_e2_acoustic_retention_speaker.py" --root "$q/approved-relative" --teacher "$ecapa" --teacher-manifest "$speaker_assets/teacher.json" --cam "$speaker" --cam-sha256 "$speaker_sha" > "$q/approved-relative/speaker.log" 2>&1 & workers[approved-identity]=$!
while kill -0 "${workers[physical]}" 2>/dev/null || kill -0 "${workers[texture]}" 2>/dev/null || kill -0 "${workers[approved-identity]}" 2>/dev/null;do
    count=$(awk -F'[ /]' '/^speaker /{v=$2}END{print v+0}' "$q/approved-relative/speaker.log");obs approved-identity "done=$count"
    count=$(awk -F'[ /]' '/^physical /{v=$2}END{print v+0}' "$q/coherent-held-physical.log");obs physical "done=$count"
    count=$(awk -F'[ /]' '/^texture /{v=$2}END{print v+0}' "$q/held-texture.log");obs texture "done=$count";sleep 5
done
code=0
for name in words speaker quality mel physical texture approved-identity;do
    if wait "${workers[$name]}";then
        case "$name" in physical|texture|approved-identity) obs "$name" status=done "done=$n" "total=$n";;esac
    else code=1;obs "$name" status=failed "log=Actual $name scoring stopped; inspect its receipt.";fi
done
((code==0))
/bin/bash "$scorer_runner" decision "$q" "$fit" "$prior" "$teacher" "$archive" "$models" "$ecapa" "$speaker_assets" > "$q/decision-worker.log" 2>&1
part=approved-phase
obs approved-phase status=running done=0 total=1 "resources=cpu,path:$q/approved-relative" 'log=Complete direct approved-relative words, identity, phase and source texture comparison.'
.venv-test/bin/python "$exp/qualify_approved_e2_packet_phase.py" direct-score --root "$q" > "$q/approved-relative/decision.log" 2>&1
python3 - "$q" "$arm" <<'PY'
import json,pathlib,sys
q=pathlib.Path(sys.argv[1]);arm=sys.argv[2]
load=lambda name:json.loads((q/name).read_text())
strict=load('decision.json')['decisions'][arm];direct=load('approved-relative/decision.json')['rows'];phase=load('coherent-held-physical.json')['summary'];texture=load('held-texture.json')['same_voice_texture_gates']
same=[];default=[]
for group,row in phase.items():
    for band in row['bands'].values():
        if band['comparable']:
            delta=band['candidate_residual']['coherent_amplitude_db']-band['approved_residual']['coherent_amplitude_db']
            if group.startswith('internal-calibration/') and group.endswith('same-voice'):same.append(delta)
            if group.endswith('default-voice'):default.append(delta)
gates={'strict_stock_relative':all(row['passed'] for row in strict.values()),'approved_word_retention':all(row['retained'] and not row['lost_final'] for row in direct),
       'approved_speaker_retention':all(min(row['voice'].values())>=.98 for row in direct),
       'same_voice_coherent_phase_improved':bool(same) and sum(same)<0.,'default_voice_coherent_phase_retained':bool(default) and all(delta<=.02 for delta in default),**texture}
(q/'combined-decision.json').write_text(json.dumps({'scope':'Actual independent native component qualification. Perceptual and deployed live gates remain.','gates':gates,'passed':all(gates.values())},indent=2)+'\n')
PY
sha256sum "$q/approved-relative/"{lexical/plan.json,speaker.json,decision.json} "$q/"{lexical/evidence.sha256,decision-evidence.sha256,clock-preparation-evidence.sha256,coherent-held-physical.json,held-texture.json,combined-decision.json} > "$q/qualification-evidence.sha256"
obs approved-phase status=done done=1 total=1 'log=All direct paired approved-relative native PCM evidence recorded.'
if jq -e '.passed' "$q/combined-decision.json" >/dev/null;then
    obs decision status=done 'log=Strict stock-relative independent component and measured same-voice texture gates passed; perceptual and deployed live qualification remain.'
else obs decision status=failed 'log=One or more strict independent native waveform or texture gates missed. Retain all original/approved-relative evidence.';fi
