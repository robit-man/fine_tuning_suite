#!/usr/bin/env bash
# Supervise actual continuous native decoder timing feasibility on registered fitting inputs.
set -Eeuo pipefail
umask 077
cd /work/fine_tuning_suite
q=$1
prior=$2
phase_eval=$3
exp="$PWD/experiments/sophon-voice"
owner=phosphor-voice-native-fractional-acoustic-timing
stage=parity-native-fractional-acoustic-timing
part=render
obs(){ local name=$1;shift;python3 -m training_suite.observatory push "$owner-$name" curriculum=phosphor-voice stage="$stage" kind=eval "$@" >/dev/null 2>&1 || true; }
trap 'obs "$part" status=failed "log=Native acoustic frame timing diagnostic stopped line $LINENO. Preserve every recorded input and outcome."' ERR
sha256sum --strict --status -c "$q/inputs.sha256"
while systemctl --user is-active --quiet phosphor-voice-native-e2-acoustic-retention-approved-packet-phase.service && [[ ! -s "$phase_eval/released.json" ]];do
    obs render status=waiting "resources=path:$q" 'log=Wait for earlier approved phase fit and full fixed candidate render to use their scheduled GPU1 scope.'
    sleep 20
done
while ! place=$(python3 -m training_suite.observatory fit --want 9000 --floor 7500 --gpus 1 --shell);do
    obs render status=waiting 'log=Wait for a compatible GPU1 lease while keeping live speech and peer services resident.';sleep 20
done
eval "$place"
docker gpu discover > "$q/broker-before.json"
count=$(jq '.summary.grades' "$q/registration.json")
printf '\n## %s · Native 20 ms conditioning timing diagnostic\n\n- Requesting %s MiB GPU%s for %s actual native decoder timing renders plus exact original neutral controls. Expected 5–10 minutes; earlier queued fit and evaluation keep priority.\n' "$(date '+%F %R %Z')" "$FIT_MIB" "$FIT_INDEX" "$count" >> /work/chat/gpu-use.md
obs render status=running done=0 "total=$count" "resources=gpu:$FIT_INDEX,lease:$owner,path:$q" 'log=Actual native E2 conditioning interpolation on every prospectively registered original grade; preserve original PCM and language.'
native=/eval/speech-to-speech/environments/sophon-32b-e2e/.venv/bin/python
export PYTHONPATH="$PWD:$exp" OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 FTS_NO_AUTO_INSTALL=1
model=$(cat "$prior/model.path")
pin=$(sha256sum "$q/registration.json"|cut -d' ' -f1)
touch "$q/render.log"
docker gpu run --owner "$owner" --gpu "$FIT_UUID" --vram-mib "$FIT_MIB" --ttl 120 --expected-duration 600 --ready-timeout 200 --ready-command "test -s $q/capture/ready.json" --justification 'Actual original native E2 continuous feature-clock feasibility, all measured grades and protected word boundaries' -- \
    /bin/bash -c 'printf "%s\n" "$$" > "$1";shift;exec "$@"' _ "$q/worker.pid" \
    "$native" -u -c 'import runpy,sys;sys.path.append(sys.argv.pop(1));sys.argv.pop(0);runpy.run_path(sys.argv[0],run_name="__main__")' \
    "$PWD/.venv-test/lib/python3.12/site-packages" "$exp/render_native_fractional_acoustic_timing.py" capture --registration "$q/registration.json" --registration-sha256 "$pin" \
    --out "$q/capture" --audit "$prior/selected-audit.json" --model "$model" --upstream "$PWD/runs/sophon-omni-native/intake/sophon" --gpu "$FIT_UUID" --memory-mib "$((FIT_MIB-500))" > "$q/render.log" 2>&1 &
worker=$!;ready=0
while kill -0 "$worker" 2>/dev/null;do
    if [[ $ready == 0 && -s "$q/capture/ready.json" ]];then ready=1;printf '\n- %s: native 20 ms timing renderer ready GPU%s.\n' "$(date '+%H:%M %Z')" "$FIT_INDEX" >> /work/chat/gpu-use.md;fi
    n=$(grep -c '^capture ' "$q/render.log" || true);obs render "done=$n";sleep 5
done
code=0;wait "$worker" || code=$?
if [[ -s "$q/worker.pid" ]];then python3 -m training_suite.observatory.release_gpu_scope --owner "$owner" --gpu "$FIT_UUID" --worker-pid "$(cat "$q/worker.pid")" --out "$q/released.json" > "$q/release.log" 2>&1;fi
printf '\n- %s: native 20 ms timing render exit %s; verified broker release.\n' "$(date '+%H:%M %Z')" "$code" >> /work/chat/gpu-use.md
((code==0))
obs render status=done "done=$count" "total=$count" "resources=path:$q" 'log=All actual new native waveform timing attempts preserved, with exact neutral replay checks.'

part=words
c="$q/capture"
export CUDA_VISIBLE_DEVICES='' PYTHONPATH="$PWD:$exp:/eval/fine-tuning-suite/sophon-voice/receipts/native-voice-grain.sxl5Bi/metrics-deps"
source "$exp/native_affect_scoring_assets.sh";verify_affect_scoring_assets > "$q/scoring-assets.log"
entry="$exp/score_native_duration_code_targets.py"
.venv-test/bin/python "$entry" stage --root "$c" > "$q/catalog.log"
source "$exp/native_archive_clock_stage.sh"
native_archive_clocks "$c" "$prior/capture" "$(cat "$prior/repair.path")" "$(cat /tmp/phosphor-native-duration-repaired-targets.path)/capture" "$(cat /tmp/phosphor-native-duration-renewed-targets.path)/capture" "$(cat /tmp/phosphor-native-duration-conditioning.path)/capture" "$(cat /tmp/phosphor-native-duration-code-targets.path)/capture" "$(cat /tmp/phosphor-native-duration-baseline.path)"
part=speaker
assets=/eval/fine-tuning-suite/sophon-voice/receipts/expressive-controls.Ikt529/whole-delivery-fit/matched-esd-four-affects.w3pL6w/esd-effort-source-expansion.YZpD4Q/codec-alignment.8aQqVU/contextual-affect-dynamics.IUK3Lx/speaker-identity-supervision.kT1w0s
teacher=/eval/speech-to-speech/cache/huggingface/hub/models--speechbrain--spkrec-ecapa-voxceleb/snapshots/0f99f2d0ebe89ac095bcc5903c4dd8f72b367286
n=$(jq '.cases|length' "$c/whisper-input.json")
obs speaker status=running done=0 "total=$n" "resources=cpu,path:$c" 'log=Independent direct neutral/candidate CAM++ and ECAPA on each distinct original-level native waveform.'
PYTHONPATH="$assets/current-library:$assets/dependencies:$PYTHONPATH" .venv-test/bin/python -u "$entry" speaker --root "$c" --teacher "$teacher" --teacher-manifest "$assets/teacher.json" --teacher-manifest-sha256 "$(sha256sum "$assets/teacher.json"|cut -d' ' -f1)" --cam "$speaker" --cam-sha256 "$speaker_sha" > "$c/speaker.log" 2>&1 &
worker=$!;while kill -0 "$worker" 2>/dev/null;do n_done=$(grep -c '^speaker ' "$c/speaker.log" || true);obs speaker "done=$n_done";sleep 5;done;wait "$worker"
.venv-test/bin/python "$exp/score_native_audibility.py" --clock "$c" --out "$c/audibility.json" > "$q/audibility.log" 2>&1
obs speaker status=done "done=$n" "total=$n"
part=decision
obs decision status=running done=0 total=1 'log=Evaluate actual timing under both independent clocks, exact lexical anchors, original paired voice and peaks. Continuous conditioning diagnostic.'
.venv-test/bin/python "$exp/render_native_fractional_acoustic_timing.py" decide --registration "$q/registration.json" --registration-sha256 "$pin" --out "$c" > "$q/decision.log" 2>&1
sha256sum "$q/inputs.sha256" "$q/registration.json" "$c/"{summary.json,logical-audio.json,clock-evidence.sha256,speaker.json,audibility.json,fractional-decision.json} "$q/released.json" > "$q/evidence.sha256"
if jq -e '.summary.acoustic_gates_passed>0' "$c/fractional-decision.json" >/dev/null;then
    obs decision status=done done=1 total=1 "log=$(cat "$q/decision.log"); actual successful acoustic targets require learned shared-model fitting and independent held qualification."
else
    obs decision status=failed done=1 total=1 "log=$(cat "$q/decision.log"); direct native timing did not satisfy all acoustic guards."
fi
