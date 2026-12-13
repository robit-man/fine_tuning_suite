#!/usr/bin/env bash
# Run the frozen 72-waveform confirmation on one brokered device.
# Args: confirmation receipt directory, quotation fit receipt directory.
set -euo pipefail
umask 077

work=$(realpath "$1")
quote=$(realpath "$2")
repo=$(git rev-parse --show-toplevel)
cd "$repo"
stage=delivery-native-phrase-energy-confirmation
owner=phosphor-voice-phrase-energy-confirmation
quote_eval=phosphor-voice-quoted-role-context-evaluation
model=/eval/fine-tuning-suite/phosphor-prism/receipts/prism-harness-audio-buffer-recovery.ZssO13/model
runtime=/eval/fine-tuning-suite/sophon-omni-native/dependencies/native-runtime
py=/eval/speech-to-speech/environments/sophon-32b-e2e/.venv/bin/python
upstream="$repo/runs/sophon-omni-native/intake/sophon"
export PYTHONPATH="$work:$repo/experiments/sophon-voice:$repo:$runtime"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2 HF_HUB_OFFLINE=1
export E2V2_OUT_GAIN=0.5 S220_EVTOK=1 S220_EVCAP_AT=20 S220_EVCAP_NEXT=20 S220_EVCAP_END=10

obs() { python3 -m training_suite.observatory "$@" >/dev/null 2>&1 || true; }
report() {
  obs push "$owner" curriculum=phosphor-voice "stage=$stage" kind=eval total=144 unit=waveform-phases \
    'title=Confirm relative energy prediction on fresh native speech' "$@"
}
ledger() {
  {
    flock -x 8
    printf '\n## %s · Codex → Freehand and Adjacent · Frozen voice energy capture\n\n- %s\n' "$(date '+%F %R %Z')" "$*" >&8
  } 8>>/work/chat/gpu-use.md
}
finish() {
  local code=$?
  trap - EXIT
  printf '%s\n' "$code" >"$work/confirmation.exit"
  if ((code)); then
    report status=failed "resources=path:$work" "log=Fresh energy capture exited $code. Original inputs and separate device receipts are preserved."
    obs stage phosphor-voice "$stage" status=failed "note=Fresh energy capture exited $code. See the scoped capture logs."
  fi
  exit "$code"
}
trap finish EXIT
trap 'exit 143' TERM INT

sha256sum --strict --status -c "$work/inputs.sha256"
registration="$work/registration.json"
read -r pin _ < <(sha256sum "$registration")
audit=$(jq -er '.native_audit.path' "$registration")
audit_pin=$(jq -er '.native_audit.sha256' "$registration")
fit=$(jq -er '.fit.path' "$registration")
fit_pin=$(jq -er '.fit.sha256' "$registration")
seed=$(jq -er '.seed' "$registration")
jq -r '.native_audit,.fit,.weights,.frozen_calibration | "\(.sha256)  \(.path)"' "$registration" |
  sha256sum --strict --status -c -

score_capture() {
  local mels="$work/mels/summary.json" mels_pin log
  read -r mels_pin _ < <(sha256sum "$mels")
  if [[ -s "$work/comparison.json" ]]; then
    jq -e --arg registration "$pin" --arg mels "$mels_pin" \
      '.registration_sha256==$registration and .mel_receipt_sha256==$mels and .waveforms==72 and .pairs==48' \
      "$work/comparison.json" >/dev/null
  else
    report status=running done=144 "resources=cpu,path:$work" 'log=Waveform capture and mel replay are complete. Scoring the frozen readouts on CPU.'
    CUDA_VISIBLE_DEVICES='' "$py" -u -c 'import runpy, sys; sys.path.append(sys.argv.pop(1)); runpy.run_path(sys.argv.pop(1), run_name="__main__")' \
      "$repo/.venv-test/lib/python3.12/site-packages" "$work/confirm_phrase_energy_readout.py" score \
      --registration "$registration" --registration-sha256 "$pin" --mels "$mels" --mels-sha256 "$mels_pin" \
      --out "$work/comparison.json"
  fi
  log=$(jq -er '"All \(.waveforms) waveforms and \(.pairs) contrasts scored. MAE in dB: deployed \(.mae_db.optimizer_mel_terms), plain mel \(.mae_db.refit_mel_only), active mel \(.mae_db.active_mel). Gradient check admitted \(.admit_gradient_check)."' "$work/comparison.json")
  report status=done done=144 "resources=path:$work" "log=$log"
  obs stage phosphor-voice "$stage" status=done "note=$log"
}

broker="$work/placement-broker.json"
capture_scopes_are_clear() {
  jq -e --arg owner "$owner" '[.active_leases[],.idle_leases[]?]|all(.owner|startswith($owner)|not)' \
    "$broker" >/dev/null
}
if [[ -s "$work/mels/summary.json" ]]; then
  jq -e --arg registration "$pin" '.registration_sha256==$registration and (.rows|length)==72' \
    "$work/mels/summary.json" >/dev/null
  until docker gpu discover >"$broker" && capture_scopes_are_clear; do sleep 15; done
  score_capture
  exit 0
fi

scope_is_clear() {
  jq -e --arg gpu "$1" '.gpu_health.admission_blocked==false and
    ([.active_leases[]|select(.gpu_uuids|index($gpu))]|all(.state!="pending" and .state!="revoking"))' "$broker" >/dev/null
}
quote_has_priority_scope() {
  jq -e --arg owner "$quote_eval" 'any(.active_leases[]; .owner==$owner and .state=="active")' "$broker" >/dev/null ||
    { [[ -s "$quote/evaluation.exit" ]] && ! systemctl --user is-active --quiet "$quote_eval.service"; }
}
choose_device() {
  local capacity uuid
  docker gpu discover >"$broker" && capture_scopes_are_clear || return 1
  if capacity=$(python3 -m training_suite.observatory fit --want 7600 --floor 7600 --gpus 0); then
    uuid=$(jq -er .uuid <<<"$capacity")
    if scope_is_clear "$uuid"; then
      printf '%s\n' "$capacity"
      return 0
    fi
  fi
  if quote_has_priority_scope &&
      capacity=$(python3 -m training_suite.observatory fit --want 7600 --floor 7600 --gpus 2); then
    uuid=$(jq -er .uuid <<<"$capacity")
    if scope_is_clear "$uuid"; then
      printf '%s\n' "$capacity"
      return 0
    fi
  fi
  return 1
}

report status=waiting done=4 "resources=path:$work" \
  'log=Waiting for 7,600 MiB on GPU 0, or shared GPU 2 headroom after the quotation evaluator receives its scope.'
until placement=$(choose_device); do sleep 30; done
gpu=$(jq -er .uuid <<<"$placement")
index=$(jq -er .index <<<"$placement")
printf '%s\n' "$placement" >"$work/confirmation-placement.json"
if [[ $index == 0 ]]; then
  data="$work"
  ledger 'GPU 0 has compatible headroom. Resuming the paired corpus on the same device as the four sealed stock waveforms.'
else
  data=$(mktemp -d "$work/gpu2-panel.XXXXXX")
  mkdir "$data/captures"
  ln -s "$work/captures/panels" "$data/captures/panels"
  ledger 'GPU 2 has shared headroom after the quotation evaluation handoff. Capturing the full matched panel on GPU 2 in short 7,600 MiB scopes. The GPU 0 stock evidence stays sealed.'
  report status=waiting done=0 "resources=path:$data" \
    'log=Selected GPU 2 for a complete, same-device stock and directed comparison. The earlier GPU 0 originals are preserved.'
fi

count=0
run_gpu() {
  local scope="$owner-$1" log="$2" ready="$3" duration="$4" code attempt=0 capacity
  shift 4
  while :; do
    until docker gpu discover >"$broker" && scope_is_clear "$gpu" &&
        capacity=$(python3 -m training_suite.observatory fit --want 7600 --floor 7600 --gpus "$gpu"); do
      report status=waiting "done=$count" "resources=path:$data" "log=Waiting for the broker to fit the next capture on GPU $index."
      sleep 30
    done
    [[ $(jq -er .uuid <<<"$capacity") == "$gpu" ]]
    cp "$broker" "$log.broker-before.json"
    report status=running "done=$count" "resources=gpu:$index,lease:$scope,path:$data" \
      "log=Requesting $scope at 7,600 MiB on GPU $index."
    code=0
    docker gpu run --owner "$scope" --gpu "$gpu" --vram-mib 7600 --ttl 120 \
      --expected-duration "$duration" --ready-timeout 120 --ready-command "test -s '$ready'" \
      --justification 'Confirm frozen energy readouts against exact original Talker PCM and decoder mels' \
      -- "$@" --gpu "$gpu" --memory-mib 7600 >"$log" 2>&1 || code=$?
    if ((code)) && [[ ! -e $ready ]] &&
        rg -qi 'after existing lease/lane reservations|admission is blocked|pending transition' "$log"; then
      attempt=$((attempt+1))
      cp "$log" "$log.refusal.$attempt"
      report status=waiting "done=$count" "resources=path:$data" 'log=Admission changed before CUDA loading. Retrying the frozen panel.'
      sleep 30
      continue
    fi
    if ((code)) && { [[ ! -s ${ready%/*}/summary.json ]] || ! rg -q 'lease release failed' "$log"; }; then
      return "$code"
    fi
    break
  done
  until docker gpu discover >"$log.broker-after.json" &&
      jq -e --arg scope "$scope" '[.active_leases[],.idle_leases[]?]|all(.owner!=$scope)' "$log.broker-after.json" >/dev/null; do
    sleep 15
  done
}

mapfile -t styles < <(jq -er '.by_style|keys[]' "$registration")
for style in "${styles[@]}"; do
  panel=$(jq -er --arg style "$style" '.by_style[$style].panel' "$registration")
  panel_pin=$(jq -er --arg style "$style" '.by_style[$style].sha256' "$registration")
  for arm in stock 50 150; do
    phase=stock
    overlay=()
    if [[ $arm != stock ]]; then
      phase=candidate
      strength=$(awk -v arm="$arm" 'BEGIN {print arm/100}')
      overlay=(--summary "$fit" --summary-sha256 "$fit_pin" --style "$style" --strength "$strength")
    fi
    folder="$data/captures/$phase/$style/$arm"
    if [[ -s "$folder/summary.json" ]]; then
      jq -e --arg gpu "$gpu" '.gpu==$gpu' "$folder/ready.json" >/dev/null
      jq -r --arg folder "$folder" '.rows[] | "\(.waveform_sha256)  \($folder)/\(.id).wav"' "$folder/summary.json" |
        sha256sum --strict --status -c -
    else
      mkdir -p "$(dirname "$folder")"
      run_gpu "$style-$arm" "$folder.log" "$folder/ready.json" 100 \
        "$py" -u "$work/entry.py" "$work/capture_native_delivery.py" \
        --audit "$audit" --audit-sha256 "$audit_pin" --model "$model" --upstream "$upstream" \
        --panel "$data/captures/$panel" --panel-sha256 "$panel_pin" --seed "$seed" --out "$folder" "${overlay[@]}"
    fi
    jq -e '.completed==4 and .replay_exact==4 and (.rows|length)==4' "$folder/summary.json" >/dev/null
    count=$((count+4))
  done
done

report status=running done=72 "resources=path:$data" 'log=All 72 waveforms are sealed on the same GPU. Preparing exact mel replay.'
obs attach "$(jq -nc --arg path "$data/replay.log" --arg stage "$stage" --arg owner "$owner" \
  '{workflow:($owner+"-mel"),curriculum:"phosphor-voice",stage:$stage,kind:"eval",
    title:"Replay original PCM and retain decoder mels",type:"regex",path:$path,
    pattern:"^(?P<done>[0-9]+)/72 ",total:72,unit:"waveforms"}')"
run_gpu replay "$data/replay.log" "$data/mels/ready.json" 300 \
  "$py" -u "$work/entry.py" "$work/confirm_phrase_energy_readout.py" mels \
  --registration "$registration" --registration-sha256 "$pin" --captures "$data/captures" \
  --model "$model" --upstream "$upstream" --out "$data/mels"
ledger "The GPU $index replay scope released. Original PCM and mel receipts are sealed."
if [[ $data != "$work" ]]; then
  ln -s "$data/mels" "$work/mels"
fi
score_capture
