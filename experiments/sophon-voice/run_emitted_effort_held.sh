#!/usr/bin/env bash
# Open the preregistered optimizer audio only after passing emitted-waveform fitting.
set -Eeuo pipefail
umask 077
cd "$(dirname "$(realpath "$0")")/../.."
fit=$1
base=$2
fit_service=$3
out=$fit/held
owner=phosphor-voice-emitted-effort-held
stage=parity-native-four-affect-emitted-held
native=/eval/speech-to-speech/environments/sophon-32b-e2e/.venv/bin/python
export PYTHONPATH="$PWD:$PWD/experiments/sophon-voice:/eval/fine-tuning-suite/sophon-omni-native/dependencies/native-runtime"
sha() { sha256sum "$1" | cut -d ' ' -f 1; }
obs() { python3 -m training_suite.observatory push "$owner" curriculum=phosphor-voice stage="$stage" kind=eval "$@" >/dev/null || true; }
trap 'obs status=failed "log=The held access gate stopped during $BASH_COMMAND. Preserve the original fitting and registration receipts."' ERR
obs status=waiting title='Qualify the waveform-fitted condition on fresh optimizer speech' "resources=path:$fit" \
    'log=The optimizer metadata is sealed. The original audio requires a selected condition that passed the fitting waveform and both word guards.'
sha256sum --strict --quiet -c "$fit/held-execution.sha256" "$fit/optimizer-registration.sha256"
while systemctl --user is-active --quiet "$fit_service"; do sleep 15; done
if [[ ! -s $fit/fitting-evidence.sha256 ]] || ! jq -e '.updated_styles | length > 0' "$fit/plan/fitting-decision.json" >/dev/null; then
    obs status=skipped 'log=No candidate cleared the emitted fitting workflow. The optimizer and independent audio stay sealed.'
    exit 0
fi
sha256sum --strict --quiet -c "$fit/fitting-evidence.sha256" "$fit/held-execution.sha256" "$fit/optimizer-registration.sha256"
registry=$base/condition-input/registration.json
CUDA_VISIBLE_DEVICES='' "$native" -u "$base/native-entry.py" experiments/sophon-voice/register_emitted_effort_hold.py authorize \
    --root "$fit" --reservation "$fit/optimizer-registration.json" --reservation-pin "$(sha "$fit/optimizer-registration.json")" \
    --fit-registry "$registry" --fit-registry-pin "$(sha "$registry")" --out "$out" >"$fit/held-access.log" 2>&1
exec /bin/bash experiments/sophon-voice/run_fresh_native_effort.sh --authorized-emitted "$base" "$out" "$(sha "$out/access.json")"
