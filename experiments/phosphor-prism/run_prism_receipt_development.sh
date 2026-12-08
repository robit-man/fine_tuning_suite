#!/usr/bin/env bash
set -euo pipefail
umask 077

run=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$run/../.." && pwd)
live="$root/receipts/prism-harness-active.HZFnYM"
pinned="$root/receipts/prism-harness-parity.b4OYQA"
fit=$1
decoder_gpu=${SOPHON_REPLAY_DECODER_GPU:-GPU-fc9d264d-8a20-bf8c-eb72-72a6dcbdaf2a}
talker_gpu=${SOPHON_REPLAY_TALKER_GPU:-$decoder_gpu}
lease_owner=${SOPHON_REPLAY_OWNER:-phosphor-prism-receipt-development}
for device in "$decoder_gpu" "$talker_gpu"; do
    [[ "$device" =~ ^GPU-[[:xdigit:]]{8}(-[[:xdigit:]]{4}){3}-[[:xdigit:]]{12}$ ]]
done
model_port=19844
tools_python=/home/roko/Documents/qwen-omni-adapters-main/.venv/bin/python
vad=/work/fine_tuning_suite/runs/sophon-omni-native/intake/sophon/e2e/config/silero_vad.onnx
client='' server=''

source "$live/env.sh"
test -x "$client" && test -x "$server"
sha256sum --strict --status -c "$live/inputs.sha256"
sha256sum --strict -c "$run/inputs.sha256"
test -z "$(ss -H -ltn '( sport = :19842 or sport = :19843 or sport = :19844 or sport = :19845 )')"
mkdir -p "$run/state/workspace"

portal='' relay='' speech='' model='' arm=parent
finish_model() {
    if [[ -n "$model" ]]; then
        touch "$run/$arm.stop"
        wait "$model" || true
        model=
    fi
}
cleanup() {
    trap - EXIT
    set +e
    finish_model
    if [[ -n "$speech" ]]; then
        touch "$run/stop-speech"
        wait "$speech"
    fi
    for process in "$relay" "$portal"; do
        if [[ -n "$process" ]]; then
            kill -TERM "$process" 2>/dev/null
            wait "$process" 2>/dev/null
        fi
    done
    docker gpu discover > "$run/broker-after.json"
}
trap cleanup EXIT
trap 'exit 130' INT TERM

CUDA_VISIBLE_DEVICES='' "$tools_python" -u -m sophon_harness.portal_server --adapters "$pinned/adapters" \
    --state "$run/state" --workspace "$run/state/workspace" --port 19842 > "$run/portal.log" 2>&1 &
portal=$!
for _ in $(seq 1 40); do
    if test -s "$run/state/portal.token"; then break; fi
    kill -0 "$portal"
    sleep 1
done
test -s "$run/state/portal.token"
CUDA_VISIBLE_DEVICES='' "$client" -u "$run/run_prism_intent_replay.py" portal --port 19843 \
    --upstream http://127.0.0.1:19842 --upstream-token "$run/state/portal.token" \
    --token "$run/state/portal.token" --thinking-status > "$run/scoped-portal.log" 2>&1 &
relay=$!

docker gpu discover > "$run/broker-before-talker.json"
jq -ce '{warnings,gpu_health,active_leases:[.active_leases[]|{owner,state,committed_mib,gpu_uuids}]} |
         select(.gpu_health.admission_blocked != true)' "$run/broker-before-talker.json"
docker gpu run --owner "$lease_owner-talker" --gpu "$talker_gpu" --vram-mib 8500 \
    --expected-duration 5400 --ttl 120 --ready-timeout 115 --ready-command "test -s $run/speech.ready" \
    --justification "Pinned cloned voice and original Talker for both matched production-client replay arms" \
    -- bash "$run/start-speech.sh" "$talker_gpu" > "$run/broker-talker.log" 2>&1 &
speech=$!
for _ in $(seq 1 120); do
    if test -s "$run/speech.ready" && rg -q '"listening": 19843' "$run/scoped-portal.log"; then break; fi
    kill -0 "$speech" "$relay" "$portal"
    sleep 1
done
jq -e .ok "$run/speech.ready" >/dev/null
rg -q '"listening": 19843' "$run/scoped-portal.log"
"$client" - "$run" "$root/receipts/prism-conversation-intent-replay.rKs1Hk/deployed-portal-catalog.json" <<'PY'
from hashlib import sha256
import json
from pathlib import Path
import sys
from urllib.request import Request, urlopen


def schema_digest(payload):
    tools = sorted(payload["tools"], key=lambda tool: tool["function"]["name"])
    return sha256(json.dumps(tools, sort_keys=True).encode()).hexdigest()


run, archived = map(Path, sys.argv[1:])
token = (run / "state/portal.token").read_text().strip()
request = Request("http://127.0.0.1:19843/api/tools", headers={"Authorization": f"Bearer {token}"})
with urlopen(request, timeout=15) as response:
    payload = response.read()
current = json.loads(payload)
reference = json.loads(archived.read_text())
fingerprint = schema_digest(current)
if fingerprint != schema_digest(reference):
    raise ValueError("read replay tool schemas differ from the pinned portal catalog")
(run / "deployed-portal-catalog.json").write_bytes(payload)
(run / "portal-schema-comparison.json").write_text(json.dumps({
    "api_catalog_tool_count": len(current["tools"]), "canonical_tool_schemas_sha256": fingerprint,
    "archived_catalog_payload_sha256": sha256(archived.read_bytes()).hexdigest(),
    "catalog_payload_sha256": sha256(payload).hexdigest(), "identical_bare_portal_schemas": True,
}, indent=2) + "\n")
PY

for arm in parent candidate; do
    if [[ "$arm" == candidate ]]; then
        echo "Waiting for the fitted attention adapter and final validation receipt."
        # The child expands its own positional parameter.
        # shellcheck disable=SC2016
        timeout 48m bash -c 'until test -s "$1/summary.json"; do sleep 10; done' fit "$fit"
        jq -e '.completed_updates == 72' "$fit/summary.json" >/dev/null
        cp -p "$fit/attention.safetensors" "$run/attention-candidate.safetensors"
        cp -p "$fit/summary.json" "$run/candidate-fit-summary.json"
        hash=$(sha256sum "$run/attention-candidate.safetensors" | cut -d' ' -f1)
        test "$hash" = "$(jq -r .adapter_sha256 "$run/candidate-fit-summary.json")"
        jq --arg file "$run/attention-candidate.safetensors" --arg digest "$hash" \
            '.qwen4.adapter = {path:$file, sha256:$digest}' "$run/parent.json" > "$run/candidate.json"
        sha256sum "$run/"{attention-candidate.safetensors,candidate-fit-summary.json,candidate.json} > "$run/candidate.sha256"
    fi
    docker gpu discover > "$run/broker-before-$arm.json"
    jq -ce '{warnings,gpu_health,active_leases:[.active_leases[]|{owner,state,committed_mib,gpu_uuids}]} |
             select(.gpu_health.admission_blocked != true)' "$run/broker-before-$arm.json"
    docker gpu run --owner "$lease_owner-$arm" --gpu "$decoder_gpu" --vram-mib 55100 \
        --expected-duration 3300 --ttl 120 --ready-timeout 225 --ready-command "test -s $run/$arm.ready" \
        --justification "Receipt closure pilot on fixed development audio with native thinking and production client" \
        -- bash "$run/serve-arm.sh" "$server" "$run" "$arm" "$decoder_gpu" > "$run/broker-$arm.log" 2>&1 &
    model=$!
    for _ in $(seq 1 230); do
        if test -s "$run/$arm.ready"; then break; fi
        kill -0 "$model" "$speech"
        sleep 1
    done
    jq -e '.phosphor_harness | (.tool_count > 0 and .tool_count == (.tool_names | unique | length))' \
        "$run/$arm.ready" >/dev/null
    test "$(jq -r .native_attention_adapter_sha256 "$run/$arm.ready")" = "$(jq -r .qwen4.adapter.sha256 "$run/$arm.json")"
    jq -S '{attention,native_host_expert_layers,native_reasoning_effort,phosphor_harness,speech_expression}' \
        "$run/$arm.ready" > "$run/$arm-serving-contract.json"
    cmp "$run/expected-serving-contract.json" "$run/$arm-serving-contract.json"
    "$client" -u "$run/run_prism_intent_replay.py" replay --panel "$run/panel.json" --inputs "$run/pcm" \
        --output "$run/$arm" --deployed-suite "$live/suite" --client-python "$client" --vad "$vad" \
        --url "ws://127.0.0.1:$model_port/acoustic" --token "$run/state/portal.token" --observe-read-host \
        > "$run/$arm-replay.log" 2>&1
    finish_model
done
