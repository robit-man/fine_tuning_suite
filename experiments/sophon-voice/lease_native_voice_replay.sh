#!/usr/bin/env bash
# Hold one broker scope through a registered Talker replay.
set -Eeuo pipefail
umask 077

if [[ $# != 7 ]]; then
    echo 'Usage: lease_native_voice_replay.sh OWNER STAGE RECEIPT RENDERER STOCK CLIPS MIB' >&2
    exit 2
fi
owner=$1 stage=$2 receipt=$3 renderer=$4 stock=$5 clips=$6 budget=$7
pattern=${TALKER_REPLAY_ARTIFACT_PATTERN:-render/*.wav}
ready_relative=${TALKER_REPLAY_READY_RELATIVE_PATH:-render/ready.json}
printf -v ready_command 'test -s %q' "$receipt/$ready_relative"
gpus=${TALKER_REPLAY_GPUS:-0,1,2}
expected_duration=${TALKER_REPLAY_EXPECTED_SECONDS:-540}
phase=${TALKER_REPLAY_PHASE:-}
if [[ -n $phase && ! $phase =~ ^[a-z0-9][a-z0-9-]*$ ]]; then
    exit 2
fi
admission="$receipt/admission${phase:+-$phase}"
release_evidence="$receipt/broker-replay${phase:+-$phase}-after.json"
mkdir -p "$admission"

report() {
    python3 -m training_suite.observatory push "$owner" curriculum=phosphor-voice "stage=$stage" kind=eval \
        unit=waveforms "total=$clips" "$@" >/dev/null || true
}

ledger() {
    {
        flock -x 8
        printf '\n## %s · Codex → FreeHand and Adjacent · Original Talker replay\n\n- %s\n' "$(date '+%F %R %Z')" "$*" >&8
    } 8>>/work/chat/gpu-use.md
}

for ((attempt=1; ; attempt++)); do
    prefix="$admission/attempt-$attempt"
    report status=waiting done=0 "resources=path:$receipt" 'log=Waiting for a broker-advised shared Talker scope.'
    docker gpu discover > "$prefix-before.json"
    if ! jq -e '.available and (.gpu_health.admission_blocked|not) and (.inference_hold.active|not)' \
            "$prefix-before.json" >/dev/null; then
        sleep 20
        continue
    fi
    placement_code=0
    placement=$(python3 -m training_suite.observatory fit --want "$budget" --floor "$budget" --gpus "$gpus" --shell \
        2> "$prefix-placement.log") || placement_code=$?
    if (( placement_code == 3 )); then
        sleep 20
        continue
    fi
    (( placement_code == 0 )) || exit "$placement_code"
    idx=$(sed -nE 's/^FIT_INDEX=([012])$/\1/p' <<< "$placement")
    gpu=$(sed -nE 's/^FIT_UUID=(GPU-[0-9a-f-]+)$/\1/p' <<< "$placement")
    [[ -n $idx && -n $gpu ]]

    ledger "Requesting $budget MiB on GPU $idx for $clips original Talker waveforms. Other owners keep their scopes."
    report status=running "resources=gpu:$idx,lease:$owner,path:$receipt" 'log=Broker handoff and original Talker launch.'
    payload=$(jq -nc --arg id "$owner-render" --arg stage "$stage" --arg pattern "$receipt/$pattern" \
        --arg resources "gpu:$idx,lease:$owner,path:$receipt" --argjson total "$clips" \
        '{id:$id,workflow:$id,curriculum:"phosphor-voice",stage:$stage,kind:"eval",type:"glob",pattern:$pattern,
          total:$total,unit:"waveforms",title:"Original Talker waveform replay",resources:($resources|split(",")),
          complete_on_total:false}')
    python3 -m training_suite.observatory attach "$payload" >/dev/null || true
    code=0
    docker gpu run --gpu "$gpu" --owner "$owner" --vram-mib "$budget" --expected-duration "$expected_duration" --ttl 120 \
        --justification 'Replay the registered Talker panel in the original synthesis configuration' \
        --ready-timeout 240 --ready-command "$ready_command" \
        -- /bin/bash -c 'touch "$1"; shift; exec /bin/bash "$@"' \
        _ "$prefix-worker-started" "$renderer" "$receipt" "$stock" "$gpu" "$(( budget - 600 ))" \
        > "$prefix-broker.log" 2>&1 || code=$?
    python3 -m training_suite.observatory detach "$owner-render" >/dev/null || true
    until docker gpu discover > "$prefix-after.json" &&
            jq -e --arg id "$owner" '[.active_leases[],.idle_leases[]?]|all(.owner!=$id)' "$prefix-after.json" >/dev/null; do
        sleep 8
    done
    if (( code == 0 )); then
        cp "$prefix-after.json" "$release_evidence"
        mapfile -t captured < <(compgen -G "$receipt/$pattern" || true)
        python3 -m training_suite.observatory push "$owner-render" status=done "done=${#captured[@]}" "total=$clips" \
            unit=waveforms "resources=path:$receipt" >/dev/null || true
        ledger "Original Talker replay finished and the broker confirmed release. Downstream processing can continue on CPU."
        exit 0
    fi
    if [[ ! -e $prefix-worker-started ]] && rg -q 'insufficient VRAM after existing external lease reservations' "$prefix-broker.log"; then
        report status=waiting done=0 "resources=path:$receipt" \
            "log=Broker refused attempt $attempt after capacity changed. No worker started. Retain the refusal and recheck capacity."
        ledger "Broker refused the $budget MiB request before startup. The replay returned to the admission queue."
        sleep 20
        continue
    fi
    cp "$prefix-after.json" "$release_evidence"
    exit "$code"
done
