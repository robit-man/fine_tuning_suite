#!/usr/bin/env bash
# Give one workload an explicitly mapped capture channel without moving other inputs.
set -euo pipefail

if (($# < 3)); then
    printf 'Usage: %s SOURCE CHANNEL COMMAND [ARGS...]\n' "$0" >&2
    exit 2
fi
source_name=$1
channel=$2
shift 2

pactl --format=json list sources | python3 -c '
import json
import sys

name, requested = sys.argv[1:]
sources = json.load(sys.stdin)
source = next((item for item in sources if item["name"] == name), None)
if source is None or source.get("monitor_of_sink") not in (None, "n/a", 4294967295) or name.endswith(".monitor"):
    raise SystemExit("Select an available microphone input source.")
channels = source.get("channel_map", [])
if isinstance(channels, str):
    channels = channels.split(",")
if requested not in channels:
    raise SystemExit(f"Channel {requested!r} is unavailable. Microphone channels: {channels}.")
' "$source_name" "$channel"

old_default=$(pactl get-default-source)
mapped="phosphor_mic_${BASHPID}"
module=$(pactl load-module module-remap-source "master=$source_name" "source_name=$mapped" \
    "master_channel_map=$channel" channel_map=mono channels=1 remix=no \
    "source_properties=device.description=Phosphor-$channel")
if [[ ! $module =~ ^[0-9]+$ ]]; then
    printf 'Unexpected PipeWire/Pulse module identifier\n' >&2
    exit 1
fi

restore_default() {
    if [[ $(pactl get-default-source) == "$mapped" ]]; then
        pactl set-default-source "$old_default"
    fi
}

cleanup() {
    local status=$?
    trap - EXIT
    restore_default || true
    pactl unload-module "$module" || true
    exit "$status"
}
trap cleanup EXIT
restore_default
PULSE_SOURCE="$mapped" "$@"
