#!/usr/bin/env bash
set -euo pipefail
umask 077

stage=$(cd "$(dirname "$0")" && pwd)
state="$HOME/.local/share/sophon-standalone"
profile="$HOME/.cache/sophon4b-native-eval/ornith-profile.json"
suite="$HOME/.cache/sophon4b-native-eval/midpoint-suite/training_suite"
harness="$HOME/Documents/sophon-standalone-harness/sophon_harness"
runner="$state/run_ornith.sh"
unit=sophon9b-ornith.service

exec 8>"$state/production-replay.lock"
flock -w 3600 8
(cd "$stage" && sha256sum -c inputs.sha256)
sha256sum -c "$stage/deployed-source.sha256"
systemctl --user is-active --quiet "$unit"
test ! -e "$harness/validation_effects.py"

declare -A replacements=(
    ["$harness/duplex_voice.py"]="duplex_voice.py"
    ["$harness/ornith.py"]="ornith.py"
    ["$suite/sophon_runtime.py"]="sophon_runtime.py"
    ["$suite/sophon_speech.py"]="sophon_speech.py"
)
mkdir "$stage/original"
for file in "${!replacements[@]}"; do
    cp -p "$file" "$stage/original/${replacements[$file]}"
done
cp -p "$profile" "$stage/original/profile.json"
python3 - "$profile" <<'PY'
import json
from pathlib import Path
import sys

profile = json.loads(Path(sys.argv[1]).read_text())
if profile.get("log_voice_diagnostics") is not True or profile.get("live_validation_audio"):
    raise ValueError("expected the normal production voice route with diagnostics")
PY

install_atomic() {
    local source=$1 target=$2 temporary
    temporary=$(mktemp -- "${target%/*}/.${target##*/}.trial.XXXXXX") || return 1
    if ! cp -p -- "$source" "$temporary" || ! mv -- "$temporary" "$target"; then
        rm -f -- "$temporary"
        return 1
    fi
}

cursor() {
    journalctl _SYSTEMD_USER_UNIT="$unit" -n 1 -o json --no-pager |
        python3 -c 'import json,sys; print(json.load(sys.stdin)["__CURSOR"])'
}

wait_listening() {
    local checkpoint=$1 output=$2
    for _ in $(seq 1 175); do
        if journalctl _SYSTEMD_USER_UNIT="$unit" --after-cursor "$checkpoint" -o cat --no-pager |
            grep -F '"event": "listening"' > "$output.tmp"; then
            mv -- "$output.tmp" "$output"
            return
        fi
        systemctl --user is-active --quiet "$unit" || return 1
        sleep 1
    done
    return 1
}

restore() {
    local status=$? file source marker
    trap - EXIT
    set +e
    for file in "${!replacements[@]}"; do
        source=${replacements[$file]}
        if cmp -s -- "$file" "$stage/$source" || cmp -s -- "$file" "$stage/original/$source"; then
            install_atomic "$stage/original/$source" "$file" || status=1
        else
            status=1
        fi
    done
    if [[ -e "$harness/validation_effects.py" ]]; then
        cmp -s -- "$harness/validation_effects.py" "$stage/validation_effects.py" &&
            rm -- "$harness/validation_effects.py" || status=1
    fi
    if cmp -s -- "$profile" "$stage/trial-profile.json" || cmp -s -- "$profile" "$stage/original/profile.json"; then
        install_atomic "$stage/original/profile.json" "$profile" || status=1
    else
        status=1
    fi
    sha256sum "$harness/duplex_voice.py" "$harness/ornith.py" "$suite/sophon_runtime.py" \
        "$suite/sophon_speech.py" "$runner" "$profile" > "$stage/restored-source.sha256"
    if ! sha256sum -c "$stage/deployed-source.sha256" || ! cmp -s -- "$profile" "$stage/original/profile.json"; then
        status=1
    elif ! marker=$(cursor) || ! systemctl --user restart "$unit" ||
         ! wait_listening "$marker" "$stage/restored-listening.jsonl"; then
        status=1
    fi
    printf '%s\n' "$status" > "$stage/exit-code.txt"
    exit "$status"
}

arm() {
    local name=$1 marker
    marker=$(cursor) || return 2
    systemctl --user restart "$unit" || return 2
    wait_listening "$marker" "$stage/$name.listening.jsonl" || return 2
    timeout 25m python3 "$stage/replay_egg_production_voice.py" "$stage/tool_intent_holdout.json" "$stage/pcm" \
        "$stage/$name" --verify-effects --speaker-monitor \
        --case change-act --case labels-act --case seats-act --case invoice-act --case invoice-converse
}

trap restore EXIT
trap 'exit 130' INT TERM
python3 - "$profile" "$stage/trial-profile.json" <<'PY'
import json
from pathlib import Path
import sys

profile = json.loads(Path(sys.argv[1]).read_text())
profile["live_validation_audio"] = True
Path(sys.argv[2]).write_text(json.dumps(profile, indent=2) + "\n")
PY
install_atomic "$stage/trial-profile.json" "$profile"
install_atomic "$stage/validation_effects.py" "$harness/validation_effects.py"
install_atomic "$stage/ornith.py" "$harness/ornith.py"
install_atomic "$stage/duplex_voice.py" "$harness/duplex_voice.py"
parent=0
arm reference || parent=$?
((parent != 2)) || exit "$parent"
install_atomic "$stage/sophon_runtime.py" "$suite/sophon_runtime.py"
install_atomic "$stage/sophon_speech.py" "$suite/sophon_speech.py"
candidate=0
arm verified-integer || candidate=$?
printf '%s %s\n' "$parent" "$candidate" > "$stage/arm-exit-codes.txt"
((parent == 0 && candidate == 0))
