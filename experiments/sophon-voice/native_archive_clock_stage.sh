# Reuse exact, verified native word clocks before dispatching fresh CPU work.
# The caller has sourced native_affect_scoring_assets.sh and defines obs.
native_archive_clocks() {
    local root=$1 archive manifest ctc_count whisper_count a='' b='' ca w
    shift
    local -a archives=()
    for archive in "$@"; do
        manifest="$archive/clock-evidence.sha256"
        if [[ -s "$manifest" ]]; then
            archives+=(--archive "$archive" "$(sha256sum "$manifest" | cut -d' ' -f1)")
        fi
    done
    .venv-test/bin/python "$exp/reuse_native_clock_archives.py" prepare --root "$root" --aligner-sha256 "$aligner_sha" --asr-sha256 "$asr_sha" "${archives[@]}" > "$root/archive-clock-counts.log"
    ctc_count=$(jq '.review|length' "$root/new-ctc-input.json")
    whisper_count=$(jq '.cases|length' "$root/new-whisper-input.json")
    obs words status=running done=0 "total=$((ctc_count+whisper_count))" "resources=cpu,path:$root" "log=$(cat "$root/archive-clock-counts.log"); recognize only distinct uncached original PCM."
    touch "$root/ctc.log" "$root/whisper.log"
    if ((ctc_count)); then
        .venv-test/bin/python -u "$exp/audit_opening_breath.py" align --device cpu --model "$aligner/wav2vec2" --aligner "$aligner/aligner.json" --aligner-sha256 "$aligner_sha" --inputs "$root/new-ctc-input.json" --inputs-sha256 "$(sha256sum "$root/new-ctc-input.json"|cut -d' ' -f1)" --out "$root/new-ctc" --include-word-offsets --progress > "$root/ctc.log" 2>&1 &
        a=$!
    fi
    if ((whisper_count)); then
        .venv-test/bin/python -u "$exp/shard_playback_word_audit.py" --workers 2 --catalog "$root/new-whisper-input.json" --catalog-sha256 "$(sha256sum "$root/new-whisper-input.json"|cut -d' ' -f1)" --asr "$asr" --asr-sha256 "$asr_sha" --out "$root/new-whisper.json" > "$root/whisper.log" 2>&1 &
        b=$!
    fi
    while { [[ -n "$a" ]] && kill -0 "$a" 2>/dev/null; } || { [[ -n "$b" ]] && kill -0 "$b" 2>/dev/null; }; do
        ca=$(awk -F/ '$1~/^[0-9]+$/ {v=$1}END{print v+0}' "$root/ctc.log")
        w=$(awk -F'[ /]' '/Whisper recordings/{v=$3}END{print v+0}' "$root/whisper.log")
        obs words "done=$((ca+w))"
        sleep 5
    done
    if [[ -n "$a" ]]; then wait "$a"; fi
    if [[ -n "$b" ]]; then wait "$b"; fi
    .venv-test/bin/python "$exp/reuse_native_clock_archives.py" merge --root "$root" --plan-sha256 "$(sha256sum "$root/archive-clock-plan.json"|cut -d' ' -f1)" > "$root/archive-clock-merge.log"
    sha256sum "$root/"{ctc-input.json,whisper-input.json,ctc/summary.json,whisper.json,archive-clock-plan.json,new-ctc-input.json,new-whisper-input.json} > "$root/clock-evidence.sha256"
    obs words status=done "done=$((ctc_count+whisper_count))" "total=$((ctc_count+whisper_count))" "log=$(cat "$root/archive-clock-counts.log"); full catalog reconstructed with pinned recognizer evidence."
}
