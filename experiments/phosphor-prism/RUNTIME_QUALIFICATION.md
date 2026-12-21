# Randomized runtime qualification

`build_runtime_qualification_panel.py` freezes 100 requests across 40 sessions
with one to six turns. The seed randomizes scenario order and selected numerical,
semantic and conversational values. Each request has a rubric. Filesystem
scenarios contain only neutral input fixtures and independent output checks.
The model receives the spoken request alone and owns all tool choices and actions.

`run_runtime_qualification.py` creates original Sophon Talker PCM fixtures and
submits them through the resident acoustic service and installed live-client
protocol. The large panel uses an isolated audio sink. Keep the physical
microphone, playback transport and audible-headset checks separate. Record every
native call, result, generation, cancellation, raw output PCM and elapsed
commit-to-first-PCM and commit-to-drain time. Feed each complete original audio
fixture even when a pause causes an intermediate cancellation. A cancelled
response or a timeout remains visible. When a disconnected session is recovered,
record the resulting loss of conversation history.

Review all responses against the frozen rubrics. Verify workspace effects from
actual files and archive contents. Use receipts for current facts and tool
availability. `audit_runtime_qualification_audio.py` applies the pinned,
independent local recognizer to original input and output PCM, preserving word
timestamps and reusing exact archived recognition results. Recognition metrics
support acoustic diagnosis; they cannot establish physical speaker audibility.
`summarize_runtime_qualification.py` collects all cases, reviewer decisions,
category counts, latency distributions and audio comparisons. Retain unreviewed,
failed, uncertain and cancelled cases in the denominator.

Attach the fixture count, runtime result count, semantic review and audio audit
to the observatory while active. Retain prior pilot receipts and identify any
fixture, driver or runtime revision. If a runtime change follows a failure,
qualify the resulting exact candidate using a consistent panel. Re-run the
original failure independently of the randomized panel. Preserve failed
attempts and distinguish synthetic input from live physical-device evidence.

For a running panel, `audit_runtime_qualification_audio.py RECEIPT --follow`
waits for each completed runtime result and audits it without treating an
unavailable result as silent output. Record concurrent CPU recognition activity
when interpreting latency. The summary includes input and returned speech word
edit rates, first-word comparisons, clipping measurements, and the largest
recognition differences. Review text semantics, actual side effects and PCM
intelligibility independently.

For a candidate conversational-history change, use a separate frozen diagnostic
panel with no exact request overlap with the held-out qualification. Retain both
arms' original input hashes, runtime outputs and independent artifact checks.
For an audio-routing fix on an actual device, record old owned and live modules,
then exercise a deliberately abandoned route from an isolated child process.
Verify production startup removes that child's route, preserves unrelated
modules, completes consecutive spoken turns, and restores the normal microphone
profile after recorded-input tests. Preserve the actual device's original
failure and recovery receipts privately.

For live speech duration and interruption testing, the production speech client
uses the uncapped aggregate stream with progress-aware idle timing. Preserve any
original speech deadline or duration-limit error, then compare the same text with
real-time consumer pacing. Qualify an actual production reply that exceeds the
previous limit, record generated and submitted PCM bytes, independently capture
the active speaker monitor, and verify the next unrelated caller request remains
independent. Test long unpunctuated input on one original Talker connection and
retain the text-routing trace and independent complete-word recognition. A
renderer or transport measurement supports the corresponding path only.
