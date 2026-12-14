# Sophon E2E speech for Omni Adapters

The P0 speech backend accepts finalized assistant text and returns streaming mono PCM16 at 24 kHz or a complete WAV. It delegates synthesis to the unmodified standalone Sophon E2E engine. The existing Omni adapter continues to use its own language, media and structured-tool routes. The released Inkling tags are the rollback route.

## Run the local speech worker

Install the normal Fine-Tuning Suite environment and
`training_suite/requirements-sophon-speech.txt` for the HTTP adapter. Use a separate CUDA environment matching the pinned upstream E2E runtime for the model worker. The A100 smoke used the VoxRN speech runtime's CUDA 13 environment and the upstream checkout pinned in the source manifest. Review that environment's override file when provisioning E2E. [VoxRN runtime](https://github.com/robit-man/voxrn-speech/tree/022aeaaba84759d84ac337d15750efc77e46d174)

The standalone worker uses 16 original files from Hub revision `a22679ad0017328835854d262e73679ef85b3429`. Fetch them directly from the source provider with the pinned manifest. The command verifies every file against its recorded size and SHA-256 before creating the layout. It uses only the config and tokenizer from the Thinker bundle. [Source manifest](../../experiments/sophon-omni-native/SOURCE_MANIFEST.json)

```sh
python -m training_suite sophon-acquire-speech \
  --manifest experiments/sophon-omni-native/SOURCE_MANIFEST.json \
  --out "$SOPHON_SPEECH_LAYOUT"
```

Use `--cache-dir` to select a Hub cache, `--offline` to require a complete cached snapshot, or `--materialize` to keep regular files in the local speech layout. The default layout links to the verified cache files. With an existing upstream snapshot, use the local extraction command.

```sh
python -m training_suite sophon-extract \
  --snapshot "$SOPHON_SNAPSHOT" \
  --manifest experiments/sophon-omni-native/SOURCE_MANIFEST.json \
  --out "$SOPHON_SPEECH_LAYOUT"
```

Check out Sophon source at `2eddefbdee84fe32e4b27b8c1b67b5e3af0e68b6`. On a broker-managed host, inspect `docker gpu discover` and launch under a scoped lease. The experiment used 24,000 MiB as the single GPU reservation budget.

```sh
docker gpu discover
docker gpu run --owner sophon-omni/speech \
  --justification "Standalone Sophon E2E speech" --expected-duration 600 \
  --vram-mib 24000 --gpu "$GPU_UUID" \
  --ready-command 'curl -fsS http://127.0.0.1:8120/health' \
  -- env SOPHON_MODEL_DIR="$SOPHON_SPEECH_LAYOUT" HF_HUB_OFFLINE=1 \
  TRANSFORMERS_OFFLINE=1 "$SOPHON_PYTHON" \
  "$SOPHON_SOURCE/sophon_expressive/talker220_server.py" --port 8120
```

Start the loopback HTTP adapter in the Fine-Tuning Suite environment.

```sh
python -m training_suite sophon-serve \
  --worker-url ws://127.0.0.1:8120/tts --port 8092

curl --fail-with-body --silent --show-error \
  -H 'Content-Type: application/json' \
  -d '{"text":"The blue door is open.","language":"en"}' \
  http://127.0.0.1:8092/synthesize -o speech.wav
```

Set `OMNI_TTS_URL=http://127.0.0.1:8092/synthesize` for the test Omni adapter. Use the existing `/api/chat` and `/api/chat/stream` routes. The service supports the legacy PCM stream and the newer `/synthesize/stream/batch` transport. Closing a stream aborts the active utterance. The worker remains resident for the next request. Restore the previous `OMNI_TTS_URL` to return to the original speech engine.

## Stage a portable local candidate

`sophon-stage-bundle` copies the exact published Inkling GGUF, the verified combined projector, and the frozen standalone speech assets into a new directory. It defaults to IQ4_XS. Pass `--inkling-variant iq3-xs` with the matching published IQ3_XS GGUF for the smaller variant. The directory contains a source lock and a SHA-256 inventory. `sophon-verify-bundle` checks that inventory without using the original checkpoints. Staged candidates use the pinned llama.cpp and Sophon runtime versions in their source locks and remain experimental until qualification.

```sh
python -m training_suite sophon-stage-bundle \
  --snapshot "$SOPHON_SNAPSHOT" \
  --manifest experiments/sophon-omni-native/SOURCE_MANIFEST.json \
  --language "$INKLING_GGUF" --projector "$COMBINED_PROJECTOR_GGUF" \
  --suite-revision "$SUITE_REVISION" --out "$CANDIDATE"
python -m training_suite sophon-verify-bundle "$CANDIDATE"
```

For this directory, point `SOPHON_MODEL_DIR` at `$CANDIDATE/speech` and configure the pinned llama.cpp worker with the two files under `$CANDIDATE/inkling`. Run these workers through the broker on managed CUDA hosts.

For native Qwen, `sophon-stage-native-bundle` accepts the pinned Qwen snapshot, donor config and acoustic GGUF, and the verified 5,000-step connector. It copies the frozen Sophon assets and writes a relative `profile.json` for `sophon-native-serve`. `sophon-verify-native-bundle` checks the new directory against its manifest and optional external manifest digest. In direct evaluation, the bundled connector reached 7.03% corpus WER on 512 read-speech clips and failed the native Seattle tool check.

Use `--connector-variant midpoint` with the separately pinned 50/50 connector to stage the acoustic tool candidate. Its source lock records the exact connector digest and mixture fraction. It reached 6.81% corpus WER on 448 recordings outside mixture selection and passed 8 of 12 independent spoken-tool cases. It requires further acoustic tool qualification.

Use English, Chinese or Japanese with the original bundled Chelsie conditioning. Text may include the upstream expressive tags `[breath]`, `[laughter]`, `[cough]`, `[sigh]`, `[cry]`, `[clear]`, `[gasp]`, `<laughter>` and `<strong>`. The standalone build cannot select arbitrary voice references or replay legacy Qwen sampling controls. For the trained Inkling transcript envelope, it speaks only the transcript. It rejects unsupported overrides and structured tool or reasoning markup. Keep the HTTP and WebSocket workers on loopback.

For English speech, the adapter spells out numerals with `°C`, `°F`, `degrees Celsius`, or `degrees Fahrenheit` before synthesis. In the original paired smoke, compact notation produced the wrong audible number on all three cases. Expanded wording preserved both weather values and the negative decimal. Assistant text and structured tool results retain the original values and formatting.

The English adapter also spells out integer multiplication equalities such as `19 x 23 = 437`. In the original Talker replay, both recognizers recovered the complete expression in three of three spelled-out trials and zero of three compact trials. This formatting applies only to speech input.

## Approved voice-profile control

`python -m training_suite.sophon_voice_profiles` starts the pinned original worker with two verified synthetic English presets. Provide the pinned checkout with `--upstream`, the frozen standalone layout with `--model-dir`, and the prepared voice safetensors with `--profile-a` and `--profile-b`. Use `--check-only` for the CPU asset check. Launch synthesis in a scoped CUDA environment. An HTTP worker configured with `sophon-serve --voice synthetic_a` waits for the named-profile acknowledgement before it sends utterance text. Each named request has its own decoder prompt states and key/value states. The same-worker playback test matched six of six utterances to their requested speaker profiles. Independent transcription found extra syllables on one of the two prompts for the first profile.

## Observed scope

This is an adapter-mediated speech replacement. The instrumented A100 smoke produced 60 ms median first non-silent PCM on three prompts over nine trials, compared with 164 ms using the original Qwen3-TTS endpoint. The reported interval begins at finalized text submission and excludes language generation and actual speaker playout. The measured Sophon speech took longer to finish. The paired Inkling smoke matched its text and tool response, correctly described the simple color image with both speech routes, differed in exact media observations, and did not pass video. The evaluation record shows the individual checks. [Execution status](../../experiments/sophon-omni-native/STATUS.md)

## Native reference tool turns

The experimental Python reference runner uses `NativeAudioBackplane` with the pinned Qwen or Inkling Transformers model. Each model renders and generates with its own tokenizer and graph. The runner separates completed assistant text from native tool events and validates calls against the declared schemas before it invokes the application dispatcher. The dispatcher enforces the application's authorization and accepts the turn cancellation event. While tools run, the original Sophon worker can stream a spoken acknowledgment. Each result enters the same history in the native tool role. The runner rebuilds the prompt for each tool round and keeps any projected audio span at the same user message.

The experimental Qwen4 profile uses the original BF16 conditional checkpoint and a separate 2,048-wide acoustic connector. Set the profile's `qwen4` object to the exact `tokenizer_sha256` and `encoder_sha256` from the selected snapshot. The server strictly loads the original text graph and retains the native n-gram lookups on the host while placing computation on the scoped CUDA device. The original Talker remains a separate speech worker. Use the stock Qwen4 vision route for image requests. The native acoustic controls still require behavioral qualification.

Use `experiments/sophon-omni-native/probe_runtime_tool_turn.py` for the frozen Seattle weather fixture. Launch it in the scoped GPU environment with `--model`, `--ready`, and `--out` pointing to local paths. Give `--speech-worker-url` the loopback Sophon WebSocket for the speech case. Each run writes a JSON receipt with tool events and PCM timing. It also writes a WAV when speech is present.

Use `probe_acoustic_tool_turn.py prepare-fixture --speech-worker-url ws://127.0.0.1:8120/tts --out <fixture.json>` with a running original Talker to freeze the Seattle request as 16 kHz PCM. Run `probe_acoustic_tool_turn.py run` with the fixture, model, original donor configuration and projector, and trained connector. The request carries an empty user text field. The probe logs the native call, dispatcher result, reinjection, audio receipt, and timing. Use `--cancel-at draft` to exercise the commit gate or `--cancel-at first-pcm` to exercise the speech cancellation path with the original worker.

For matched timing experiments, launch the original Talker with `T32_SPLIT=1` and pass `--progressive-speech` to `sophon-native-serve` with the pinned English Qwen4 profile. The runtime starts the original Talker after a committed, codec-validated sentence and sends the remaining validated text over that connection. The server's `first_reply` timing phase still marks the first completed model text event. Compare exact words, native tool receipts, and cancellation with and without the flag. Use the original sentence splitter for this experiment because the stock continuous text mode can repeat words when a later sentence takes several seconds to arrive.

A native Qwen4 profile can set `qwen4.reasoning_effort` to `off`, `low`, `high`, or `xhigh`. The pinned chat codec applies the selected reasoning instruction and keeps its reasoning block out of the assistant text sent to the Talker. An omitted setting retains the existing off-mode behavior. `max_new_tokens` caps the whole generation round, including reasoning. Qualify any chosen effort and budget with committed audio, typed retention, and native tools before using it for speech.

For a native decoding experiment, set `qwen4.defer_eos_in_native_blocks` to `true`. If the model ranks a stop token first while a native reasoning or tool block is open, the decoder chooses the highest-scored finite token after masking the configured stop IDs. It uses the pinned tokenizer's actual closing delimiters and the original generation budget. The codec and tool schema still validate the completed response before dispatch. The default is `false`.

Progressive playback starts only when the first eligible stock Talker boundary is sentence punctuation. The runtime waits for finalized text when that boundary is a line break. This keeps a numbered step or another unfinished segment from entering the Talker while the decoder is still working.

For a local MCP server, install `training_suite/requirements-sophon-mcp.txt` and open a configured `StdioServerParameters` connection with `training_suite.sophon_mcp.open_local_mcp_tools`. The caller supplies the server command, sandbox, and an explicit tool-name allowlist. Run `tools.run_committed_turn(runtime, messages, ...)` over the same native turn runtime. The adapter preserves schemas and result IDs and forwards cancellation to in-flight MCP calls. The network-isolated integration tests exercise a live stdio server, parallel results, another tool round, and cancellation.

An operator can bind a tool argument to a value from a successful earlier tool result in the same committed turn. Add a `result_bindings` array to the native profile's `mcp` settings. For example, add this entry for a dependent opening-hours lookup.

```json
{
  "tool": "get_opening_hours",
  "argument": "site_code",
  "source_tool": "lookup_site",
  "result_path": ["structuredContent", "site_code"]
}
```

Each entry names two allowlisted tools, a declared top-level argument, and the ordered object keys leading to a scalar in the source result. The runtime checks exact type and value. If a call lacks matching evidence, it returns a structured error with `dispatched: false` and the required source field. The model can retry after seeing the lookup receipt. Model-visible descriptions and client-supplied conversation history supply no binding evidence. Independent calls can still execute in parallel.

`AcousticTurnSession` accepts contiguous 20 ms mono PCM16LE frames at 16 kHz. The caller supplies speech boundaries and commits a buffered sequence. The session may start a private draft at speech-stop. It holds text, speech, and tool dispatch until commit. A new speech-start cancels the active generation and retains unread audio for the next turn. The caller acknowledges playback completion and stops playing audio from a cancelled generation. `qwen_pcm_embedder` binds the original Qwen-Omni audio tower and the selected trained connector. The CPU integration uses a deterministic backplane, the actual local MCP transport, and a Sophon WebSocket fixture.

For a profile using the original Inkling conditional checkpoint, the native server advertises `input.current_image` in the ready event. On a specific `input.speech_stopped`, optionally attach `image` with `mime_type` and `base64` fields. That request passes the decoded JPEG or PNG and the projected audio to Inkling's original vision and recurrent language graph. The image belongs to that draft and must be supplied again for a later turn that uses a new frame. The wire test covers two consecutive audio turns, a frame on the first turn, and rejection of a mismatched image type.

For a Prism profile with `prism_video`, the native server advertises `input.current_video`. Attach `video` with an `fps` value and an ordered `frames` list to `input.speech_stopped`. Each frame has the same `mime_type` and `base64` fields as an image. The clip carries 2–12 equal-sized frames, at 0.1–30 FPS, within the byte and pixel limits in the ready event. Bind it to the current audio draft and commit or interrupt that generation through the same protocol. The server runs the pinned Qwen3-Omni visual tower, applies the fitted video projection, and binds timestamped video and acoustic tokens to the Qwen4 turn. `prism_video` supplies local `projector` and Qwen4 metadata `processor` paths, the `projector_sha256`, `processor_sha256`, and `preprocessor_sha256` pins, and the SHA-256 map of the original donor vision `shards`.

The Phosphor-backed Prism profile retains already-encoded caller images and clips alongside the audio from recent committed turns. A follow-up can refer to retained media or attach a new scene. The session stores projected features in host memory and reuses the original image grids and video timestamps. Its existing turn and audio budgets apply alongside a 2,048-row visual history limit. The oldest turns leave the history as the budgets fill.

### Use an Ollama intelligence backplane

Start the selected Ollama model and the original Sophon speech engine under their configured GPU scopes. To run a local chat turn and capture the PCM as a WAV, pass both worker URLs and the exact installed tag.

```bash
python -m training_suite sophon-backed-chat \
  --ollama-origin http://127.0.0.1:11434 --model "$INSTALLED_TAG" \
  --speech-worker-url ws://127.0.0.1:8120/tts --wav-output reply.wav \
  --prompt 'Greet the listener in one short sentence.'
```

Use `--image` with a local file for a tag qualified on native images. Add `--mcp-command`, optional `--mcp-arg` values, and one `--allow-tool` per permitted tool to enable local MCP discovery and dispatch. Each tool result is returned in the native tool role with its matching call ID. The runner validates the completed response before sending visible text to Sophon. Thinking and tool fields stay in the chat path. Omitting the speech and WAV arguments runs the same chat and tool path by itself.

This is an adapter-mediated speech path with native Ollama text, tool and image inference. On stock Ollama 0.40.21, the Qwen4 OBLITERATUS Q4_K_M port passed completion, separate thinking, streamed and non-streamed tool calls, result continuation, and red and blue image fixtures. The original vision checkpoint was converted to a separate GGUF projector and all visual payloads were independently checked. With Sophon connected, three live turns completed, including a dependent pair of MCP calls. Independent speech transcriptions confirmed the image answer and found errors in the spoken weather location and opening time.

A separate direct CUDA experiment ran the same quantized Qwen4 checkpoint with continuous acoustic embeddings from the original Qwen-Omni tower and a lexical connector initialization. The probe uses native per-layer embedding token IDs and measures the effect of changing the waveform in both prefill and cached decode. Audio comprehension and acoustic-conditioned tools require a separately qualified connector.

### Serve a native acoustic session

Launch `python -m training_suite sophon-native-serve --profile "$PROFILE" --cuda-memory-limit-mib "$LIMIT_MIB"` inside a broker scope covering the model and donor encoder. Start the original Sophon worker separately or include both processes under one sufficiently sized lease. Wait for the server's `ready` event before connecting to `ws://127.0.0.1:8765/acoustic`. Configure `--origin` for a specific loopback browser origin when needed.

Use `--trace-input-digests` during paired playback tests. The server writes the committed frame count and PCM SHA-256 to its diagnostic log for each accepted generation. Compare those digests to distinguish changes in the capture route from changes in the model.

A local profile binds four model paths to the application prompt and the existing Sophon worker. Use a width-matched trained connector with each native checkpoint. Relative paths resolve beside the profile.

The default input buffer holds 1,500 frames, or 30 seconds of 16 kHz audio. A profile can set `max_input_frames` up to 6,000 for longer recordings. The local Full-Duplex-Bench v3 replay uses 4,000 frames and the original sandbox tool definitions. It retains typed calls and their linked results in the format expected by the pinned offline scorer.

```json
{
  "schema": "robit.sophon-native-server.v1",
  "model": "native-language-checkpoint",
  "donor_config": "qwen-omni-processor",
  "donor_projector": "audio-projector.gguf",
  "connector": "language-audio-connector",
  "system_prompt": "Listen to the caller and answer briefly.",
  "speech_worker_url": "ws://127.0.0.1:8120/tts",
  "language": "en",
  "max_new_tokens": 160
}
```

For tools, add `mcp` with the local stdio `command`, its `args` array, and an explicit `allowlist` of tool names. The local profile is the application authorization boundary. Select an approved named speaker with `voice` when the speech worker advertises that profile. The reference server allows one acoustic session per model process.

To compare speech workers with the same loaded backplane, register their loopback URLs in `speech_worker_variants`. For example, `"speech_worker_variants": {"guard": "ws://127.0.0.1:8121/tts"}` exposes `/acoustic/guard` on the native server. The default worker is available at `/acoustic`. Both routes share the model, tool configuration, speech settings, access checks, and single-session limit. Close the first client connection before switching routes.

A named variant can also set the original Talker's English segment pacing. The worker must support the control and acknowledge it before the server sends speech. The strength ranges from 0 to 1.5. Use an original Talker started with the verified segment pacing fit.

```json
{
  "speech_worker_variants": {
    "paced": {
      "url": "ws://127.0.0.1:8121/tts",
      "segment_pacing": {"style": "enunciated", "strength": 1}
    }
  }
}
```

When a completed Qwen4 reply fails native response parsing, the runtime can regenerate once before speech starts. The retry keeps the committed audio and declared tools, and gives the model format feedback. The existing interruption signal cancels the retry. Decode timing traces identify the recovery with `format_retry`.

Select a registered route with `sophon-live-mic --url ws://127.0.0.1:8765/acoustic/guard`. The server declares the selected name in `session.ready.speech_variant` and the client includes it in the diagnostic event log.

After `session.ready`, send binary audio messages as a big-endian 32-bit sequence starting at zero followed by 640 bytes of input PCM. Send `input.speech_stopped` with `through_seq`. Commit the `generation` from `input.staged` using `input.commit`. Output PCM uses a big-endian 64-bit generation and 32-bit sequence header followed by 24 kHz PCM16LE. Text, tool calls, and tool results are separate JSON events. Send `input.speech_started` to interrupt. Drop buffered PCM through the generation named in `response.cancel`. Send `playback.finished` with the generation after playback completes. The client supplies speech boundaries and owns the playback queue. `probe_native_acoustic_websocket.py` runs the fixed Seattle circuit over this protocol and records received PCM and typed events.

When `session.ready` advertises `input.discard_before`, the caller may release audio frames it no longer needs. Send `input.discard_before` with the first sequence to keep in `before_seq`. The server replies with `input.discarded` and continues the same input sequence. Keep any pre-roll your application needs for speech or nonverbal acoustic decisions. An uncommitted draft retains its buffered input until the caller commits or interrupts it.

`session.ready.input.max_buffered_frames` gives the PCM buffer limit in 20 ms frames. The microphone client cancels an expired draft and discards the whole pending utterance before the buffer can overflow. It keeps the connection open and resumes admitting new turns after the speech detector closes the expired utterance. The client records the discarded turn as `client.input_expired`.

Install `training_suite/requirements-sophon-vad.txt` to use voice activity detection in the probe. Pass `--vad-model` the original `e2e/config/silero_vad.onnx` file. The probe starts a private draft during the pause and commits after the longer silence interval. Resumed speech cancels the draft. `--barge-in` interrupts the first turn on its first non-silent PCM and replays the request in a new generation. Clients can keep explicit boundaries for nonverbal acoustic requests.

For a local diagnostic run, pass `--trace-turn-timing` to the native server. It adds an opaque trace session ID to `session.ready` and logs server-monotonic phase timestamps keyed by that ID and generation. The trace covers staging, audio encoding, a validated first reply, commit, first nonzero PCM, interruption and worker completion. It omits text, audio and tool payloads. Both the paced replay and the live microphone client record the session ID when available. Add `--trace-input-digests` to verify identical committed PCM between experiment arms. Measure audible playback on the client route.

### Local microphone and speaker

Run the client against an already running native acoustic server. It uses `parec`, `pacat`, and `pactl` on a PulseAudio-compatible workstation, including the PipeWire Pulse server.

```sh
python -m training_suite sophon-live-mic \
  --vad-model "$SOPHON_SNAPSHOT/e2e/config/silero_vad.onnx" \
  --events "$SESSION_EVENTS_JSONL"
```

The client fixes the session to the system default microphone and speaker at startup. Pass `--source` and `--sink` to select other devices. Speak, then pause to commit the private draft. Speaking again interrupts playback and stops the active speaker stream. Press Ctrl+C to end capture. The optional event file records device names, speech detection, server cancellation, first PCM arrival and playback drain. It includes elapsed milliseconds and the workstation monotonic timestamp in nanoseconds so a local device monitor can share the clock. The file omits waveform data, assistant text, and tool payloads. Use an acoustic or device monitor to measure first audible playback and the audible stop.

For a calibrated interface with a microphone and playback reference on the same ALSA acquisition clock, package the verified echo and onset fits with [`package_playback_aware_input.py`](../../experiments/sophon-voice/package_playback_aware_input.py). Start `sophon-live-mic` with `--echo-profile` pointing to the resulting JSON and `--echo-profile-sha256` set to its digest. Omit `--source` and select the speaker stored in the profile with `--sink`. The profile identifies the direct ALSA capture device, distinct channel indices, trained filter and fitted onset detector. The client keeps PulseAudio playback, uses the fitted onset score when the digital playback reference is active and applies ordinary speech detection during idle playback. It logs the profile digest with the hardware route. Use a negative playback-only control on the actual microphone before a physical duplex comparison.

To package a playback-screened two-channel fit, pass its pinned fresh qualification and input registration to [`package_paired_playback_input.py`](../../experiments/sophon-voice/package_paired_playback_input.py). Preserve the registered microphone order. The first channel supplies the model's mono audio. The second supplies additional caller-detection evidence. Both run on the same hardware clock and each has its own causal echo filter and recurrent speech detector state. Set `--playback-floor` from the measured idle digital reference to use stock detection during idle periods. Set `--playback-hold-ms` to retain the paired detector after playback stops and through any turn it accepted. Use the packaged profile digest on the native microphone CLI and compare actual packet and boundary receipts before qualifying live interruption.

The packaging flag `--supplemental-continuation` enables WebRTC mode 2 after an utterance starts. Install `webrtcvad-wheels==2.0.14.post1` for that profile. The supplemental detector helps retain quiet words through the end of a turn. The original onset rule still admits each new utterance. Use the existing `--commit-silence-ms` setting when comparing endpoint timing.

Use `--turn-media path/to/turns.json` to attach local scenes when the acoustic server advertises the corresponding image or video input. Each array entry corresponds to one committed microphone turn. Use `null` for an audio-only turn. An abandoned draft keeps its attachment for the replacement draft. The next commit advances the schedule and logs the kind and generation of any attachment. Relative paths resolve beside the manifest. Each image or video frame accepts an optional `sha256` field to verify the source bytes.

```json
[
  {"video": {"fps": 2, "frames": [{"path": "first.png"}, {"path": "last.png"}]}},
  {"image": {"path": "still.jpg"}},
  null
]
```

Pass `--trace-final-text` with `--events` to record final assistant text with each generation for a local evaluation. The [scene recall replay](../../experiments/phosphor-prism/replay_prism_visual_history.py) uses this option to score answers on identical spoken questions with the forward clip, the reversed clip and the clip omitted. It also requires above-threshold samples at the virtual speaker for each automated pass and saves a checksum-bound WAV per question for independent word review. The [prefill probe](../../experiments/phosphor-prism/probe_prism_scene_prefill.py) checks which audio, image, and video features reach the decoder for those questions.

Set `--commit-silence-ms` on the replay to match the deployed microphone client. Use the [scene speech scorer](../../experiments/phosphor-prism/score_prism_scene_speech.py) to stage the captured WAVs for `audit_playback_words.py` and verify its recognizer results against the registered answers. Missing or silent recordings stay in the denominator. A correct final text answer also needs the correct spoken words to pass this check.

For listening review, stage a second catalog with `--activity-window` and use the same flag when scoring that catalog. The diagnostic keeps every sample between the first and last above-threshold samples, plus up to 250 ms at each edge. It checks the trimmed PCM against the original speaker WAV before scoring. Keep the original full-recording result as the primary score and review disagreements against the original WAV.

Use the [blind scene listening tool](../../experiments/phosphor-prism/prepare_prism_scene_listening.py) to package the paired results. Give the reviewer the `listening/` directory, which contains the original WAVs and an editable worksheet. Keep the private key with the run receipts. The scorer verifies every recording and includes unreviewed or missing replies in the registered denominator. Reviews of virtual recordings and measurements of physical playback have separate evidence requirements.

The Prism experiment `probe_prism_virtual_duplex.py` runs this same client against the native server with two private PipeWire null sinks. It injects the frozen Boston and Baltimore requests through the capture sink's monitor and checks cancellation and subsequent playback on the separate output sink. Its output includes the client trace, monitor levels and fixture replies for semantic review. The monitor timestamps mark completion of captured Pulse blocks. Use a physical microphone and speaker to qualify acoustic latency and echo behavior.

Set `speech_expression` in the native server's profile or pass `--speech-expression` at startup. The five levels are 0 flat, 1 restrained, 2 natural, 3 animated, and 4 exuberant. Level 0 disables the original Talker's validated cue markup in spoken output. Levels 1 through 4 guide the backplane's choice of existing cues and emphasis. The effect depends on the generated reply and the Talker. The setting is optional.

For a pinned Prism video profile, `prism_video.frame_size` sets the square raster given to either native visual tower. Omit it for the 128-pixel default. The 256- and 384-pixel options support controlled visual transfer experiments. The 384-pixel setting matches the spatial grid produced by the stock Omni adaptive processor on the frozen square sign cohort. Wider deployment involves the input geometry and token budget of real clips.

### Phosphor Harness tools on Prism

Use the Phosphor Harness portal from the revisions pinned in the [Prism source manifest](../../experiments/phosphor-prism/SOURCE_MANIFEST.json). Follow the harness setup instructions to start the CPU tool portal from the matching adapter checkout. Make the harness and adapter Python packages available in the native Prism interpreter. [Phosphor Harness setup](https://github.com/robit-man/phosphor-harness)

Add the portal to the native Prism profile.

```json
{
  "phosphor_harness": {
    "url": "http://127.0.0.1:18214",
    "token_file": "state/portal.token"
  }
}
```

The native server loads the adapter's engaged live-call prompt above the profile instructions. Qwen4 uses low native reasoning by default in this profile. The model discovers exact schemas through the portal and receives a typed receipt for each committed action. Successful voice turns retain bounded projected audio and structured receipts within the same connection. A fresh connection starts a new recent conversation. The portal keeps its own persistent tool state.

Start `sophon-live-mic` with `--token-file` pointing to the same owner-only token file. Pass `--playback-prebuffer-ms 900` to use the Phosphor initial speech buffer. The transport records first PCM separately from playback start. Configure hardware and connector-backed tools in the local tool portal.

The `phosphor_harness.shell_timeout_s` setting limits foreground shell calls and defaults to 15 seconds. The receipt reports the applied limit. If a timeout or transport failure leaves the result unconfirmed, the runtime returns an error for the same call on a later round of that turn. Use a new observation to establish the current state before recovery.

## Original realtime tool replay

`prepare_duplex_v3.py` verifies the 100 released recordings against the pinned upstream scenarios, tool signatures, and mock APIs. `replay_duplex_v3.py` replays the frozen audio at real-time speed against a loopback Sophon worker and records PCM, captions, raw tool announcements, and deliveries of deterministic mock results. The replay records released schema and result-reference inconsistencies with the original expected calls. Use the released scoring procedure for benchmark comparisons. [Pinned Full-Duplex-Bench source](https://github.com/DanielLin94144/Full-Duplex-Bench/tree/35c6a95dfb0070341b148498d590b589e0f0ce55/v3)

`score_duplex_v3_tools.py` uses the pinned offline tool-selection, argument, and task-completion scorers on captured calls that received a local mock result. A complete capture is required by default. Semantic response scoring and audio latency use separate evidence.

`score_duplex_v3_audio.py` transcribes the aligned playback tracks with a pinned local Whisper checkpoint. It records first recognized words relative to the server's speech-stop events and bridge call timing from the same receipt. These timing diagnostics use the client capture clock. The upstream semantic response score requires its separate judge.

## Inkling video with Sophon speech

For the pinned Inkling comprehension profile, set `OMNI_COMPREHENSION_REASONING_EFFORT=none` if using the bounded video observation budget. The direct MP4 smoke returned visible text and Sophon spoke it after the change. The reversed direct MP4 clip still reached the token limit. Set `OMNI_COMPREHENSION_VIDEO_TRANSPORT=image_frames` to explicitly select the sampled-frame route. It requires a worker that advertises image support. The frame route correctly distinguished the original and reversed clips, and the original clip produced matching text with speech enabled. This transport sends ordered still images through the existing vision encoder.

A paired text-only run on GPU 2 used `OMNI_COMPREHENSION_MAX_OUTPUT_TOKENS=512` with both IQ3_XS and IQ4_XS. Both variants returned the exact forward and reverse colors for direct MP4 and ordered frames. Each variant passed three of five cases at 160 tokens and all five at 512. The 512-token result covers the synthetic color-order fixture.

## Reproduce the published Inkling audio holdout

Run the original IQ4_XS model and matching combined projector in the scoped llama.cpp worker on loopback. Confirm the artifact SHA-256s against the source manifest. The replay checks the published receipt, exact prompt and 555 clip IDs. Use the same output directory after an interruption. Existing receipts are reused after their clip identities are verified. Use `--plan-only` to check the frozen inputs or `--limit` for a prefix run.

```sh
python -m training_suite inkling-replay-holdout \
  --endpoint http://127.0.0.1:18795/v1/chat/completions \
  --model local-audio-bridge --manifest "$HOLDOUT_MANIFEST" \
  --published "$PUBLISHED_RECEIPT" --out "$REPLAY_DIR"
```
