# December 27 duplex distribution

The operator requested deployment of the lower-latency experimental checkpoints. This distribution preserves the production qualification hold. Start with the [grafting guide](DUPLEX_GRAFT_GUIDE.md), the [artifact lock](DUPLEX_GRAFT_LOCK.json) and the [six-arm report](DUPLEX_REFERENCE_RESULTS.md).

## Exact assets

These immutable revisions identify the original experimental weight publication. Later model-card updates can carry the same file hashes.

| Repository | Revision | Selected component |
| --- | --- | --- |
| [Phosphor](https://huggingface.co/cudabenchmarktest/Phosphor/tree/45e9217a3ab4edb2a374dc669289712a533bd291) | `45e9217a3ab4edb2a374dc669289712a533bd291` | `backplane/mmproj-bf16.gguf`, step 90 |
| [Phosphor-Prism](https://huggingface.co/cudabenchmarktest/Phosphor-Prism/tree/29c80fd61a7de2a3eb5a4b81c2295829eaad2335) | `29c80fd61a7de2a3eb5a4b81c2295829eaad2335` | `connector/bridge.safetensors`, `connector/bridge_config.json` and `adapters/duplex-attention.safetensors`, step 120 |
| [phosphor-voice](https://huggingface.co/cudabenchmarktest/phosphor-voice/tree/6d001383f0f06ce12b481723795b828cff680736) | `6d001383f0f06ce12b481723795b828cff680736` | December 17 E2 and config, with published compatibility documentation |

The standalone E2 checkpoint matches both full bundles. The native speech stack uses the original Talker, HiFT and Chelsie conditioning. Only the target acoustic projection and Prism attention weights changed. The published `SHA256SUMS` files cover every staged artifact. The 9B GGUF rebuilt byte for byte in an offline environment using the selected projection, target vision and donor audio. The full Prism shard check read all three model files. The screened training manifest, 18 input registrations, every paired follow-up and the six-arm timing receipt matched their pins.

## Runtime and updater

Use [Phosphor Harness 0.4.131](https://www.npmjs.com/package/phosphor-harness/v/0.4.131) for both variants. Its [source](https://github.com/robit-man/phosphor-harness/tree/2027f5ac2419a3ae2ecf4272aef57f20f2ea6514) pins [the suite](https://github.com/robit-man/fine_tuning_suite/tree/b6f791883cd6baa0681d55bb6d5497abd5340e19). The initial 0.4.130 update installed both model sets and enabled the native 9B path. Its Prism client imported an older suite without the native floor policy. Version 0.4.131 loads the native client from the same source as the decoder. The earlier client remains available for legacy profiles.

For a supported Linux desktop install with `npx --yes phosphor-harness@0.4.131`. For an existing managed installation the update timer checks the registry and Hub revisions. The one-shot update unit normally returns to inactive after a successful check. Verify its result, the timer, the selected voice service and the active file paths.

```bash
systemctl --user start phosphor-update.service
systemctl --user show phosphor-update.service phosphor-update.timer phosphor.service -p ActiveState -p Result
source "$RUNTIME/service.env"
"$tools_python" "$code/scripts/fetch_phosphor.py" "$weights" --native-graft phosphor
"$tools_python" "$code/scripts/fetch_phosphor.py" "$weights" --native-graft prism
journalctl --user -u phosphor.service -o cat --no-pager -n 200 | grep -E 'duplex_turn_policy_ready|listening|loaded multimodal model'
```

Both checks should print `native`. For the 9B service inspect `http://127.0.0.1:18215/props` for two slots and `http://127.0.0.1:18213/health` for the speech worker. Verify the active projector and the policy event that identifies the selected model. A ready file, a model hash and a successful audio turn each establish different facts.

The updater stages the projector, both descriptors, the Prism connector pair, attention adapter and profile. It verifies the expected bytes and keeps prior files under `weights/.previous/`. It uses a separate restart marker for the managed Prism backend. Repeated checks on the same revisions downloaded zero changed files. A custom weights directory remains under operator management. For a rollback use the immutable parent revisions in the lock and their matching runtime. Restore the entire pair and profile together. Recheck the model path and turn policy after restart.

For a local managed Prism installation, ensure the registered native backend uses the latest `current/scripts/run_prism_backend.py`. Its local profile must point to the pinned Qwen4 trunk, Omni donor, tokenizer, vision processor and local authenticated Portal. The backend verifies the managed files and applies the connector and adapter together. The host placement in the portable profile supports a smaller decoder budget. For the measured resident placement, set `PHOSPHOR_PRISM_RESIDENT=1` in that backend's launch environment, install the original recurrent kernels and allocate at least 66,000 MiB to the decoder with additional speech capacity. Verify the actual expert placement in the ready event. The workstation broker allocated 66,500 MiB for the decoder and 8,500 MiB for the Talker. The 9B desktop startup used a separate 35,000 MiB budget for a full 16-slot Talker warmup and two 9B inference slots. The measured 9B replay used a smaller speech-worker budget.

Jetson AGX Orin devices with 32 GB shared memory use 9B and cache the Prism graft files. The resident 35B tensor estimate alone is 59,496.7 MiB. Keep the full 35B trunk on a suitable workstation. The updater also checks optional learning dependencies. Voice checks should include both the actual service and any optional learning modules required by the intended deployment.

## Installed state

The workstation and both 32 GB Jetson AGX Orin devices installed 0.4.131. The public package matched the local tarball and all 94 packaged files. The 423 harness tests and 19 subtests passed. Both native replay preflights resolved their registered inputs. The two devices verified the 9B projector, Prism connector and attention hashes, the pinned suite commit, the 9B floor event and both health endpoints. Both services were listening with two slots. Their updater timers were active. The optional Neural Commits source was unavailable during the first Egg's upgrade. Episodic memory remained available.

The workstation first loaded the 9B projector and started the native floor on two inference slots. After releasing that GPU scope it started the 35B backend and original Talker. The live endpoint reported an active Qwen4 floor, the expected adapter digest, no host expert layers and the selected mixed precision placement. Its authenticated microphone client reached listening state.

A physical check played the original cloud recording at unity gain through the current Bluetooth output and captured it on the workstation USB microphone. The microphone reached a peak frame RMS of 0.0356 over an idle level of about 0.0088. It did not start a turn. This attempt yielded no physical response latency. A separate diagnostic delivered the same recording through the production client's temporary virtual input with the physical speaker selected. The server emitted first nonzero PCM 4.306 s after commit, and the client drained playback. The physical microphone was restored. The separate 18-case replay results remain the basis for the parent comparison.

## Acceptance

The [December 28 Egg measurements](EGG_FIRST_SPEECH.md) found zero of twelve released recorded-input turns below three seconds. The physical trial on Egg 1 reached its speaker monitor at 60.535 s and was interrupted. Egg 2 missed the prompt. The CUDA and early playback experiments failed the latency and continuity gates.

Use the original WAV/PCM clock and separate physical capture for device latency. A startup check verifies the selected weights and path. The three-second target requires physical trials, including missed turns and interruptions, and held-out tool and multimodal checks. See [the work orders](DUPLEX_WORK_ORDERS.md) for the qualification protocol.

## Laptop capture repair, December 28

The laptop update timer ran at 23:15 Pacific and found 0.4.131 on npm's `latest` tag. The 0.4.135 fix was on `jetson`. A one-time invocation of the installed updater requested 0.4.135, verified its published integrity and refreshed the managed bundles. The timer remained enabled. The installation uses the 9B native Phosphor path on an RTX 3080 Laptop GPU with two 8,192-token slots, all language layers and the audio projector on CUDA. The larger context left 713 MiB free and the launcher stepped down.

The laptop's [Phosphor](https://huggingface.co/cudabenchmarktest/Phosphor/tree/977da2ae9c94266c41d9b8c99458a4a9cf7202f3) and [Phosphor-Prism](https://huggingface.co/cudabenchmarktest/Phosphor-Prism/tree/c8efe9bf71460ea6365af76c61e227d2d16079b4) manifests matched the current Hub revisions. The six independent file hashes covered the active 9B trunk, the step-90 projector, E2, Talker, and the cached Prism bridge and attention adapter. E2 matched [phosphor-voice](https://huggingface.co/cudabenchmarktest/phosphor-voice/tree/ef9695d415a802b802435f447487708031307ea0). The loader returned `native` for both descriptors. The active service selected Phosphor. Its update found the existing weight files current.

The first 0.4.135 invocation repeatedly revised the same draft as microphone activity resumed. At 1,500 frames the session raised a buffer error and systemd restarted it. The [runtime change](https://github.com/robit-man/fine_tuning_suite/commit/25e7d5bffccad192c66ae7bec39034b3623ccdba) gives local microphone capture a rolling 30-second window. A committed turn consumes only the remaining part of its immutable snapshot. The native capture clock uses the pinned Silero detector for speech activity and retains the 9B acoustic floor decision. The three Sophon questions used for the Egg comparison produced three drafts and zero revisions with the new detector. The original energy detector produced 13 drafts and ten revisions. This was a detector replay with the silent fallback, without live model inference.

The [0.4.136 desktop build](https://github.com/robit-man/phosphor-harness/commit/f84aeae4e49fa0efae59db520eaddc3609e4eb6e) stayed up past that buffer limit. The laptop still detected other audio from the speakers. The selected speaker monitor and raw microphone had a 0.62 correlation between their 20 ms energy levels. The [0.4.137 desktop build](https://github.com/robit-man/phosphor-harness/commit/626685b9c663a4369257e2976aa3e0cc48ef728b) uses [PipeWire monitor mode](https://docs.pipewire.org/page_module_echo_cancel.html) to include the entire selected speaker mix in the echo reference. The new route produced no speech or draft events over a 17-second check while another application was playing. The new process and microphone mapping were scoped to the live session. The recorded-input validation route retains the dedicated playback monitor.

The [npm release](https://www.npmjs.com/package/phosphor-harness/v/0.4.137) matched the local archive and the laptop's 94 packaged files matched the release build. The native suite passed 58 tests. The harness passed 430 tests and 19 subtests. On the physical microphone the first turn committed and sent non-silent PCM to the speaker stream 5.035 s after commit. Playback requested nine refills before an interruption. The next turn was ignored and the service returned to listening. A later turn ran response review, acoustic addressee classification, intent assessment and multimodal inference. One interruption assessment hit its 35 s timeout. At 23:54:16 systemd received a stop request during model review. The service stopped cleanly without a restart. These observations establish capture behavior and a speaker-stream event. They leave uninterrupted reply completion and physical first-speech latency open.

## December 29, 2026 · Tool handoff and speech continuity on the Eggs

The [local 9B harness](https://github.com/robit-man/phosphor-harness/tree/655765e2f1ef7f654a1947b0a1f4cc2e363507a3) uses the existing Sophon acoustic decision and an initial menu containing Bash, delegate and conversation disposition. The same native decoder produces the opening and chooses the capability family. Only the selected schemas are brought forward. A committed call must pass validation before dispatch. The original audio, calls and returned data stay with the task. The tray exposes the local system message and the option to restore the profile default. The 35B remote backend has its own tool execution. The three Hub updates cover runtime configuration, architecture and component hashes. The weight files retain their prior hashes.

A separate one-token selector took 10.454 seconds of prefill on the hybrid-4 placement. The 0.4.139 synthetic clock test issued a silent Bash call and timed out after 90 seconds. The 0.4.140 synthetic clock answer lacked a tool result and was wrong. In a live turn on Egg 1, the model spoke a short opening and dispatched delegate at 30.676 seconds after commit. It reached get_current_time after 114.8 seconds. The speed and grounding gates remain open.

### Playback diagnosis

Both devices used the pinned Talker and original speech profile. Egg 1 had 23 backplane layers on CUDA, a saved context limit of 4,096 tokens per slot and memory recovery active. Egg 2 ran all layers on CUDA. The matched segment was 7.24 seconds of 24 kHz mono PCM on both devices.

| Path | Synthesis time | PCM per second of wall time |
| --- | ---: | ---: |
| Egg 1 · 0.4.140, recovery | 9.514 s | 0.761 s |
| Egg 2 · 0.4.138 | 3.608 s | 2.007 s |
| Egg 1 · 0.4.141, single-slot Talker graphs | 3.900 s | 1.857 s |
| Egg 1 · 0.4.141, repeated segment | 3.534 s | 2.048 s |

These are renderer timings. Version 0.4.141 retains the measured context cap and rechecks headroom on a fresh start. It restored the Talker graphs even with the hybrid backplane. The device still reported 10,706 MiB available after Talker startup and chose 23 GPU layers.

The live service took 55.66 seconds to submit and drain 28.96 seconds of already buffered PCM. The matched 7.24-second segment took 22.575 seconds through the selected USB speaker using pacat. A repeat with a 100 ms PulseAudio buffer took 28.112 seconds. The ALSA device repeatedly reported XRUN while PipeWire owned the playback stream. A separate 2.48-second sample took 5.15 seconds on that path and 2.525 seconds through direct ALSA. A 7.88-second speech sample completed in 7.963 seconds on the same ALSA output at the existing volume. The listener confirmed continuous speech. That standalone test bypassed the echo reference and triggered a microphone turn.

The setting introduced in [Phosphor Harness 0.4.142](https://www.npmjs.com/package/phosphor-harness/v/0.4.142) resolves the selected USB speaker to its ALSA card and device. It uses 200 ms of hardware buffering and 20 ms periods. The same PCM goes to a private echo reference when cancellation is enabled. The setting is saved in the installation preferences. Egg 2 retains its working PulseAudio route.

### Stable package and automatic updates

The [0.4.142 USB player](https://github.com/robit-man/phosphor-harness/commit/655765e2f1ef7f654a1947b0a1f4cc2e363507a3) opened the selected USB device with aplay during live speech. A tool turn still had underruns and ended in generation_failed after 1,309,440 PCM bytes were submitted. The echo input pointed at the default desktop monitor. Version 0.4.143 drained completed segments and bound echo cancellation to a private sink. The initial echo writer still blocked the hardware. Two complete 2.48-second clips took 4.022 and 3.670 seconds with underruns.

[0.4.144](https://www.npmjs.com/package/phosphor-harness/v/0.4.144) uses a nonblocking echo copy. The same two clips took 2.611 and 2.599 seconds on the selected USB device without a reported hardware underrun. The reference lost eight and fifteen blocks respectively. The tests exercised an isolated player while the installed service was listening. They establish device delivery time and leave echo rejection and live response speed open.

The [stable source](https://github.com/robit-man/phosphor-harness/tree/91ecb08c97f6bc94e93a20153145ab844929f495) uses the pinned Silero detector for speech activity on both native clients. Native Prism retains its four-way acoustic decision, private preview and commit fence. When the client stops consuming microphone frames for ten seconds, it reconnects. This addresses the workstation's stale hearing state, observed with no active recording process. The client fix uses the existing 35B graft. The measured 9B results apply to the named Egg configuration.

The public release uses npm's `latest` tag. The installer checks SHA-512 integrity and preserves the user's model selection, settings and pause state. The source test suite passed 448 tests and 23 subtests. The package SHA-256 is `722db6542346ebbe09db83aed56d8f90bbf45814cf7f1d12bbe5d0170bac6ceb`.

The published archive matched all 96 files on GitHub main. The installed systemd update services accepted the release on both Eggs, the workstation and the paused laptop. All four matched eight checked runtime files. On Egg 1 the original 7.88-second sample rendered in 4.325 seconds and took 8.055 seconds through the installed direct ALSA player. The device returned success without reporting an underrun. The reference missed 79 blocks. The microphone stayed in listening mode during this isolated playback. Both Eggs were listening on the new release. Egg 1 used 25 GPU layers with the direct USB route. Egg 2 retained its existing output. The laptop remained paused. The suite passed 31 tests for speech boundaries, native floor decisions, the live client and native replay.

### Workstation Prism

The 0.4.131 client had a stale hearing event from December 27 and no capture process. During the stable update a second backend start encountered a pending decoder reservation. The incomplete backend stopped. The broker cleared the abandoned reservation at 12:00:24 Pacific. The GPU1 fit check returned 75,000 MiB and the managed service reacquired its original 66,500 MiB and 8,500 MiB scopes. The 35B model loaded its existing duplex adapter and completed the native warmup. The client reconnected to the production backend and opened the USB microphone with Bluetooth playback. The updater finished successfully. Over the first 96 seconds of listening the client recorded 96 idle input discards and zero speech detections. A separate recorded-input client received WebSocket close code 1013 because the live session held the available connection. That attempt produced no first-speech measurement.

### Egg 1 · live speech and tool follow-up

The three live replies after the 0.4.144 update logged no retained turns and no tool calls. The most recent had 38 characters, 9.72 seconds of PCM and first speaker submission 3.753 seconds after turn commit. The echo copy missed 96 blocks. These logs did not contain the speaker's words.

A separate recorded-input diagnostic used the original 1.88-second spoken clock request, SHA-256 `fa7fd47ec17e48491f705634ae58456346342c5ee91be5d6df3a6cdcab3300bc`, with the resident 9B server, the selected Omni Male preset and the local tool portal. The independent recognizer recovered the request. The original first-turn menu produced two incorrect time answers with no tool call, even when the transcript was available. A separate candidate asked the speaker to repeat the correctly recognized request. These misses are distinct from the live complaint.

The same spoken introduction rendered in 6.88 seconds of PCM when issued as partial word updates. A single finalized submission produced 3.72 seconds of PCM on Omni Male and on the default voice. Independent recognition of the complete render recovered the full sentence. The new release keeps tentative speech private until the model proposes a complete sentence or a validated opening. It exposes a small set of direct read capabilities in addition to local Bash and delegated discovery. An actual tool call still requires a committed turn and passes through the existing permission and argument checks.

The [0.4.145 source](https://github.com/robit-man/phosphor-harness/tree/8c32522ec75b55ad1a5e2e3894db8162d8ccdf3a) warmed the native prompt, then issued a spoken acknowledgment with a real clock call. The tool returned in 0.005 seconds. The opening yielded 1.71 seconds of PCM. The final answer included the verified local time. The first PCM arrived in 7.422 seconds and the entire turn took 25.613 seconds, including 8.914 seconds of task review. Timing starts at entry to the diagnostic with the original input already available. These results qualify the selected model, tool dispatch and renderer with recorded input. The playback and physical microphone path require their own checks.

Egg 1 entered memory recovery after an idle context expansion at 12:21 Pacific. The new worker retained a 4,096-token window and the hybrid-23 placement but lost Talker graph capture. [0.4.146](https://github.com/robit-man/phosphor-harness/tree/dbb88267c40ac46de8c0a64e7fc2e92f0857567c) retains normal acceleration on a planned idle expansion. It limits automatic expansion to GPU-resident placements. A pressure retry still returns to the conservative profile. The GitHub source archive matched all 96 local package files. The installer used the verified source while the npm registry was propagating the new version.

On the installed 0.4.146 service, the first physical test played the 1.88-second clock recording through the USB speaker at unity. The array microphone recorded a 25-character transcript. The 9B model chose `get_current_time` and the tool completed in 0.008 seconds. The first non-silent submission came 4.420 seconds after turn commit and 6.24 seconds after the stimulus finished. The acknowledgment produced 3.72 seconds of audio. After about seven seconds of silence, the final answer produced 6.48 seconds. All 489,600 bytes reached the player. ALSA reported no XRUN in the monitored interval. The review step alone took 6.87 seconds. The first-speech clock stops at submission, before any hardware playback delay.

The second test played a 3.56-second question about available memory using the selected Talker voice. The original 16 kHz recording had SHA-256 `4ab51aeeb44479148acad1aba21a2e2b78728348a53812b9124a1de927d46d3d`. Independent recognition recovered the request. The live input contained 27,520 bytes including the 200 ms silence window. Recognition returned an empty transcript and the reply used no tool. The first non-silent submission took 2.722 seconds after commit and 4.09 seconds after the end of the recording. All 266,880 bytes reached the player. The faster turn missed the request. Two further plays during microphone diagnostics yielded no speech onset.

### Egg 1 · USB capture clock and device ownership

| Path | Raw PCM duration | Cancelled PCM duration | Wall time |
| --- | ---: | ---: | ---: |
| Egg 1 · PipeWire, original route | 3.16 s | 3.34 s | 8 s |
| Egg 2 · PulseAudio, same array type | 8.00 s | 7.98 s | 8 s |
| Egg 1 · after 8,192-token expansion | 2.88 s | 3.34 s | 8 s |
| Egg 1 · after USB profile reset | 3.10 s | 3.72 s | 8 s |
| Egg 1 · after isolating onboard audio | 7.92 s | 7.96 s | 8 s |

The Egg 1 idle rate checks used simultaneous 16 kHz capture on the physical source and on the service's echo route. A direct PipeWire recorder independently showed the slowdown. A scoped clock adjustment also missed real time. Direct ALSA captured five seconds in 5.027 seconds. Restoring the desktop profile left the server unresponsive. After an audio restart, the PipeWire thread again stalled while holding only the Jetson's onboard APE capture and playback devices. A per-user WirePlumber rule at `~/.config/wireplumber/main.lua.d/51-phosphor-platform-audio.lua` disabled `alsa_card.platform-sound` on Egg 1. That host change affects onboard audio. The USB profile returned to `output:iec958-stereo+input:analog-surround-51` and Phosphor reconnected.

The desktop peak meter then held the USB speaker. Three genuine replies failed on `aplay` with `Device or resource busy`, followed by further failures after the diagnostic captures. A first-PCM event from a write into a pipe can precede a failed hardware open. Require actual device ownership and a completed drain when evaluating these failures.

Direct ALSA captured 300 consecutive 20 ms frames in six seconds while the array's speaker played the original test input. The processed microphone reached 0.97 speech probability. A first SpeexDSP filter on the processed channel still reached 0.81. Using the four raw channels and the synchronized hardware reference reduced the playback interval's peak speech probability to 0.01. A later window after playback reached 0.61. The test measured playback leakage with no controlled simultaneous speaker. It leaves interruption accuracy open.

### Egg 1 · automatic ALSA duplex

[Phosphor Harness 0.4.147](https://github.com/robit-man/phosphor-harness/tree/b69b284f790748b05ca99d7ba7bf1010a30b4880) selects the paired six-channel array when the user has enabled direct USB playback and echo cancellation. The service saves the USB profile, releases its desktop PCM handles, and restores the profile at shutdown or recovery. The tray reads the microphone level from the listener. The selected 9B weights, original Talker and voice preset remained in use. The installer reported that the optional Neural Commits source required Git authentication. Standard episodic memory remained available.

The package passed 450 tests and 23 subtests. The source archive matched the 98-file npm payload after normalizing the package prefix. The installed service matched all 81 runtime files. The [published archive](https://www.npmjs.com/package/phosphor-harness/v/0.4.147) had SHA-256 `c39878ae9a5c852bac0a842050ebbf36f8ce6b39dee2151140600ea6a3eb4f09`. Both the capture and playback processes held the USB hardware while the response played.

| Input | Transcript characters | Commit to first speaker submission | PCM submitted | Outcome |
| --- | ---: | ---: | ---: | --- |
| Live turn 1 | 21 | 5.696 s | 21.08 s | Returned to listening |
| Standalone speaker test followed by turn 2 | 0 | 8.099 s | 14.16 s | Unwanted turn |
| Live turn 5 after the user resumed speaking | 32 | 32.000 s | 8.64 s | Returned to listening |

The second turn followed a 1.88-second playback check that drained in 1.99 seconds without an ALSA underrun. The listener detected speech during the check. Two earlier drafts on the third interaction were superseded before commit. After the first native proposal the model ran separate addressee, admission, public reply, verification, speech and conversation checks. The log contains character counts and tool events. It cannot establish whether the response answered the request. All three completed turns submitted their full PCM without a reported XRUN. No completed tool calls appeared in those turns. The latency goal was missed.

Two further turns on 0.4.147 submitted 783,360 and 1,322,880 bytes. The first had an empty transcript. The next retained 29 characters. The recorded first submissions came 8.036 and 8.273 seconds after commit. The microphone reported an overrun of at least 221 ms between those turns.

An initial update attempt stopped before installation because the reserved card was absent from the desktop device list. A later restart of the older service encountered a four-second timeout in `arecord` shutdown. The supervisor restored the desktop profile and the service recovered automatically.

### Egg 1 · live upgrade with the array reserved

[Phosphor Harness 0.4.148](https://github.com/robit-man/phosphor-harness/tree/7baa8cd5cb41ee2d5999425f35f720a4e76ccbd8) checks the active USB route and readiness marker during an upgrade. The recorder reads at the same 20 ms cadence with a one-second hardware buffer. It closes its output pipe before waiting on shutdown and bounds recovery time. An empty transcript on the hardware reference route now prompts an acoustic recheck against the original PCM. When both recognizers find no intelligible speech, the turn ends without public speech or tool dispatch. A rejected opening with recognized words gets one native retry with the same tools and dialogue before the general recovery path.

The build passed 453 tests and 23 subtests. Its local package SHA-256 was `e923c79d16931ad2122346087128ce5b5ebaac3c8a9be9c778f7ddaf53f93b45`. The in-place installer found the reserved card while 0.4.147 was listening and verified the 98-file source archive.

The [published archive](https://www.npmjs.com/package/phosphor-harness/v/0.4.148) matched the local build byte for byte. The installer verified all 81 runtime files and returned to listening with the accelerated 9B decoder and original Talker. The USB input was owned by `arecord`. Its ALSA application pointer advanced by 128,003 samples in 8.0 seconds. The hardware reported 320-sample periods and a 16,000-sample buffer at 16 kHz. A standalone speaker check submitted 90,238 bytes for 1.880 seconds of speech. The device entered running and draining states, returned success in 1.986 seconds and closed without an XRUN. The listener remained idle.

A separate run used the original 1.88-second recorded clock request, the loaded 9B model and the active local tool portal with the original voice. Recognition recovered the full request. The first native decode selected `get_current_time` with a spoken acknowledgment. Dispatch succeeded in 0.005 seconds. The first PCM arrived 4.223 seconds from diagnostic entry, with the entire recording already available. The final answer included the local date and time. The native follow-up took 3.338 seconds and task review took 5.122 seconds. The complete run produced 547,200 bytes in 15.659 seconds. No physical playback occurred in this diagnostic.

The [Phosphor](https://huggingface.co/cudabenchmarktest/Phosphor/tree/9e450e64c82697fbd7ee6a6e6a8b27ec67b5a071), [Phosphor-Prism](https://huggingface.co/cudabenchmarktest/Phosphor-Prism/tree/92e5546d8c3d609cb1a83e4ec228520efbf34d48) and [phosphor-voice](https://huggingface.co/cudabenchmarktest/phosphor-voice/tree/e2c9f59d2cbaf86a9057b902d1538dfd4941f604) repositories have verified release documentation. The remaining files in each repository matched their prior object IDs.

Egg 1 runs the candidate from the `duplex` tag. The stable `latest` tag remains at 0.4.144. The live five-second gate remains open. The final release needs a fresh spoken request on the installed microphone, an observable native action and a completed reply on the USB output. The recorded trial and standalone playback check establish separate component results.

At 13:14 Pacific the installed listener detected an additional sound. Independent recognition returned zero characters, the native acoustic checks ran for 4.215 and 3.013 seconds, and the service logged `turn_ignored` with zero PCM bytes and no tool action. The available log does not establish what sound reached the microphone. The service returned to listening without a restart.

### December 29 · Shared streaming and unattended release

Both Jetson devices reported the same [Phosphor Hub revision](https://huggingface.co/cudabenchmarktest/Phosphor/tree/9e450e64c82697fbd7ee6a6e6a8b27ec67b5a071) for the 9B model, acoustic projector, E2 model and Talker. Their model and projector file sizes matched. Both used 99 GPU layers and two inference slots. Egg 1 was on 0.4.148 with direct ALSA, memory-mapped weights and 4,096 tokens per slot. Egg 2 was on 0.4.144 with PulseAudio and 8,192 tokens per slot. Egg 2 had a custom system message. Egg 1 used the profile default.

The previous Egg 1 turns buffered 1.12, 8.16 and 7.52 seconds of PCM before submission. The most delayed reply reached the playback queue at 31.633 seconds after commit and first submission at 32.000 seconds. The last two detections on 0.4.148 yielded empty transcripts and were ignored. Egg 2 buffered 480 ms on five consecutive completed turns. The first submissions came 2.466, 4.059, 1.546, 1.573 and 8.793 seconds after commit. The last had an empty transcript. These are local event clocks on different live conversations.

The selected Talker rendered the acknowledgment and final answer from the previous recorded-input diagnostic on Egg 1. The acknowledgment produced 5.40 seconds of audio in 3.19 seconds. The final answer produced 6.00 seconds in 3.342 seconds. The first packets arrived at 0.709 and 0.609 seconds after the two synthesis requests. The next packets arrived 120 and 104 ms later. The largest subsequent packet intervals were 288 and 273 ms. After receipt of the first packet neither renderer fell behind an ideal continuous playback clock.

The [0.4.149 source](https://github.com/robit-man/phosphor-harness/tree/0a1a44dddc3d000fbb30585ffab2f03a539faad8) uses the same native startup rule on both drivers. It permits a complete conversational sentence with independent speech evidence while the decoder continues. Tool openings wait for the validated call and all public output still requires acoustic commit. A replay of the first five packet sizes and timings from each renderer in the playback decision code reached readiness on the second packet with 480 ms of PCM on both drivers. The replay measures readiness in the queue. It does not measure physical speaker start.

The repository release command ran 456 tests and 23 subtests in a clean export of the committed tree. It pushed the commit and `v0.4.149` tag together and verified the source of all 98 archive files. The [public package](https://www.npmjs.com/package/phosphor-harness/v/0.4.149) was 596,161 bytes with SHA-256 `29b931fbac62930ab1f06d9977eee730b11220c0a64a5e33d87403cacde9202b`. The automated promotion checked that same archive and commit again before switching `latest`. The three remote devices independently read the new version and integrity field from npm. Their installed versions were still on the previous releases while waiting for the next timer cycle.

The 14:45 Pacific timer run upgraded all four devices. Each matched all 81 installed runtime files against the public package. The laptop installation completed in 17.087 seconds and remained paused. The workstation restarted the managed Prism backend once. Its 66,500 MiB decoder and 8,500 MiB Talker scopes returned to active and the listener reconnected. Both Egg services resumed listening. Egg 2's update took 124.475 seconds. Egg 1's took 147.877 seconds. The optional Neural Commits source was unavailable on Egg 1. Egg 2 continued to log idle memory encoding errors.

An archived 2.32-second utterance played through Egg 2's USB speaker and drained in 2.382 seconds. Neither listener opened a new turn. That test produced no speech-start measurement. The installed 9B backplane on Egg 1 selected a split placement. The full mapped GPU plan required 11,127.68 MiB including the reserve. Available memory after Talker warmup was 10,761 MiB. The selected 23-layer CUDA plan used a CPU projector and balanced decoding. Egg 2 retained full GPU placement.

The same original clock recording used on 0.4.148 was tested on the updated resident 9B backplane. The model issued `get_current_time` and the real call returned in 0.004 seconds. First PCM took 8.519 seconds from diagnostic entry, including 1.001 seconds of independent recognition and 6.973 seconds of native decode. Follow-up took 8.154 seconds and final task review took 8.602 seconds. The complete turn took 27.091 seconds. The earlier mapped placement took 4.223 seconds to first PCM. These are separate recorded-input trials with different model placements. The playback queue was outside this clock.

### Automatic placement recheck

[Phosphor Harness 0.4.150](https://github.com/robit-man/phosphor-harness/tree/f4731cb35fbc0dc025c2a1f8cecd2e64c5252fc1) checks new samples for up to twelve seconds when the mapped placement is within 1 GiB of fitting after warmup. A split native Jetson placement can retry once after sustained idle headroom. The estimate counts available host memory and anonymous memory held by the resident decoder. It excludes the file-backed weight mappings. The supervisor releases its old workers and measures actual headroom before admitting the replacement, with the configured reserve and original two-slot context budget. A failed promotion does not trigger another idle restart.

The Git tree release suite passed 458 tests and 23 subtests. The pipeline compared the 98-file [npm archive](https://www.npmjs.com/package/phosphor-harness/v/0.4.150) with the tagged GitHub commit. Its 597,001 bytes matched SHA-256 `948eb2e5245fd6c7eaebded8f7b85b44e770ce441dca88f0291dfa2c815a78ea`. The pipeline promoted the same artifact to `latest` at 15:02 Pacific. The [Phosphor](https://huggingface.co/cudabenchmarktest/Phosphor/tree/dd034093c46f6395af98a4a363da3c4aaadd7d8e), [Phosphor-Prism](https://huggingface.co/cudabenchmarktest/Phosphor-Prism/tree/5e7f4aa958ac710110f5e36304a8b27085389a34) and [phosphor-voice](https://huggingface.co/cudabenchmarktest/phosphor-voice/tree/7b3156f9a4da82a5527465f842ad8f45bec2f8eb) documentation now references the same release. All non-documentation file identities matched the prior revisions.

The 15:15 Pacific update timers installed 0.4.150 on all four devices. On each, all 81 installed runtime files matched the npm archive. The updater recorded 17.618 seconds on the laptop, 116.293 seconds on the workstation, 123.113 seconds on Egg 2 and 163.657 seconds on Egg 1. The laptop stayed paused. The workstation restarted Prism once and reacquired its two GPU1 leases. Both Eggs and the workstation returned to listening. Egg 1 reported the optional Neural Commits source unavailable and retained ordinary episodic memory.

Egg 2 loaded 99 CUDA layers and 8,192 tokens per slot. Egg 1 measured 10,233 MiB after Talker warmup and selected 18 CUDA layers with 4,096 tokens per slot. The ALSA application pointer advanced 128,002 samples in eight seconds on the 16 kHz six-channel device. This verifies capture cadence. The diagnostic used the original 1.880-second clock question against the resident 9B backplane with thinking disabled. The microphone, turn detector and speaker were outside the diagnostic clock. On the split placement the first PCM arrived in 7.109 seconds. The model issued `get_current_time` successfully in 0.005 seconds and finished the turn in 34.680 seconds.

The idle retry released the split decoder and measured 11,144 MiB after the next Talker warmup. The supervisor loaded the mapped 99-layer CUDA plan with the original 4,096-token slots and accelerated profile. The service resumed listening at 15:24:48 Pacific. The capture pointer advanced 127,987 samples in eight seconds. With the same input and tool set, first PCM arrived in 4.277 seconds. The clock call returned in 0.004 seconds. The turn finished in 15.909 seconds. The reduction in first PCM was 2.832 seconds for these two diagnostic runs.

Neither Egg logged a live speech turn during this observation window. The five-second microphone-to-speaker gate and sustained playback continuity remain open on both devices. Egg 2 continued to report `invalid_encoding` during idle memory consolidation while listening. The repeat errors need separate diagnosis.
