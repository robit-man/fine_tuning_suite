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
