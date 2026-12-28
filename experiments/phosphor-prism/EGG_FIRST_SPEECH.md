# Phosphor 9B first speech on Jetson AGX Orin

December 28, 2026. Both 32 GB Eggs run Phosphor Harness 0.4.131. Neither device qualified for sub-three-second speech. The 2.232 s replay median in the [workstation results](DUPLEX_REFERENCE_RESULTS.md) belongs to an A100. The [distribution check](DUPLEX_RELEASE.md) verified startup and the selected files. The following measurements cover the actual Egg services.

## Assets and clocks

Both devices used the entire 9B Q4_K_M model for acoustic floor and reply inference in two slots. Both loaded the step-90 projector, with SHA-256 `8f9f48787e777265aa2b5a7ccdd4debd01613a8f3517da1a1bce9630ec0dc568`. The language weights have SHA-256 `852922174ee4f76621df26105333f1dfe2171cdfb60ebe5a4b013836681a8a77`. The [published projector](https://huggingface.co/cudabenchmarktest/Phosphor/blob/977da2ae9c94266c41d9b8c99458a4a9cf7202f3/backplane/mmproj-bf16.gguf) matched both installations. No second language model generated responses. The native Sophon Talker used E2 and the pinned Chelsie conditioning.

Receipts and temporary test scripts are in `/eval/fine-tuning-suite/phosphor-prism/receipts/egg-first-speech-20261228.CUjLbE`. The local `generated.zip` archive has SHA-256 `3e01fa7d50fc5d66fe7d90d2bc30cec454c30391a55ea3d1f98891c6969b27e4`. Its manifest records each original 16 kHz PCM16 digest, the voice and model hashes and the last voiced 20 ms input frame. The questions were “Why is the ocean salty?”, “How does the moon affect the tides?” and “What makes a rainbow appear after it rains?”

## Physical input

The original cloud prompt played at unity gain through each device's selected ReSpeaker output at its existing volume. The live microphone and echo cancellation ran throughout. `egg1.json` and `egg2.json` retain the route names, event times and waveform alignment. The reference clock uses the last voiced frame of the input aligned to the physical output monitor. The response clock uses the harness speaker-stream monitor. This setup gives an estimate at the audio routes. It has no independent acoustic clock at the listener.

- Egg 1 reached the response monitor after **60.535 s**. The model ran a 60.338 s request with thinking disabled. First PCM reached the player 59.079 s after commit. A second commit interrupted the reply. The trial failed the single-turn gate.
- Egg 2 had no commit. The output monitor matched the prompt with 0.9999 similarity. The microphone peaked at 126 and the echo-cancelled stream at 262 on the signed 16-bit scale. Even the peak was below the native energy floor of about 393. The response monitor remained silent.

## Recorded input, live playback

The private validation socket supplied recorded frames at the capture boundary. The live service performed endpointing, native inference, speech synthesis and playback. `virtual.py` paced 20 ms packets and measured from the sent last voiced frame. The first monitor block at or above 200 absolute PCM16 counts marks speech. The service also logged first generated PCM, first non-silent player write, commit and completion. The speaker-stream monitor precedes the physical transducer.

Each device ran each of three questions once with its installed Auto policy and once with `enable_thinking=false` forced on every chat request. The order alternated between modes and reversed across devices. Each six-turn sequence retained regular conversation history. The actual outbound native reply requests all had thinking disabled, including Auto. These turns measure the two policies on ordinary speech. They cannot estimate the cost of an enabled reasoning pass.

Times below are seconds from the last voiced frame to the first active monitor block. Each row includes every requested turn.

| Build | Egg | Mode | Ocean | Moon | Rain | Median | Under 3 s |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| Released | 1 | Auto | 12.361 | 53.288 | 35.048 | 35.048 | 0 of 3 |
| Released | 1 | Off | 15.649 | 18.972 | 30.359 | 18.972 | 0 of 3 |
| Released | 2 | Auto | 9.991 | 20.860 | 15.488 | 15.488 | 0 of 3 |
| Released | 2 | Off | 33.470 | 16.586 | 14.052 | 16.586 | 0 of 3 |
| Cache and playback | 1 | Auto | 7.128 | 9.288 | 8.714 | 8.714 | 0 of 3 |
| Cache and playback | 1 | Off | 7.894 | 7.538 | 9.429 | 7.894 | 0 of 3 |
| Cache and playback | 2 | Auto | 4.474 | 4.334 | 4.167 | 4.334 | 0 of 3 |
| Cache and playback | 2 | Off | 3.989 | 4.579 | 4.114 | 4.114 | 0 of 3 |

The released arm used two slots, automatic context, Q8 KV and adaptive playback. The first cold response on Egg 2 took 14.863 s to generate PCM. On its other five turns, the first PCM arrived within 2.553–2.901 s. The adaptive buffer delayed the first monitor block by another 7.353–18.307 s. Egg 1 used a hybrid GPU and CPU placement with CPU acoustic projection. Its first PCM took 9.568–14.431 s.

The `opt.py` trial used 16,384 total context tokens, a separate cache slot for each of the response and floor requests, a 2,048-token tool schema budget and the existing tool discovery interface. The adaptive startup delay was relaxed for approved speech once the configured lead was available. The rest of the release fences remained active. Egg 1 used 28 GPU layers with the CPU projector. Egg 2 used all GPU layers and CUDA projection with graph capture allowed. The response slot reused the warm prefix on both devices.

The candidate shortened the six-turn medians from 24.666 to 8.304 s on Egg 1 and from 16.037 to 4.251 s on Egg 2. **All twelve candidate turns missed three seconds.** Four of six replies on Egg 1 and six of six on Egg 2 requested a refill. The longest gaps between voiced monitor blocks were 21.999 and 25.957 s respectively. The lower startup delay exposed a slower-than-playback speech producer. The trial failed continuity and capability retention remains untested.

## Single-slot CUDA graphs and capture-side clock

The `cuda.py` trial used the original Talker with the single-slot DiT KV path and on-demand graph capture for the adapter and HiFT vocoder. It retained the cache and playback experiment for comparison. The Jetson memory planner selected 27 GPU layers and the CPU projector on Egg 1 with an 8,192-token total context. Egg 2 retained the 16,384-token allocation and fully resident 9B model and projector.

`contiguous.py` supplied the complete recording in one private datagram. The capture loop consumed one frame per live 20 ms capture block and logged the monotonic time on the last voiced frame. It verified the entire input count before accepting a timing. These four timings use the capture-side clock. Each device ran the moon and ocean questions once, with opposite modes on the two machines. This diagnostic tests graph capture and memory placement together. It does not isolate an individual kernel's effect.

| Egg | Question | Mode | Commit (s) | Generated PCM (s) | Player write (s) | Monitor (s) | Cached tokens | Longest gap (s) |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | Moon | Auto | 1.997 | 15.857 | 16.435 | 16.507 | 0 | 25.517 |
| 1 | Ocean | Off | 2.110 | 12.421 | 12.643 | 12.674 | 0 | 0.443 |
| 2 | Moon | Off | 1.989 | 3.708 | 4.859 | 4.877 | 2,455 | 35.075 |
| 2 | Ocean | Auto | 2.207 | 13.963 | 14.257 | 14.301 | 0 | 24.491 |

Neither device reached the target. Three of the four turns requested a refill. The accepted moon request started 1.013 s after the final voiced frame on Egg 1 and 1.064 s after it on Egg 2. The two slots permitted concurrent work but the accepted reply still started late. The smaller context on Egg 1 changed its tool menu and lost the warmed prefix. The two prefill times were 9.922 and 9.712 s. On Egg 2 the warm moon prefill took 1.036 s. The ocean turn lost its cache and spent 4.712 s in prefill. These are individual measurements with different reply lengths.

The next work is to preserve the same native prompt across conversation changes and carry verified reply work forward through incoming audio. Profile the speech producer independently of the playback buffer and require continuous speech at the original voice and rate. The [streaming encoder and response continuity orders](DUPLEX_WORK_ORDERS.md#wo-03-stream-the-acoustic-encoder) cover prefix reuse, late revisions and interruption. Retest with the full tools and an independent physical recording on each device before release.

## Restored service

Both Eggs returned to the installed 0.4.131 profile with automatic context and the native 9B floor. The temporary unit overrides were removed. Both services completed prefix warmup, reported listening with the ReSpeaker input running, and returned healthy Talker and model endpoints. Both update timers were active. Egg 1 resumed with 21 GPU layers and CPU projection. Egg 2 resumed with all layers and the projector on CUDA. Both had 65,536 total context tokens across two slots. The restored microphone routes establish capture readiness. The physical trigger on Egg 2 still needs a successful spoken trial.

## Five-second target and Jetson release

The December 28 follow-up used an end-of-utterance target of **less than 5 s**. It used the same 9B GGUF, audio projector, native acoustic decision, selected voice and model-controlled tool path described above. The six new 16 kHz prompts were generated by the pinned Sophon Talker on Egg 2. The `fresh.zip` archive there has SHA-256 `c97b28ffee12f24891ffed017816e4e0df264f247ec6d15d25b938afcbff6d78`. The local receipts include the original capture scripts, per-turn inputs and output digests, request timings and the exact npm archive. The new capture method sends contiguous PCM through the private recorded-input socket at the microphone boundary. The service clocks each 20 ms frame and emits a timestamp for the manifest's final voiced frame. The end event is the first 20 ms block on the live speaker-stream monitor with a peak of at least 200 PCM16 counts. This timing excludes the physical input and the air path from speaker to listener.

The [harness revision](https://github.com/robit-man/phosphor-harness/commit/e7e18b33d6c0234188cdc5bdca6dcf43eb43265a) lets the Jetson planner select a full CUDA path with the input embedding mapped from disk. It budgets the model, projector, KV, recurrent state, runtime overhead and the 3,584 MiB reserve together. The service measures free memory after loading and before accepting each turn. It chooses a hybrid or CPU plan when necessary. The native path starts with up to 16,384 total context tokens across two slots. Slot zero holds the response prefix, and slot one serves floor decisions and auxiliary requests. Idle memory work waits at least 180 s. The server can use native n-gram speculation and CUDA graphs. The Talker captures active single-session shapes and warms synthesis privately before listening. The independent CPU recognizer contributes tentative text alongside the original audio. The final model decision and tool checks remain in the speech path.

### Egg 2

The test used AGX Orin 32 GB in MAXN, JetPack R36.3, the NVIDIA PyTorch 2.4 build, CUDA projection and all 32 language blocks plus the output on CUDA. The llama server used `--gpu-layers 99 --mmproj-device CUDA0 --ctx-size 16384 --parallel 2 --spec-type ngram-mod`. All eight trials in the final arm used Auto. The native requests had thinking disabled. The first six followed service startup and the last two followed more than a minute idle. The engineering panel reused some questions across versions.

| Prompt | Commit (s) | First generated PCM (s) | First audible monitor block (s) | Refills |
| --- | ---: | ---: | ---: | ---: |
| Why do leaves turn yellow in autumn? | 2.012 | 3.719 | 3.765 | 4 |
| What makes snow feel cold? | 1.824 | 3.911 | 3.936 | 3 |
| How do bats navigate in the dark? | 2.052 | 3.824 | 4.175 | 0 |
| What helps plants grow in dry soil? | 2.220 | 4.710 | 4.725 | 4 |
| How can clouds float in the sky? | 2.150 | 4.522 | 4.568 | 1 |
| What is a high note? | 2.230 | 4.378 | 4.404 | 5 |
| Snow after idle | 2.019 | 4.010 | 4.054 | 2 |
| Leaves after idle | 2.009 | 4.110 | 4.146 | 3 |

All eight turns completed, with matching input and output byte counts in the player and no reply interruption. The first-monitor median was **4.161 s** and the maximum was **4.725 s**. The generated PCM median was 3.798 s. Seven replies needed refills. The largest observed gap between active monitor blocks was 0.390 s, including natural speech pauses. Each response reused 2,342 to 2,554 prompt tokens. The median commit was 2.036 s after the last voiced frame. These results do not establish pre-commit speech generation, an enabled reasoning latency, a population reliability bound or a physical microphone result.

| Prior trial receipts | Under 5 s and complete | Outcome |
| --- | ---: | --- |
| `egg2-pass1.json` | 5/6 | Cold turn took 5.353 s. Five replies refilled and one gap reached 1.027 s. |
| `egg2-pass2.json`, `egg2-idle2.json`, `egg2-fresh2.json` | 14/14 | Median 3.866 s, maximum 4.942 s. Twelve replies refilled, with gaps up to 0.514 s. |
| `egg2-pass3.json` | 0/1 | An unrelated time lookup triggered a reasoning pass and a second native request. First speech took 56.395 s. The trial timed out. |
| `egg2-pass4.json` | 5/6 | Adding tentative recognition evidence prevented the earlier lookup on this panel. The first turn took 5.312 s. |
| `egg2-pass5.json`, `egg2-idle5.json` | 8/8 | Packaged source with private synthesis warmup. |

The 14-turn intermediate trial included seven Auto and seven forced-Off turns. Both arms sent ordinary reply requests with thinking disabled. The paired policy results cannot measure the cost of actual reasoning. The intermediate and final results represent distinct builds. The earlier latency misses remain part of the record.

The [npm package](https://www.npmjs.com/package/phosphor-harness/v/0.4.132) was published under the `jetson` tag. Its public archive, the test archive and the package rebuilt on Egg 2 from the pushed source matched byte for byte. All 77 installed runtime files matched the archive. The managed service restarted on the regular microphone profile, with both health endpoints ready and the ReSpeaker input active. The update timer uses the `latest` tag, which was still 0.4.131 at verification. The release decision limits exposure to the tested device while the other device and physical latency remain open.

### Egg 1

The same AGX Orin 32 GB hardware reports CUDA in MAXN. Egg 1 uses JetPack R39.2.1 and PyTorch 2.13 with CUDA 13.2. Egg 2 uses R36.3 and the NVIDIA JetPack wheel. The OS, allocator and other resident workloads differ. Egg 1 had essentially exhausted its 2 GiB swap file. Egg 2 had over 12 GiB of compressed swap free. These are observations of the two installations. They do not isolate the cost of any individual driver or workload.

| Trial | Placement and outcome |
| --- | --- |
| `egg1-pass1.json` | Hybrid with 24 layers on CUDA. Tool discovery led to a 78.519 s native follow-up. The trial timed out before speech. |
| `egg1-pass2.json` | Hybrid with 23 layers on CUDA. First speech took 102.971 s and the turn exceeded its deadline. |
| Full CUDA startup | The model and projector loaded, then the guard rejected the placement at 3,102 MiB available against a 3,584 MiB reserve. No input was sent. |
| `egg1-pass4.json` | Full CUDA with 8,192 total tokens. One turn completed at 9.043 s, with zero cached tokens and 4.780 s prefill. The next turn failed admission at 3,181 MiB available. |
| `egg1-pass6.json` | The package with a temporary one-checkpoint limit, smaller allocator arenas and 8,192 total tokens left 10,749 MiB available after Talker startup. It picked 24 CUDA layers and CPU projection. The ocean question took 28.364 s, including 14.185 s of uncached prefill. |

None of these trials passed. The original live service also logged repeated barge-ins a few seconds into speech. The recordings and startup data do not establish whether this was speaker feedback or another source. Both modes must be checked on the actual device with room for the full GPU path. Preserve the memory guard. Recheck the response prefix and acoustic projector placement after loading, then test fresh speech, idle recovery, interruptions and tool calls before broader distribution.

The installed 0.4.131 service resumed on Egg 1 with its original automatic context and physical microphone. On this restart it selected 11 GPU layers, CPU projection and 65,536 total context tokens. Both endpoints were healthy and the update timer was active. Its PyTorch wheel emitted a warning that its listed architectures exclude Orin SM 8.7. The live CUDA model loaded successfully. The warning merits investigation alongside the memory shortage. The data do not isolate its effect on latency.

## Matched nine-question panel and Egg 1 recovery

The subsequent December 28 run used identical recorded speech on the two installed AGX Orin systems. The original Sophon Talker generated the fixtures with Chelsie conditioning. The test compared the SHA-256 digest of each input across devices. Each service paced the input at 20 ms per frame, made its native turn decision, generated a reply on the full 9B backplane and played the selected voice. The clock ran from the capture timestamp of the last voiced frame to the first 20 ms block with a peak of at least 200 PCM16 counts on the live playback monitor. All 18 turns completed with matching synthesized and submitted byte counts. The input socket bypassed the physical microphone. The monitor precedes the speaker transducer.

| Question | Egg 1 (s) | Egg 2 (s) |
| --- | ---: | ---: |
| Ocean | 3.650 | 4.084 |
| Moon | 3.594 | 4.598 |
| Rain | 2.871 | 4.089 |
| Leaf | 3.435 | 4.826 |
| Snow | 3.557 | 4.422 |
| Bats | 2.730 | 4.512 |
| Soil | 3.458 | 4.880 |
| Clouds | 3.026 | 4.621 |
| Pitch | 3.374 | 4.762 |
| Median | 3.435 | 4.598 |
| Maximum | 3.650 | 4.880 |
| Below 5 s | 9/9 | 9/9 |

The nine cases ran in order with history retained and ordinary Auto policy. All accepted speech requests used thinking off. The Egg 1 trial used JetPack R39.2.1, CUDA 13.2, the 0.4.134 harness with the tested changes and two 4,096-token slots. Egg 2 used the installed 0.4.132 on JetPack R36.3 with two 8,192-token slots. Both placed the native projector and every language block on CUDA. Egg 1 recorded zero playback refills. Egg 2 recorded 43 across nine turns. The panel measures time to first speech, and the refills remain a continuity issue.

### Egg 1 changes and failed trials

The original hybrid-14 run missed at 40.574 and 45.328 s and ended with a speech failure. Mapping the Talker text table reduced memory use and enabled hybrid-25, which measured 24.676, 21.140 and 24.246 s. Full placement alone left just 2,610 MiB at listening admission, below the 3,584 MiB guard. The E2 renderer then used BF16 matrix kernels with FP32 outputs at layer boundaries. That brought hybrid-25 to 17.770, 16.379 and 17.909 s. A smaller workspace picked hybrid-22 and missed at 28.130 and 26.535 s with a websocket failure.

With the audio projector on CUDA, the hybrid-22 trials reached 15.262, 20.119 and 19.074 s, then 17.138, 8.270 and 18.159 s. The stable initial tool menu and concurrent independent recognition reduced the next three times to 9.175, 10.313 and 10.826 s. Hybrid-27 took 5.672, 6.246 and 8.342 s. Hybrid-30 with four CPU threads took 4.489, 5.155 and 5.183 s. Caching validation of unchanged tool schemas shortened the delay from the last draft to the model request. That trial still missed at 5.552 s. The guard stopped the second turn with 3,443 MiB available.

The final trial mapped the original 777,912,320-byte BF16 text table and transferred the requested rows. The Talker kept self-attention and linear matrices in the graph's compute dtype. The cross-attention load path retained FP32 input projections. The E2 renderer kept FP32 activations at the convolution and vocoder interfaces. With all language layers and the projector resident on CUDA, the service could reuse its warm prefix and run the native acoustic request in parallel with independent recognition. The original turn decision, speech approval, cancellation and tool commit gates remained active. Validation of unchanged schemas was cached by value. The runtime still checks arguments for every call.

The [harness revision](https://github.com/robit-man/phosphor-harness/commit/dec476ebec97b8dd1cd032bd873c967c0c2f00a6) pins [the native runtime](https://github.com/robit-man/fine_tuning_suite/commit/008aece4db7f631aa5310cc91bfa1b2f34040bdf). The [0.4.135 npm package](https://www.npmjs.com/package/phosphor-harness/v/0.4.135) uses the `jetson` tag. The registry archive matched the local build. All 94 packaged files matched the build on Egg 1. The runtime and harness suites passed 37 and 428 tests respectively, with 19 harness subtests. The model weights were unchanged.

The paired receipts are in `/eval/fine-tuning-suite/phosphor-prism/receipts/egg-first-replies-20261228.XIwgtY`. Use `egg1-blend13.json`, `egg1-extended13.json` and `egg2-matched1.json` for the final panel. Earlier attempts remain in the same directory. The temporary 8 GiB compressed swap device on Egg 1 was added after the nine-question pass, for the installation and subsequent checks.

### Installed services

At 14:24 Pacific, both services reported listening with physical ReSpeaker capture, unmuted output, healthy Talker and backplane endpoints, active update timers and no validation overrides. Egg 1 ran 0.4.135 with 8,192 total context tokens and 4,941 MiB available at listening. Egg 2 remained on its measured 0.4.132 with 16,384 tokens. Both loaded the full backplane and projector on CUDA. The optional Neural Commits source was unavailable to the Egg 1 installer. Egg 2 logged `invalid_encoding` during idle memory consolidation. The post-install checks verified the microphone routes and startup. The timing table covers the recorded-input runs.
