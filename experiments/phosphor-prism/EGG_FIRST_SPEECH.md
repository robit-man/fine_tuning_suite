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
