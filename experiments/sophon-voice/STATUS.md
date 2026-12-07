# FT-VOICE-001 status

The live Prism GPU 1 decoder is still on native low thinking, original visual weights, and the 54-tool catalog. The speech pilots ran on separate GPU 0 and GPU 2 leases. The deployed client and pinned three-recording voice remain the reference for the next candidate harness comparison.

## P0 source, decoder, and data evidence

- Verified the `6360c8210770748da8bb0eedde594357005d2733` model files against their repository blobs and audited the original `2eddefbdee84fe32e4b27b8c1b67b5e3af0e68b6` engine. The pinned 32B and 4B speech tensors and Talker tokenizer are byte-identical. Their `talker220/config.json` files differ. The Talker emits 5,120-wide frames and refines 1,024 coordinates through its flow head. The decoder consumes 80-channel prompt tensors and 192-wide speaker conditioning. The 32B Thinker and its text stack did not participate in these speech tests. [Weight inventory](SOURCE_MANIFEST.json)
- A real-weight CPU probe matched four upstream eager Talker frames within `3.94e-6` absolute maximum error. The intended decoder and flow modules received nonzero gradients. The frozen E2 adapter propagated gradients through its continuous residual route. The released source exposes a voice prompt frontend, and the audit did not find a compatible human-waveform-to-Talker encoder. Branch B is the native research path. [Target audit](TARGETS.md)
- Captured 100 native latent and audio pairs, totaling 504.72 seconds. Treating decoder chunks as separate calls reproduced exact audio on 10/100. Preserving the adapter windows and decoder batching reproduced exact PCM on 100/100. All 100 saved latent files also matched across both captures. These are native-generated bootstrap pairs. The human-waveform reconstruction oracle is pending.
- Ran all 104 original Talker renders over 26 English and Mandarin cases, two and four decoder steps, and stock and Phosphor voices. For Phosphor, two/four-step p50 first nonzero **client PCM** was 126/90 ms and p95 was 368/196 ms on the two sequential smoke arms. These were direct worker requests and include startup variation. Blind packets preserve 26 matched cases per voice. The first attempt stopped at the money example when the test client lacked the pinned pronunciation dependency. The repeated run used `num2words==0.5.14` and retained the original failure.
- The pinned VoxCPM2 comparison generated all 26 lines with its stock voice at 48 kHz, using the spoken text without Sophon markup. It reached first PCM in its direct process at 92 ms p50 and 128 ms p95. Those process timings and its different voice form a separate acoustic comparison.
- Staged 225 licensed English human narration clips for the first reconstruction oracle and separate research-only expression and intensity controls. They cover distinct affect and vocal realizations. The fixed-voice pilot still has zero verified supervised hours of the bundled speaker. [Data admission](DATA.md)

## Naturalness observation

The operator heard both blind Phosphor decoder variants for the celebratory line and described them as “expressive but far from natural.” This is a joint qualitative observation. There is no preference vote between the two conditions. The last speaker playback used a shared 3.2× signal gain with peak limiting. Retain the original unprocessed captures for acoustic measurement and the level-matched packet for the rating phase. Give the next listening comparison explicit human reference controls for casual phrasing, breath timing, stress, and pause placement.

The private human calibration reel contains ten source-pinned natural conversation clips. The quiet inbreath and breath-laugh clips played twice on the workstation. These clips are reserved for listening calibration. The next native comparison holds text, voice and decoder steps fixed while sweeping the Talker's emphasis conditioning gain. [Human listening calibration](NATURALNESS.md)

## Training and deployment

The bounded analysis-encoder bootstrap completed 12 AdamW epochs on GPU 0. The model used 80 train clips and held out 20 clips by whole text group. Its held-out normalized latent MSE was 0.649 versus 0.838 for a train mean and 0.804 for an interpolated train trajectory. Mean normalized standard deviation was 0.499 for predictions versus 0.955 for targets. The pilot produced lower latent error and still compressed expressive variation. All 20 independent reconstructed waveform sets were rendered with the frozen native decoder and matched sample counts. Independent lexical scoring of the reconstructions is running. This checkpoint is an analysis encoder for offline target experiments.

The human oracle, 16–32 clip Talker fit, three passing seeds, and qualified speech checkpoint are pending. The supervisor persists job and checkpoint lineage and enforces a review before each segment of up to 100 elapsed training hours. No long segment or candidate release has started. After the component and oracle checks, test the candidate on the GPU 1 Prism harness with the original voice as the paired reference. [Supervision contract](SUPERVISION.md)

Local P0 evidence is pinned at `/eval/fine-tuning-suite/sophon-voice/receipts/p0-comparison.F4iKB2/evidence.sha256`. SHA-256 `a67f017a1dc4508c3336512f3e0c881b2b82ffef16acbac40e2ed4dcc7fe992e`.

The analysis fit is pinned at `/eval/fine-tuning-suite/sophon-voice/receipts/analysis-encoder-pilot.wn1S9C/evidence.sha256`. SHA-256 `ac77edb0cb62b94f518dfa4f5011d791ced66e3071c28f002981c09772252e8a`.
