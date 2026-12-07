# Native Talker220 target audit

Source is Sophon commit `2eddefbdee84fe32e4b27b8c1b67b5e3af0e68b6`. The checkpoint is Sophon-Realtime-32B-E2E revision `6360c8210770748da8bb0eedde594357005d2733`. All upstream files and checkpoint tensors remained frozen.

## Released frame interface

| Boundary | Verified contract |
|---|---|
| Text and controls | The native tokenizer indexes the frozen BF16 `emb` of shape `[151936, 2560]`. The pinned implementation uses 1,024-wide text and frame states, four encoder blocks, 12 decoder blocks and 16 attention heads. End and event placeholders enter through the native tokenizer. The voice planner supplies punctuation and supported events. |
| Acoustic autoregression | The first decoder input is `bos + reg(register)`. Subsequent inputs use `vin((previous_frame - mu) / sd)`, plus the native sinusoid and optional global conditioning. Self-attention uses past frames, and cross-attention uses the text cursor and three positions of lookahead with any context prefix accounted for. The model predicts one stop logit and four advance logits. |
| Frame and flow coordinates | The base frame has 5,120 coordinates. The native heads apply `base = out(hidden) * sd + mu`, then `fm.to_z(base) = ((base - fm.mu) @ fm.U) / fm.ws`. The released zero-temperature inference refines the first 1,024 flow coordinates with eight Euler steps and preserves the other 4,096 in that basis. The inverse uses `fm.from_z`. All normalization buffers are checkpoint tensors. |
| E2 reconstruction | E2 takes the 5,120-wide frames and produces four 6,561-way code logits per frame. The pinned `soft_g=0` adapter uses hard code selection and emits eight 80-bin mel conditioning rows per frame after adding its learned residual. The production cadence keeps 25 of each 26 code rows, yielding about 6.5 Talker frames per second at a 480-sample mel hop and 24 kHz. The E2 flow estimator and HiFT render the waveform. |
| Voice conditioning | The bundled stock voice contains 29 stored 5,120-wide context frames per language alongside 192-wide speaker vectors, prompt mel tensors and prompt conditioning. The v1.3 clone frontend derives 25 Hz CosyVoice IDs, 50 Hz log-mels and 192-wide CAM++ embeddings for the E2 prompt; those features enter after Talker frame synthesis. |

The inspected release has no waveform-to-5,120-wide Talker target encoder. Its distinct decoder prompt frontend cannot supply Talker target latents, and the stored voice context vectors have no released extractor. The Talker training loss and alignment-label recipe remain unavailable. Select bounded Branch B for native real-audio target research. Retain Branch C as the independent speech-backend control.

## P0 differentiable implementation and evidence

`training_suite/training/sophon_voice/talker.py` exposes teacher-forced native frame decoding, differentiable zero-start refinement, and a separate experimental masked linear-path flow objective. The frame decoder consumes causal cursor labels and real preceding frames. The objective consumes already admitted native targets and explicit seeded start samples and interpolation times. Keep synthetic self-generated data, recovered human targets, and any soft decoder surrogate in separate manifests.

The CPU test suite passed five tests. A strict load of the real tokenizer, embedding, Talker and E2 adapter compared four eager frames against the upstream uncaptured FP32 autoregressive step. Maximum absolute errors were `2.38e-6` for the decoder hidden state, `9.54e-7` for the base latent, `3.94e-6` after flow refinement, `1.91e-6` for the stop logit, and `2.87e-6` for advance logits. The experimental loss gave finite nonzero gradients to the selected Talker and flow weights and zero gradients to frozen weights. The hard E2 adapter retained a nonzero gradient from mel conditioning to input latents through its continuous residual route. This CPU receipt covers the checked eager tensors and the adapter residual. Native GPU graph parity, rendered waveform gradients and the human-audio oracle remain open.

Receipt, reproducer and digests are under `/eval/fine-tuning-suite/sophon-voice/receipts/eager-native-gradient.DDSRId/`.

## Next evidence required

1. Capture 100 tagged baseline utterances from the frozen Talker with terminal status, native frames, pre-step cursors, stop metadata and corresponding PCM. Use the original scheduler's session frames and transaction clock. Reject truncated or canceled captures from training while retaining their receipts. Replay the exact stored frames through the native E2 rendering path and check audio digests or calibrated numeric tolerance.
2. Fit a small waveform analysis encoder on those frozen self-generated pairs. Measure held-out latent calibration and reconstruction. Then add rights-cleared human waveform reconstruction using the frozen decoder and latent constraints. A soft code path, if trialed for gradients, requires separate hard-runtime validation. The differentiable vendored E2 training function is a mel-flow control, and its existence does not establish the private Talker objective.
3. Complete the runbook's 200-clip human held-out oracle, intelligibility tolerance, naturalness, timing and identity checks. Only admitted real targets can enter fixed-voice Talker adaptation. Keep multivoice training and the longer broker allocation behind those gates.
