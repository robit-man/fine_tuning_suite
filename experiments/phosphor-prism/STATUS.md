# Status

The workstation broker sees all three A100 devices with admissions open. Stock 4B E2E has completed the first matched-pair behavior control. Current leases make simultaneous ownership a scheduling question.

No Prism training or weights have been qualified. The Egg continues to run its existing Phosphor deployment.

## First qualification checks

- GPU 1 at PCIe 82:00.0 passed the broker-scoped single-device CUDA computation and host-readback check. The lease released and health remained clear. This bounds the check to the repaired card under a short light workload.
- The focused Suite baseline passed all 105 tests after enabling the existing local MCP dependency and sandbox fixture. Initial dependency-limited runs and their skip reasons are retained.
- The pinned clone digest matched the existing Phosphor release. The four original Talker/decoder tensors, tokenizer and bundled upstream voice matched across the resident 4B and 32B speech assets. The Talker configuration has the same parsed values.
- The complete donor checkpoint is in the speech evaluation cache. The primary Hugging Face cache contains only the corresponding configuration and tokenizer. Preserve both paths and read the full donor from its verified revision.

The shared original E2E speech worker rendered the tagged and plain controls with the exact three-recording Phosphor clone. The tagged clip played on the workstation's selected speaker. The synthesis receipt records first PCM at the speech client. This component probe leaves microphone-to-speaker timing, the accuracy of each audible tag and the adapted backplane open.

## Stock behavior and expressive curriculum

- On A100 GPU 1, the original 4B E2E WebSocket completed seven paced synthetic fixtures twice with identical input bytes. The second pass gave replies more time to finish and tracked audio by response ID. All four resumed-input cases cancelled an active response and completed a follow-up. The client received zero chunks for the old response after cancellation. VAD event to cancellation status was 1.548–2.675 ms on the same client clock. This measures the protocol boundary. Playback stop and physical interruption timing remain unmeasured.
- Stock began speaking before both continuations with a 450 ms injected gap. One other fixture showed a speculative reply aborted and merged after the source recording resumed. Keep these cases as negative controls when tuning early release. Confirm backchannel decisions and semantic correctness on purpose-built held-out audio.
- The pinned ModelScope tag replay fetch verified 8,797 train rows and 150 held-out rows against authentic LFS hashes. The rows represent 4,400 and 150 distinct PCM groups, with zero exact group overlap. The speech grammar admitted 8,791 train rows and all held-out rows. The six train exclusions contain unsupported placeholders. The dataset provides authored output tags and no speaker or session labels.
- The scoped stock server shut down and its GPU lease was released. The 37 focused replay and speech tests passed.

## Workstation adaptation checks

- Verified the four BF16 Ornith shards and eleven configuration or processor files against the pinned Hugging Face inventory. On GPU 1, one optimizer step updated a rank-eight adapter on the final text attention projections. The adapter export contains six nonzero tensors and 204,800 trainable parameters. The tensor check and losses cover an engineering probe on three authored text fixtures.
- GPU 0 rendered ten matched-word pairs with laughter, breath, sigh, cough and emphasis cues using the unchanged Phosphor clone. All pairs produced different waveform bytes. The workstation played the plain and tagged laughter clips in order. Audible tag accuracy, word retention and voice similarity await independent checks.
- GPU 2 produced weak word-timestamp transcripts for 149 train groups and 27 held-out groups. The first attempt failed in the PyAV API. Explicit PCM preprocessing resolved it while Whisper inference stayed on CUDA.
- GPU 1 strictly loaded all 525 audio and 351 vision tensors from the pinned Qwen3-Omni donor. The speech and silence controls produced different BF16 activations with shape `89 × 2048`. Reversing the four video frames changed the main and all three deep-stack outputs with shape `8 × 2048`. Prism connector fitting and downstream perception remain open.
- Each broker lease from this round released. This round is workstation-only at the operator's direction. Resume Egg validation after the operator schedules another device round and its SSH identity is verified.

Use the verified curriculum for supervised expression replay and retain stock Silero and the prior Egg baseline as controls. Build independent acoustic and physical audio cohorts for behavior qualification. Start the Ornith expression pilot from the verified BF16 snapshot and test its spoken labels and native text tool retention before any deployment.
