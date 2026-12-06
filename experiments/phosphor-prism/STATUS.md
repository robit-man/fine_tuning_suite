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
- GPU 0 rendered ten matched-word pairs with laughter, breath, sigh, cough and emphasis cues using the unchanged Phosphor clone. All pairs produced different waveform bytes. The workstation played the plain and tagged laughter clips in order. On GPU 2, Whisper returned all ten plain clips verbatim and eight of ten tagged clips verbatim. Both errors occurred with whole-sentence emphasis. Rerendering the same two sentences with emphasis around the intended word or phrase produced exact ASR transcripts in both cases. Audible tag accuracy and voice similarity await independent listener checks.
- GPU 2 produced weak word-timestamp transcripts for 149 train groups and 27 held-out groups. The first attempt failed in the PyAV API. Explicit PCM preprocessing resolved it while Whisper inference stayed on CUDA.
- GPU 1 strictly loaded all 525 audio and 351 vision tensors from the pinned Qwen3-Omni donor. The speech and silence controls produced different BF16 activations with shape `89 × 2048`. Reversing the four video frames changed the main and all three deep-stack outputs with shape `8 × 2048`. Prism connector fitting and downstream perception remain open.
- Each broker lease from this round released. This round is workstation-only at the operator's direction. Resume Egg validation after the operator schedules another device round and its SSH identity is verified.

## First Ornith expression fit

The rank-eight language adapter trained for 64 updates on weak transcript and authored reply pairs. On 27 held-out recording groups rendered as text, exact authored tag matches increased from 3 to 13, and complete speech-safe replies increased from 17 to 23. False tag insertions on neutral references increased from 1 to 2. Mean held-out reference loss fell from 1.893 to 1.551. The full-precision source, local adapter, group assignments, decoder outputs and training losses have separate receipts.

The adapter remains experimental.

## Tool retention and causal turn head

- Converted the expression LoRA to six F32 GGUF adapter tensors. Ran the exact published Q4_K_M Ornith model and acoustic projector with and without the adapter on a CUDA build of the deployed llama.cpp revision. The released Phosphor Harness passed 9/10 on both lanes using prepared transcripts and deterministic portal receipts. Both dropped arithmetic from a mixed clock-and-calculator request. The speculative native calculator call in the uncommitted case did not dispatch.
- Reproduced the mixed request failure in the specialized clock and link planner. The candidate harness requires that planner to cover the whole request before it can report completion. Other requests go through native general tool generation. Both lanes then passed 10/10 on the same workstation cohort. The candidate source branch passed all 78 harness tests. Physical Egg and browser verification remain release requirements.
- Rendered 56 authored train clips and 24 held-out clips in different voices, all through the frozen 32B E2E Talker. Each clip supplied two causal observations at 200 and 500 ms of added silence. The stock 4B teacher returned all 160 distributions and classified 22/48 held-out observations correctly. The quantized Ornith acoustic one-token judgment classified 12/48 with both the base model and the expression adapter.
- Strict-loaded the 525-tensor Qwen3-Omni audio tower and fitted a signal-feature control, a supervised native audio head, and a partially distilled native audio head. At the same stock thresholds, the audio heads released 26/36 and 30/36 held-out observations that should wait. The stock teacher released 1/36. These heads remain rejected for controlling playback or commits. Median donor feature extraction was 10.858 ms, measured in the CUDA training probe.

Preserve the existing Silero and generation-fence behavior. The causal transfer needs more independently grouped speakers, genuine continuations and backchannels, and a separate calibration split. The current diagnostic includes synthetic speaker and utterance changes together. Retain the failures and compare transfer against the stock teacher on unrelated speech before wiring a learned committer.

## Prism audio and video transfer

- Fitted a visual projector between the original Qwen3-Omni vision tower and the native Qwen4 visual space. The BF16 towers stayed frozen and passed strict load with all 351 and 333 tensors respectively. Across 24 held-out synthetic clips, paired features reached 0.742 mean cosine similarity. The shuffled-pair fit reached 0.652 and the mean-vector control reached 0.596.
- Ran the pinned BF16 Qwen4 decoder on eight separate forward and reversed clips. The projected Qwen3-Omni video and the native Qwen4 video each ranked the correct first color above the other color in 8/8 clips. Both the direct donor features and the text control scored 4/8. On the first forward and reversed pair, both video paths greedily emitted the expected color and stopped. Natural videos, images, scene understanding and wider temporal tasks remain open.
- Fitted the complete native Qwen3-Omni audio tower to the existing Qwen4 acoustic space on 144 LibriSpeech recordings. On 24 speaker-disjoint recordings, the learned affine map reached 0.99723 mean cosine versus 0.74757 with shuffled utterance pairings. All 168 recordings produced matching frame counts. Reusing the trained connector at the native audio tower's input to its final projection improved held-out cosine to 0.99994 and reduced mean squared error to 0.000000282. This retains the original trained acoustic connector.
- The learned map and earlier acoustic connector returned the same imperfect transcript on the short joint diagnostic. Adding the projected video preserved that transcript and the decoder still preferred the correct video color when asked. Swapping speech for equal-length silence changed the transcript response to a color, an abstention failure. Audio broadening, quantitative transcription and tool behavior remain release gates.
- The BF16 diagnostic used explicit host storage for frozen expert banks on a leased A100. Routed expert operations, vision, audio projections and decoder operations ran on CUDA. Keep component and synthetic timings separate from deployment latency.
