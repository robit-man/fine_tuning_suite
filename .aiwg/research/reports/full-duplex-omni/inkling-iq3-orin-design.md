# Inkling IQ3_XS full-duplex design for AGX Orin

26 November 2026

This design extends the [full-duplex requirements](../../../requirements/full-duplex-omni-experience.md) and the [H-JEPA architecture](../../../architecture/full-duplex-omni-h-jepa-plan.md). It retains one shared comprehension backbone, concurrent microphone and cloned speech streams, and an asynchronous action stream with access to the same memory and evidence. The working IQ3_XS Omni package supplies the rollout baseline and a teacher. The duplex student adds a persistent audio encoder, a learned latent speech head, an on-demand vocabulary head, and trained recurrent depth control.

The current deliverable is the IQ3_XS Omni release and its physical qualification on the Egg. This document records the design, prototype order and acceptance targets for the subsequent implementation.

## Weight and memory measurements

| Serialized component | IQ4_XS | IQ3_XS |
| --- | ---: | ---: |
| Inkling backbone | 14.050 GiB | 12.820 GiB |
| Vision projector | 0.598 GiB | 0.598 GiB |
| Trained audio encoder and bridge | about 0.67 GiB | about 0.67 GiB |
| Bundled cloned TTS model | about 0.96 GiB | about 0.96 GiB |
| TTS projector and codec | about 0.42 GiB | about 0.42 GiB |
| Combined Ollama package | 16.69 GiB | 15.46 GiB |

The backbone drops from 15,085,532,224 to 13,765,229,632 bytes, saving 1.320 GB or 1.230 GiB. This is an 8.75% decrease in backbone file size. The published IQ3_XXS at approximately 13.31 GB and IQ2_M at approximately 11.94 GB are candidate size points for separate quality comparisons. The shipped IQ3_XS variant keeps the vision projector and all 1,215 trained bridge and speech tensors byte-for-byte. [Pinned upstream GGUFs](https://huggingface.co/bartowski/Inkling-2-Mini-GGUF/tree/ad66863fd3b7f3236c0b7a0862412c9e00f78a6e) · [IQ3_XS Omni release](https://huggingface.co/cudabenchmarktest/Inkling-2-Mini-Omni-GGUF/tree/4e75e02702d02ba33fb6e046dc5f702d4faf22ec/iq3-xs)

The 147-clip matched sweep measured 8.86% WER with IQ4_XS and 8.95% with IQ3_XS. A separate 56-speech-clip screen measured 13.29% and 14.34% WER. Rare-word recall on that screen was 89.39% for both. The isolated original voice graph reached first PCM in 1.527 s warm and 7.851 s cold on the Egg with IQ3_XS. That component trial reached a minimum 3.59 GiB available. Use matched live trials to measure actual reserve, swap counters, clone residency and concurrency. [Live rollout and component evidence](/srv/debug/2026-11-26-egg-native-voice-upgrade-plan.md)

## Width-compatible expert compression

The exact GGUF inventories each contain 26,070,385,152 stored tensor elements. The 24 `blk.*.ffn_down_exps.weight` tensors have shape `[1152, 2304, 128]` in GGUF dimension order and contain 8,153,726,976 elements, or 31.28% of the total. The innermost width is divisible by 128 and 32. A 256-element format cannot encode the raw row as an integral number of blocks. The released files use these row-compatible layouts.

| Quant | Expert down-projection types | Actual bit rate on the affected region | All-tensor bit rate |
| --- | --- | ---: | ---: |
| IQ4_XS | 24 IQ4_NL | 4.50 | 4.625 |
| IQ3_XS | 12 IQ4_NL and 12 Q5_0 | 5.00 | 4.220 |

A true 3.5 effective bits per weight on all affected tensors would save 1.53 GB relative to the released IQ3_XS layouts. A one-bit improvement saves 1.02 GB. These are storage estimates. Record block scales, tails and alignment in the real file size. The published body bit rates of 4.41 and 3.63 describe a different scope from the all-tensor measurements. GPU bandwidth depends on the expert layers actually selected, embeddings, shared layers, and the path through the recurrent block.

Prototype a 128-element block, a mixed 256/128 row layout, and a simple padded control at 1,280 elements. Padding adds 11.1% to the innermost dimension before quantization. Compare calibrated error, held-out model quality, file size, MoE expert GEMV/GEMM time and hardware counters on SM87. Prototype the matmul/dequantization path before adopting a custom GGUF type. Gate any format on exact loader and kernel versioning and provide a documented fallback to stock IQ3_XS.

## Runtime and training design

1. **Voice in.** Feed a persistent causal audio encoder from the ReSpeaker sample clock with echo reference and bounded ring buffers. Start compute while the user is speaking. Feed the shared Inkling state compressed semantic frames and preserve exact audio and transcript spans when they carry evidence. Compare 3.125, 6.25 and 12.5 Hz against matched intelligibility, timing, interruption, tool-argument and noise tests.
2. **Voice out.** Condition a compact causal semantic-to-codec head on shared hidden states and the cloned speaker conditioning. Let it generate coherent utterances without sampled text in its critical path. Keep audio generation, playback and audible receipts separate. Retain text and transcription supervision during training and produce text on demand for explicit output, evidence, reasoning and tool calls. The IQ3_XS output tensor is about 318 MB on disk. Determine its actual reads per step and the speech head's replacement cost.
3. **Action and memory.** Keep an independently scheduled action decoder and unified memory contract. Jobs carry intent revisions, typed results, evidence references, and authoritative completion receipts. Speech can acknowledge or interrupt a job. A verified result can arrive later and naturally rejoin the conversation. Prioritize foreground frames and bound the longest action batch so one resident backbone can service all three streams during retrieval and sustained tool work.
4. **Shared representation and recurrent depth.** Use the H-JEPA plan's modality-independent primitives, hierarchical time scales, exact evidence links, wake prediction and retrospective work, and sleep rehearsal. Fuse incoming semantics with outgoing speech state in a causal graph. Compare separate and fused execution for quality at fixed frame deadlines. Begin at the original three recurrent passes. Train across one, two and three passes with deep supervision or teacher distillation. Learn confidence or deadline-aware continuation and measure which open-ended, visual and tool tasks require deeper passes.
5. **Workspace and placement.** Allocate persistent KV and recurrent state, graph workspaces, and codec/ring buffers before the live loop. Pin stable shapes, use CUDA graphs where useful, and measure the cost of launches and contention from tools, OS and robotics. Track peak memory and swap-out at the end of warmup and across a two-hour mixed session. Keep Q8_0 KV and FP16 recurrent state as the starting point.

Distill the existing Omni teacher on paired speech, latent, vision and tool supervision with verified outcomes. Tune and evaluate the student with the deployed IQ3_XS tensors in the forward path. Generate an importance matrix from actual traces containing incoming and outgoing speech, overlapping turns, silence, background sounds, acknowledgment and interruption, long conversations, images, and tool results. Compare otherwise matched text-only calibration, multimodal calibration, and targeted protection of small sensitive tensors. Keep an untouched held-out corpus and a reference run with equivalent data and task balance.

| Component | Starting precision |
| --- | --- |
| MoE experts | Released IQ3_XS, with experimental three- or four-bit down-projections |
| Router and recurrent controllers | FP16 or higher where measured |
| Normalization | FP16 or FP32 |
| Input embeddings | Q8 or FP16 with measured justification |
| Audio encoder | INT8 or FP16 |
| Bridge and fusion adapter | FP16 |
| Interaction and latent speech heads, acoustic decoder | INT8 or FP16 |
| KV cache and recurrent state | Q8_0 and FP16 respectively |

## Bandwidth and reserve assumptions

The proposal assumes 100 GB/s sustainable memory bandwidth, 15 GB/s reserved for auxiliary use and a 160 ms semantic period. Its scenario gives 11.7 GB/s of IQ4_XS weight traffic, 9.6 GB/s of IQ3_XS weight traffic and 24.6 GB/s combined with the auxiliary load. Its separate weight-only step estimate is 18.1 ms. Before using either number for sizing, define active expert fractions, loop count and direction fusion per model step and derive bandwidth and latency from the same bytes per update. Actual IQ3_XS dequantization can erase some savings. Measure attention, codec, graph scheduling and writes to shared memory as well as model reads.

| Scenario in the original weight-traffic model | Relative weight traffic |
| --- | ---: |
| IQ4_XS, three passes, separate input and output | 100.0% |
| IQ3_XS, three passes, separate input and output | 82.3% |
| IQ3_XS, two passes, separate input and output | 67.1% |
| IQ3_XS, one pass, separate input and output | 51.8% |
| IQ3_XS, one pass, fused input and output | 25.9% |

The final row implies a 3.86× change in modeled weight traffic under these assumptions. Establish the actual loaded expert traffic and effective work of fusion through per-step profiling alongside end-to-end acoustic results.

| Allocation for the prototype | Target |
| --- | ---: |
| IQ3_XS backbone | 12.82 GiB |
| Audio encoder and bridge | 0.67 GiB |
| Compact speech decoder and codec | 0.80 GiB |
| Vision projector | 0.60 GiB |
| Fusion and control heads | 0.15 GiB |
| Persistent KV and recurrent state | 1.00 GiB |
| CUDA workspace | 1.50 GiB |
| **Inference subtotal** | **17.54 GiB** |
| OS and robotics | 9.50 GiB |
| Nominal reserve at 32 GiB | 4.96 GiB |

The Egg reported 31,434,700 KiB of OS-visible capacity on 26 November 2026, or 29.98 GiB. At that capacity the proposed allocation would leave 2.94 GiB, so it needs about 1.06 GiB less occupancy to meet a 4 GiB floor under the assumed robotics load. Replacing 1.23 GiB of weights would move the previous 0.97 GiB low point to about 2.2 GiB in an otherwise identical workload. Persistent allocations, bounded action interference and the compact decoder are independent experiments.

## Implementation order and gates

| Order | Work | Evidence required |
| --- | --- | --- |
| 1 | IQ3_XS migration and teacher snapshot | Public digest-verified bundle and matched live quality on the Egg |
| 2 | Eliminate transient allocations | Allocation trace, swap counters and memory reserve under representative robotics and tool load |
| 3 | Profile SM87 kernels | Same shape, batch, clock, placement and KV settings for IQ4_XS and IQ3_XS |
| 4 | Persistent streaming audio encoder | Held-out ASR, continuity and reliable playback during overlap |
| 5 | Latent speech head and vocabulary-head gating | Audible clone fidelity, speech semantics, transcription and tool parity with sampled-text controls |
| 6 | Semantic frame compression | Compare rate and alignment against turn timing, WER, names and numerical accuracy |
| 7 | Variable recurrent depth | Matched compute and quality ablations, confidence calibration and deeper paths for difficult turns |
| 8 | Fused input and output updates | Causal no-lookahead tests, foreground deadline and background progress under contention |
| 9 | Compact latent-to-codec decoder | Voice fidelity, real-time factor, first packet, streaming artifacts and peak workspace |
| 10 | Custom width-compatible expert quantization | Fused dequantization speed, back-to-back stability and quality against released quantizations |
| 11 | Multimodal importance calibration | Quantized parity against matched text-only calibration and blind multimodal controls |
| 12 | Joint duplex post-training | Sustained physical turn-taking, interruptions, corrections, video and tool results with durable cross-stream memory |

The core research comparison starts with IQ3_XS and isolates fused duplex semantic execution, vocabulary-head gating and reduced recurrent depth. The custom expert format can move independently once the matched baseline identifies an expert bandwidth or capacity bottleneck.

## Proposed prototype configuration

```yaml
model: inkling-2-mini-omni-duplex-orin
hardware:
  device: Jetson AGX Orin
  nominal_memory_gb: 32
  cuda_arch: sm_87
  devices: 1
backbone:
  parameters_billions_nominal: 26.4
  quantization: IQ3_XS
  resident_instances: 1
  recurrent_passes_initial: 3
  recurrent_passes_target: 1
  variable_loop_training: required
  vocabulary_projection: on_demand
  context_length: 4096
multimodal:
  embedding_dimension: 2304
  shared_embedding_space: true
  semantic_rate_hz: 6.25
  acoustic_rate_hz: 50
  streaming_input: true
  fused_input_output: true
  intermediate_asr_required: false
  intermediate_text_required: false
speech:
  conditioning: contextual_hidden_states
  decoder: compact_streaming_codec_model
  codec_rate_hz: 12.5
  playback_buffer_ms: 80
  interruption_target_ms: 60
runtime:
  persistent_context: true
  cuda_graphs: true
  preallocated_buffers: true
  kv_cache_precision: Q8_0
  recurrent_state_precision: FP16
  minimum_available_ram_gib: 4
  swap_during_inference: false
qualification:
  first_audio_target_ms: 300
  semantic_deadline_ms: 160
  audio_realtime_factor_max: 0.7
  sustained_session_minutes: 120
```

Treat 300 ms speech onset and 60 ms interruption as research targets with explicit measurement boundaries. Measure from speech offset to meaningful acoustic output and from audible interruption onset to actual yield. The proposed 80 ms playout buffer needs a hardware-measured cancellation path to support the 60 ms target. Collect direct, clarification, deferred action, interruption, pause, noise, echo, and cold starts separately. An acknowledgment must match the request and the job that actually starts. Use physical recordings, action receipts, and independent quality review. Preserve the existing pilot gates until measurements support a tighter threshold. [Behavior qualification](behavior-qualification.md) · [Streaming speech reference](streaming-speech.md)
