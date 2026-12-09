# Inkling 2 Mini Hybrid Omni Release Specification

**Draft for implementation handoff · 2026-11-25 UTC**

Build a 32 GB Jetson AGX Orin profile that uses the tested Inkling 2 Mini IQ4_XS GGUF as its single language model. Add a trained audio projector for speech and environmental sound, preserve Inkling’s native image path, and reuse the released Qwen3-TTS speech stack. Use the Ornith audio bridge as the packaging and deployment reference.

Upgrade [robit-man/qwen-omni-adapters](https://github.com/robit-man/qwen-omni-adapters) for runtime and deployment. The upstream `main` reference inspected for this spec was `81b774a7a92fe94bb1ea0ed94b91d30c8a141465`. Use [Fine-Tuning Suite](/work/fine_tuning_suite/README.md) for training, GGUF assembly and release evidence. Confirm the implementation checkout and revision before editing.

Proposed model tag `robit/inkling-2-mini-omni-audio-bridge:iq4-xs`. Proposed adapter profile `inkling2-mini`. The existing Inkling and Ornith tags remain separate inputs and comparison references.

## Measured starting point and weight budget

The Orin is an AGX Orin Developer Kit on JetPack 6 / L4T R36.3 with shared CPU and CUDA memory. Stock Ollama 0.40.18 executed the exact Inkling IQ4_XS build at 8K, using 14.11 GiB of reported GPU residency and leaving 7.92 GiB of system memory available with the previous Omni service paused. The same build answered a short prompt with 32K allocated. That run used 14.69 GiB of reported GPU residency. The 8K run passed text, lookup, vision and structured tool probes. [Orin measurement record](/srv/debug/2026-11-25-inkling-orin-iq4-xs.md)

| Component | Selection | Approximate artifact size |
|---|---|---:|
| Language | Verified bartowski IQ4_XS, architecture `inkling2_loop` | 14.05 GiB |
| Vision | Reference BF16 Inkling `inkling2v` projector | 0.60 GiB |
| Audio input | Qwen3-Omni audio-only tensors from the existing Q8_0 donor projector | 0.66 GiB |
| Audio alignment | New BF16 1280→2304 projection with F32 bias | 5.63 MiB |
| Speech output | Released compact Ornith bridge TTS sidecar as the starting artifact | 1.38 GiB |
| Total | One language trunk, both perception encoders and TTS | **16.7 GiB** |

The audio estimate includes the donor projection being replaced. Confirm the new combined projector and sidecar byte counts after export. The estimate covers files only. The release gate uses measured unified memory through actual image, audio, text generation, TTS and recovery transitions. The current guided installer has a 6 GiB startup operating reserve and the runtime enforces separate operation-level memory floors. Use those existing admission checks to qualify the profile. [Bridge component accounting](/work/fine_tuning_suite/docs/omni-adapter/trained-encoder-bridge.md) · [Jetson runtime policy](https://github.com/robit-man/qwen-omni-adapters/blob/81b774a7a92fe94bb1ea0ed94b91d30c8a141465/docs/arm-jetson.md#trained-audio-bridge-profile)

Pinned inputs:

- Inkling model SHA-256 `d51e88c591bdb27bff44b8e9566dfaba4e14034cfe4f02fcd0365649ec1b8236`, 15,085,532,224 bytes. Bartowski revision `ad66863fd3b7f3236c0b7a0862412c9e00f78a6e`. Local tested tag `inkling-2-mini:orin-iq4-xs`. [GGUF source](https://huggingface.co/bartowski/Inkling-2-Mini-GGUF)
- Inkling vision projector SHA-256 `e914997fe07fb2066bfdce855ec7275c15bc2b624e5423149f1027839593d9cb`, 641,805,984 bytes. The trained composite must preserve its vision tensor names, types, shapes and bytes. [Inkling GGUF and projector](https://huggingface.co/ggml-org/Inkling-2-Mini-GGUF)
- Compact speech sidecar from `robit/ornith-1.5-omni-audio-bridge:q4km`, SHA-256 `56b58150b06c9ee1b915f6a545638b1e7d7b0ba6e360b69711cb7abbde3e8a01`, 1,482,396,320 bytes. Resolve the verified speech model and codec views before reuse. [Ornith release](https://ollama.com/robit/ornith-1.5-omni-audio-bridge:q4km)
- Freeze and record the source revisions and digests for the Qwen audio tower, its preprocessing, and the Inkling training checkpoint before training. [Qwen audio donor](https://huggingface.co/Qwen/Qwen3-Omni-30B-A3B-Instruct) · [Inkling checkpoint](https://huggingface.co/thinkingmachines/Inkling-2-Mini)

## Audio and vision execution

```text
Audio → frozen Qwen3-Omni audio tower → proj1 + GELU → new 1280→2304 audio projector ┐
Image → original Inkling vision encoder and projector ───────────────────────────┤
Text and tool context ────────────────────────────────────────────────────────────┤
                                                                                  ▼
                                                  one Inkling IQ4_XS llama.cpp runner
                                                                                  │
                                                            text, tools, or final answer
                                                                                  │
                                                 optional Qwen3-TTS → streaming PCM/WAV
```

Train the audio projection into Inkling’s 2,304-dimensional input embeddings. Reuse the donor frontend, length masks, audio feature packing and frozen encoder output immediately after `proj1` and GELU. The existing final projector weights target different embedding spaces. The proposed affine layer has 2,949,120 weights and 2,304 biases. Export it as a new `mm.a.mlp.2` tensor pair and validate the loader’s audio width metadata against its shape. Keep the IQ4_XS language blob byte-identical to the verified build. [Transformers Inkling embedding interface](https://huggingface.co/docs/transformers/model_doc/inkling2_loop) · [Existing projector exporter](/work/fine_tuning_suite/training_suite/models/audio_bridge_projector.py)

A media turn can use an acoustic-evidence pass and a response pass in the same Inkling process. Keep verbatim speech, environmental sound and current visual evidence distinct. Preserve `require_speech`, current-media provenance, cancellation, media cache isolation and the existing tool ownership contract. A live call with sound and no recognized speech can retain bounded sound evidence and terminate before response generation. Send only the final speakable answer to TTS after any tool round resolves. Keep the adapter v1 request and response shapes, with Inkling-specific rendering and reasoning controls handled behind the profile. [Current adapter architecture](https://github.com/robit-man/qwen-omni-adapters/blob/81b774a7a92fe94bb1ea0ed94b91d30c8a141465/docs/architecture.md) · [Adapter protocol](/work/fine_tuning_suite/docs/omni-adapter/protocol.md)

The initial release covers speech input, environmental audio, images, text, native tool calls and spoken output. For the existing short-video route, qualify bounded timestamped frames with optional demuxed audio on this profile before advertising video. The model card must distinguish what bare Ollama supports from the media routes offered by Omni Adapters.

## Implementation sequence

### 1. Prove the runtime boundary

- Select a llama.cpp revision that contains `inkling2_loop` and `inkling2v`. Ollama 0.40.18 and its b12651 integration are the measured text and vision baseline. Inspect the adapter’s current runtime pin and port its required media and TTS changes onto an Inkling-capable build. Build JetPack 6 SM 8.7 and the discrete CUDA target from the same pinned source. [Ollama 0.40.18](https://github.com/ollama/ollama/releases/tag/v0.40.18)
- In the pinned Transformers build, compare embedding-lookup and `inputs_embeds` paths on a short text fixture. Show that an injected 2,304-wide audio feature sequence reaches the native decoder, has the intended length and order, and supports gradients back to the projector with frozen trunk parameters.
- In llama.cpp, qualify the original Inkling projector plus a test Qwen3A audio branch before training. Exercise audio-only, image-only and mixed media embedding batches. Inspect modality typing, feature count, ordering, positions, Inkling-native media boundaries, relative attention, and per-pass KV and recurrent state. Run A→B→A media turns with prompt caching disabled. An untrained projection can validate routing and shape. Audio quality comes from the trained fixture.
- Use the existing merged-projector exporter as the first build path. It retains separate `clip.vision.projector_type` and `clip.audio.projector_type` keys. Verify that the target runner loads `inkling2v` together with `qwen3a` and that ordinary stock Ollama text/image/tool calls still work. If stock compatibility requires the original vision-only standard layer, store the audio branch as a versioned sidecar view and materialize the combined projector for the adapter worker. Preserve the existing Ornith and Qwen bundle decoders across that layout change.

### 2. Train the projector and verify the quantized graph

- Extend Fine-Tuning Suite’s bridge plan and target embedding/collation code in `training_suite/training/omni_encoder_bridge.py`. Reuse its audio tower loading, output length calculation, checkpoint and provenance machinery. Pin the Inkling tokenizer, template, checkpoint, and training runtime separately from the shipped GGUF.
- Start with projection-only training against a frozen differentiable Inkling checkpoint. Prove backward to the input embeddings in the pinned runtime. If the original mixed-precision kernels lack that path, use a verified dequantized training copy of the same checkpoint. Keep that copy out of the shipped bundle. Use assistant-token loss with masked audio/prompt/pad positions. Train on clean and noisy speech, environmental events, mixed speech and events, silence and non-speech. Keep speakers or source recordings disjoint where applicable between train and holdout. Record corpus and label provenance, seeds, checkpoint selection and policy digest.
- Compare a held-out audio suite against the existing Ornith bridge and a transcript-to-Inkling control. Include muted and swapped-audio controls and examples with the same spoken words over different environmental sounds. These distinguish genuine acoustic grounding from language priors. Judge the final export through IQ4_XS and the patched worker as a separate runtime qualification. Add a small adapter or bounded resampler only if measurements identify a gap in the affine projection.

### 3. Add the Inkling profile to Omni Adapters

- Add `inkling2-mini` to `deploy.sh` and the profile metadata. Wire resolution, doctor, model selection and service startup to verified architecture and component metadata. Replace model-name assumptions where they choose context, prompts, capabilities or speculative decode. Use Inkling’s native `inkling2` renderer/parser and explicit reasoning control. Preserve thinking and tool calls as separate fields through the adapter and streamed portal.
- Route all Inkling language and perception passes through one resident trunk on the Orin. Avoid a second warm Ollama copy during adapter operation. Reuse the memory governor, bounded admission, and on-demand or shed/reload behavior for independent speech and optional helper weights. Keep the resident Inkling process stable between turns on L4T R36.3. Qualify restart and cancellation through the existing service controls.
- Start with an **8K physical context**, one active inference slot, and bounded media and prompt batches. Qualify `q8_0` KV for this exact combined runtime before enabling it by default. Let measured memory and quality justify larger startup tiers. Measure the high-water mark with mic and camera, audio+image input, tool execution, speech streaming and desktop/portal services present. Record `MemAvailable`, swap activity, per-worker CUDA residency via `accelerator.py`, actual context, cold load, prefill/decode and time to first PCM. Capture the expected peak with both the trunk and the active speech stage in memory, including a cold TTS load. On-demand speech reduces idle residency. Exercise weight shedding for optional workers before adding speech pressure, and verify that CUDA is actually executing each claimed GPU stage.
- Rename the user-facing project to **Omni Adapters**. Add `omni-adapters` and `omni-adapters-daemon` entry points as compatible names for the existing implementation. Keep `qwen-omni`, `qwen-omni-daemon`, the Python import namespace, service controls, environment variables and persisted state readable through the transition. Treat a GitHub slug or service identifier migration as a later compatibility change. Verify existing Ornith and Qwen installations can upgrade and roll back through the original commands. [Runtime repository](https://github.com/robit-man/qwen-omni-adapters) · [Current compatibility requirements](https://github.com/robit-man/qwen-omni-adapters/blob/81b774a7a92fe94bb1ea0ed94b91d30c8a141465/AGENTS.md)

### 4. Package and qualify the release

- Reuse the Ornith layout when compatible with stock Ollama. Publish one logical tag with standard IQ4_XS model and projector layers and one declared media sidecar carrying the speech components. The existing compact format uses `robit.ollama-audio-bridge.v1` and `application/vnd.robit.ollama.omni.bundle.v1+gguf`. If the stock layer needs the original vision-only projector, extend the resolver and format version for the alternate audio layout. Validate manifests, architecture, filenames, tensor inventories, digests and scopes before loading any CUDA worker.
- Run the current adapter regression suite for existing profiles and add Inkling coverage for native text, vision/OCR, thinking control, structured tools, audio and image in the same turn, and a complete mic→audio→response→speech→next-turn flow on the Orin. Preserve the speech PCM, streaming, voice reset, repeated A→B→A, and full vocabulary and strict audit gates wherever the current release builder requires them. Keep threshold changes tied to a separate, explicit release decision. [Current release tooling](/work/fine_tuning_suite/training_suite/models/audio_bridge_release.py)
- Ship a release manifest and model card with the exact IQ4_XS, native image, audio projection and TTS digests. Include checkpoint and corpus provenance, component licenses and notices, engine and patch revisions, tested hardware, peak memory, measured context and latency, capability boundaries and rollback command. Bind reports to the exact published files. Verify a clean registry pull and stock text/image/tools, and independently verify the authenticated adapter path on the Orin. Keep the prior approved profile usable for rollback. Linux CUDA development on Basilisk follows the host broker’s scoped reservation policy.

## First implementation gate

Produce a single evidence record for **Inkling embedding parity, mixed-projector admission, and ordinary text/image behavior** on a pinned runner. Record the architecture, tokenizer and media placement decisions, the exact worker build, and the memory baseline. Use that result to choose the combined standard projector or the versioned sidecar layout before spending training time on the full corpus.

