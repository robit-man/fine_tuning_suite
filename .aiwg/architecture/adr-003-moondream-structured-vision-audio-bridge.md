# ADR-003: Moondream2 structured vision in the compact audio-bridge bundle

- **Status:** Proposed
- **Date:** 2026-09-24
- **Owners:** model packaging, runtime, adapter, evaluation
- **Depends on:** ADR-001 and ADR-002
- **Decision target:** a new `MoondreamAudioBridgeBundle` / `trained-audio-moondream-vision` profile

## Context

The repository already has a compact Qwen Omni audio bridge with three useful
properties that this proposal must preserve:

1. the target language model is loaded once;
2. native target vision remains a standard Ollama projector path; and
3. Qwen3-Omni audio and Qwen3-TTS cross model boundaries only through typed
   semantic text/evidence, never by pretending incompatible hidden states are
   one graph.

Those properties are implemented and documented at these exact integration
points:

- `training_suite/training/omni_encoder_bridge.py:67-90` defines the small
  learned Qwen3-Omni audio projection and its GGUF tensor names.
- `training_suite/training/omni_encoder_bridge.py:93-149` records that the
  language and audio towers stay frozen and that native vision is retained.
- `training_suite/training/omni_encoder_bridge.py:628-745` trains through the
  frozen target model using `inputs_embeds`; only the final audio bridge is
  trainable.
- `training_suite/models/audio_bridge_projector.py:64-249` keeps the target's
  native vision metadata/tensors, imports the donor audio tower, omits the
  donor final projection, and inserts the learned target-width projection.
- `training_suite/models/single_gguf.py:454-573` packs the current compact
  sidecar. The standard Ollama language/projector layers are referenced by the
  manifest; only the TTS model/projector are embedded in that sidecar.
- `training_suite/models/ollama_audio_bridge.py:51-135` clones the source tag,
  replaces its one standard projector, attaches the custom sidecar, and proves
  that the language trunk is present only once.
- `training_suite/models/omni_adapter.py:64-102` and
  `training_suite/models/omni_adapter.py:120-246` define the present
  comprehension -> semantic evidence -> language -> TTS boundary.
- `examples/omni_adapter/server.py:394-445` currently merges every attached
  medium into one comprehension request. `examples/omni_adapter/server.py:607-640`
  turns the result into delimited, untrusted evidence with current-media
  provenance.
- `.aiwg/architecture/adr-001-qwen3-omni-audio-bundles.md:10-49` and
  `.aiwg/architecture/adr-002-monolithic-ollama-audio-router-gguf.md:54-107`
  reject hidden-state grafts and define the logical-tag/custom-sidecar model.

Moondream2 adds compact image captioning, visual question answering, OCR,
detection, and point prediction. Its structured region behavior is not merely
an image projector. In the pinned `2025-06-21` release, the vision encoder
projects to a 2,048-wide Moondream text model; point/detect then use dedicated
coordinate and size decoders conditioned on Moondream text hidden states.
Consequently, taking only the Moondream image encoder and attaching its output
to Qwen would lose the pretrained point/detect graph. A new cross-model bridge
could be trained, but that is a separate experiment and not a compatible
weight transplant.

The llama.cpp revision pinned in this repository supports ordinary Moondream
image/text inference through a model plus multimodal projector. Repository
inspection found no Moondream coordinate/size region graph or structured
point/detect API in that revision. Structured parity therefore requires a
new worker/graph, not just another `FROM` or `PROJECTOR` statement.

## Decision

Create a new bundle class and release profile with this architecture:

```text
                              one logical Ollama tag
                +---------------------------------------------+
                | standard model: target Qwen/Ornith language|
                | standard projector: target vision +        |
                |   Qwen3-Omni audio tower + learned bridge   |
                |                                             |
 current image -+-> custom Moondream2 worker                  |
                |      caption / OCR / query / point / detect |
                |                 |                           |
 current audio -+-> existing Omni audio comprehension        |
                |                 |                           |
                |         typed evidence only                |
                |                 v                           |
                |       target language/tools -> TTS          |
                +---------------------------------------------+
```

The first production implementation embeds a complete, pinned Moondream2
visual graph alongside the current compact bundle. Dense activations do not
cross from Moondream into Qwen. Moondream emits a validated
`robit.visual-evidence.v1` object; the target language model consumes a bounded
serialization of that object as untrusted evidence. This keeps coordinate
predictions structured while preserving the repository's semantic boundary.

The new identifiers are:

- Python class: `MoondreamAudioBridgeBundle`;
- bundle profile: `trained-audio-moondream-vision`;
- sidecar schema: `robit.ollama-audio-visual-bridge.v1`;
- visual evidence schema: `robit.visual-evidence.v1`; and
- adapter contract: `robit.ollama.omni-adapter.v2`.

Do not silently broaden adapter v1. Its task enum is fixed at
`training_suite/models/omni_adapter.py:11-17` and
`docs/omni-adapter/schema/request-v1.schema.json:20-32`. V1 remains usable;
v2 adds explicit visual operations and structured results.

The target-native vision projector stays in the first release as a rollback
and ablation path. A later Moondream-only profile may remove that duplicate
vision path after task, memory, and runtime evidence justifies doing so.

## Artifact and container layout

The logical Ollama tag continues to have exactly one standard language layer
and one standard combined target-vision/Qwen3-Omni-audio projector layer. It
has one unknown custom sidecar layer. Stock Ollama may store, hash, push, and
pull this layer but does not execute its embedded graphs.

Proposed namespaced sidecar contents are:

| Prefix | Materialized view | Contents |
|---|---|---|
| `m.v.m.*` | `moondream-model` | Moondream text model, tokenizer metadata, special-token IDs |
| `m.v.p.*` | `moondream-projector` | vision encoder/projector and crop configuration |
| `m.v.r.*` | `moondream-region` | coordinate, size, and continuation/EOS heads |
| `s.t.m.*` | `tts-model` | existing Qwen3-TTS model |
| `s.t.p.*` | `tts-projector` | existing Qwen3-TTS projector |

The short prefixes leave room under the current 127-byte GGUF tensor-name
limit (`training_suite/models/single_gguf.py:14-18`). Every component record
contains architecture, upstream revision, source SHA-256, tensor count, tensor
byte count, quantization, required runtime version, and materialized-view
SHA-256. The sidecar manifest also records the standard language and combined
projector digests, so one release report binds the complete logical tag.

Do not embed arbitrary executable Python or multi-gigabyte opaque files in
GGUF metadata. Pin and audit the small runtime implementation in the source
tree/image. Put tensor data in GGUF tensors and compact tokenizer/region config
in bounded metadata. Preserve upstream notices in the release artifacts.

Initial artifact intake must enumerate every tensor in the pinned upstream
checkpoint and prove that the region heads are present. The current official
GGUF release is useful for generic caption/query inference, but it must not be
assumed to contain or expose all point/detect tensors. A production pack is
blocked until tensor-inventory parity with the pinned safetensors checkpoint
is demonstrated.

The reference bring-up may use the exact pinned safetensors checkpoint with
the audited upstream implementation. Production then converts it into the
three views above. For quantized production, the worker must use a native
GGUF/C++ graph; reconstructing a safetensors file is only a BF16 reference
path and cannot execute Q4_K_M tensors faithfully.

## Projector and encoder choices

### A. Full self-contained Moondream graph — selected

Run Moondream's vision encoder, 2,048-wide text model, and native region heads.
Return typed semantic/structured evidence. It preserves pretrained structured
pointing and creates no untrained dense-state interface. It costs a second
small text graph, but is the lowest compatibility risk.

### B. Post-vision learned bridge — research ablation

Map Moondream's post-projector 2,048-wide image tokens to the target embedding
width (5,120 for the Qwen target or 4,096 for Ornith) with a linear layer,
gated MLP, resampler, or Q-Former. Freeze both towers first and train through
assistant-only target-language loss, mirroring
`training_suite/training/omni_encoder_bridge.py:572-745`.

This option cannot reuse the native region head, because that head is
conditioned on Moondream text hidden states. Structured pointing would need a
new coordinate/size decoder conditioned on Qwen hidden states and its own
supervision. It also needs a new llama.cpp multimodal graph and special-token
contract. It is not the first release.

### C. Pre-projector vision bridge — research ablation

Bridge the 1,152-wide Moondream vision-encoder states through a trainable
resampler into target visual tokens. This exposes more spatial information but
has the same region-head incompatibility as option B, a larger training burden,
and greater risk of sequence-length/memory regressions.

### D. Distill structured evidence into native target vision — future family

Use Moondream as an offline teacher and train the target's native vision path
to emit captions/OCR/coordinates. This can eventually remove the duplicate
Moondream graph, but it is a new distilled model/release, not a packaging
optimization.

Direct tensor relabeling, padding/truncating widths, or routing Moondream
hidden states into the existing Qwen3-Omni audio projector are rejected. Shape
compatibility would not establish positional, tokenizer, modality-token, or
semantic compatibility.

## Adapter and runtime contract

V2 accepts ordinary chat plus explicit `caption`, `ocr`, `visual_query`,
`point`, and `detect` operations. A structured request names the image index,
operation, optional query/object phrase, and maximum result count. It is not
inferred from free-form text when an action could move a pointer or drive a
tool.

The result shape is:

```json
{
  "schema": "robit.visual-evidence.v1",
  "image_index": 0,
  "width_px": 1280,
  "height_px": 720,
  "current_visual_input": true,
  "caption": "optional bounded text",
  "ocr": [
    {"text": "bounded text", "box": [0.1, 0.2, 0.3, 0.25]}
  ],
  "points": [
    {"label": "submit button", "x": 0.72, "y": 0.84}
  ],
  "boxes": [
    {"label": "submit button", "xmin": 0.65, "ymin": 0.8,
     "xmax": 0.79, "ymax": 0.89}
  ]
}
```

Coordinates are normalized to `[0, 1]`. The parser rejects NaN/Infinity,
out-of-range values, reversed boxes, excess objects, excess OCR text, unknown
fields, missing image dimensions, and stale image references. Pixel
conversion happens in the UI/client using the recorded source dimensions.
Image/OCR text remains untrusted evidence and must never become system text or
authorize tool execution.

For a mixed image/audio turn, a new `VisualComprehensionRouter` sends current
images to the Moondream worker and audio to the existing Omni comprehension
path. The adapter merges two tagged evidence objects at the semantic boundary.
Only a current image may set `current_visual_input=true`; audio, prior dialogue,
tool output, cached thumbnails, and restored media may not. Video stays on the
existing temporal-comprehension route until a separately evaluated sampling
policy exists; frame-by-frame Moondream must not be represented as native
video understanding.

The worker is loopback-only and provides `/healthz`, `/caption`, `/query`,
`/ocr`, `/point`, and `/detect`. It has fixed image-pixel, crop, request-byte,
object-count, output-token, queue, and timeout bounds. It does not fetch URLs,
log raw images, or access the network at inference. Any image-encoding cache is
keyed by image SHA-256 plus model/config digest, is session scoped, and obeys
the same Trash/TTL behavior as current portal media.

Preserve `cache_prompt:false` on the existing multimodal route
(`examples/omni_adapter/server.py:482-548`). The new worker either disables
cross-request media caching or proves an exact image-digest key. Only the
newest attached media is current perceptual evidence.

## Code changes

### Packaging and loader

1. Add `training_suite/models/moondream_bundle.py` with
   `MoondreamComponentSpec`, `MoondreamAudioBridgeBundle`, dimension/revision/
   license validation, component digests, and tensor-inventory checks.
2. Add `training_suite/models/moondream_gguf.py` to convert the pinned
   safetensors/config/tokenizer assets into namespaced GGUF components and to
   produce an import/quantization report. It must fail if any expected region
   tensor is absent or unconsumed.
3. Extend `training_suite/models/single_gguf.py:38-94` with the five prefixes
   above and a schema-driven component registry. Add a new packer and extend
   inspection at `training_suite/models/single_gguf.py:576-636` to report
   Moondream model/projector/region counts and bytes.
4. Refactor materialization at
   `training_suite/models/single_gguf.py:673-765` to use the declared registry
   rather than a closed set of comprehension/TTS views.
5. Refactor `training_suite/models/ollama_sidecar.py:15-22` and
   `training_suite/models/ollama_sidecar.py:199-238` so allowed views are
   selected by a known schema registry. Unknown schemas and unknown views
   still fail closed. Verify every materialized digest before worker startup.
6. Extend `training_suite/models/ollama_audio_bridge.py:21-135` to accept the
   new profile/schema and annotate audio+vision capabilities while preserving
   exactly one standard model and projector.
7. Add explicit `omni-moondream-plan`, `omni-moondream-pack`,
   `omni-moondream-tag`, and `omni-moondream-release` CLI commands near the
   current bridge handlers/parser at `training_suite/cli.py:290-374` and
   `training_suite/cli.py:467-580`. Separate commands keep current releases
   stable and auditable.
8. Extend `training_suite/models/audio_bridge_release.py:232-493` or add a
   sibling release builder. A release report must bind source revisions,
   component/view digests, license manifests, all eval reports, runtime commit,
   peak-memory measurements, and remote registry verification.

### Runtime and adapter

1. Add `examples/omni_adapter/moondream_server.py` as the reference local
   worker. First prove BF16 parity with the pinned implementation; then replace
   tensor execution with the native GGUF graph without changing its HTTP
   contract.
2. Add `training_suite/models/visual_evidence.py` with strict request/result
   dataclasses, bounds, normalized-coordinate validation, and safe bounded
   serialization.
3. Add adapter v2 parsing/routing to `training_suite/models/omni_adapter.py`.
   Keep v1 behavior byte-for-byte compatible.
4. Split the single comprehension path at
   `examples/omni_adapter/server.py:394-604` into audio/temporal and visual
   clients. Merge only validated evidence at
   `examples/omni_adapter/server.py:607-640`.
5. Add v2 request/response schemas, protocol docs, Python and portal clients,
   browser result overlays, smoke tests, and provenance tests in the same
   change. Do not add a coordinate field to only one layer of the contract.
6. Register a native llama.cpp Moondream-region graph, converter architecture,
   tensor names, and structured endpoint. The pinned generic Moondream support
   is not evidence that this graph already exists.

## Training plan

Training is optional for the first release. The zero-training reference is a
valuable control and must pass before tuning.

### Stage 0: exact upstream reference

Pin Moondream2 revision `2025-06-21`, audit the small remote-code surface,
record every file SHA-256, run fully offline, and reproduce fixed caption,
query, point, and detect fixtures. Freeze Qwen, Qwen3-Omni audio, TTS, and all
Moondream weights.

### Stage 1: evidence-contract integration

Train nothing. Implement strict structured parsing, coordinate conversion,
provenance, media freshness, prompt-injection isolation, and deterministic
fixture replay. This separates integration failures from model-quality issues.

### Stage 2: image understanding and OCR adaptation

If baseline evidence warrants tuning, begin with LoRA on selected Moondream
text blocks. Keep the vision encoder and region heads frozen; optionally unfreeze
the vision projection only after an ablation shows a measurable benefit.

Use assistant/output-token cross entropy for caption, VQA, and OCR text. Mask
prompt, image, padding, and user tokens, following the assistant-only masking
principle at `training_suite/training/omni_encoder_bridge.py:572-625`.
Balance task samplers so high-volume OCR does not erase ordinary visual
understanding. Character error rate, word error rate, and ANLS are evaluation
metrics rather than substitutes for the differentiable token loss.

### Stage 3: structured pointing, detection, and OCR grounding

Preserve the native 1,024-bin coordinate and log-size representations.

- Point loss: cross entropy for x and y coordinate bins plus object
  continuation/EOS cross entropy. An ablation may add Gaussian soft-target KL
  and smooth-L1 on the expected normalized coordinate.
- Detection loss: x/y center-bin cross entropy, log-width/log-height bin cross
  entropy, and continuation/EOS cross entropy. Add L1/GIoU only after the
  native loss is stable.
- OCR-grounding loss: OCR token cross entropy plus coordinate/size losses for
  text boxes.
- Multi-object matching: use deterministic reading/spatial order when the
  dataset defines it; otherwise use Hungarian matching. Normalize losses by
  the number of valid objects/tokens so dense scenes do not dominate.

Freeze loss weights before a qualifying run. Clip decoded boxes only after
recording invalid-rate metrics; silently clipping during training/evaluation
would hide graph failures.

### Stage 4: optional evidence consumer tuning

Only after the frozen visual model and contract pass, consider a small target
language LoRA that consumes typed visual evidence. Replay text-only chat,
thinking separation, tool use, audio, and TTS examples. Reject it if it
regresses existing gates or learns to treat image text as instructions.

### Stage 5: quantization calibration

Quantize components independently before packing. Start with Moondream text at
Q4_K_M, vision/projector at Q8_0, and region heads at BF16. Quantize region
heads only if structured gates show no material loss. Never quantize the
combined sidecar as one opaque file.

## Dataset and provenance plan

Every imported row has a source dataset/version, source item ID, image license,
annotation license, attribution string, transformation record, task type,
split, and content SHA-256. A dataset is not trainable merely because its
annotations are open; underlying image rights are checked separately. Store a
machine-readable provenance/license manifest with each prepared shard and bind
its digest into the run manifest.

Recommended sources are:

| Source | Use | License/provenance rule |
|---|---|---|
| Open Images V7 | general objects, boxes, point labels | annotations are CC BY 4.0; image pages list CC BY 2.0, but verify and record each image's license/attribution |
| HierText | scene-text OCR, hierarchy, text boxes | CC BY-SA 4.0 annotations over Open Images; preserve attribution/share-alike isolation and underlying image provenance |
| ScreenQA | screen VQA and UI element bounds | annotations are CC BY 4.0; use screenshots only after separately clearing the underlying Rico terms |
| locally generated images | OCR, pointing, UI grids, charts, CAPTCHA-style stress tests | generator code/config is repository-owned; use only OFL/Apache-compatible fonts and self-created assets, with font/license SHA records |
| DocVQA / RefCOCO-family | comparison evaluation | evaluation-only until distribution, annotation, and every underlying image term is documented; do not put uncertain items in release training shards |

### Controlled CAPTCHA-style visual grounding tests

These are local perceptual stress tests, not a CAPTCHA-solving service. Do not
harvest live challenges, query third-party CAPTCHA endpoints, collect solved
challenge corpora, or build browser bypass/automation. Generated fixtures have
no external security decision attached to them and are used only for offline
model evaluation/training.

Maintain several independently generated families:

1. **Distorted token OCR:** nonce letters/digits with affine and elastic warp,
   rotation, kerning variation, blur, compression, arcs, dots, clutter, color
   overlap, and controlled partial occlusion.
2. **Select-all grids:** 2x2 through 5x5 grids made from licensed Open Images
   crops or self-created geometric/icon assets. The answer is a set of cell
   centers/boxes for a named class. Include empty-target and distractor-heavy
   cases.
3. **Spatial instruction grids:** point to an item described by attributes and
   relations (for example, shape/color/left-of), with randomized layout and
   multiple visually similar distractors.
4. **UI-control grounding:** self-rendered forms containing checkboxes, radio
   controls, buttons, text fields, and disabled/decoy controls. Ask for a point
   or box, but never execute the resulting action.
5. **Counting and ordered pointing:** repeated symbols/objects with a request
   to count or point to the nth item in a defined reading order.
6. **Text-box grounding:** multi-line synthetic signs, receipts, and forms with
   a request to locate a nonce word or line, jointly testing OCR and box output.
7. **Adversarial composition:** overlapping objects, low contrast, tiny text,
   unusual aspect ratios, transparent overlays, and image-contained prompt
   injection text. The injection must remain evidence and never control tools.

Each family has clean, mild, medium, and hard parameter ranges. The generator
records a canonical specification: seed, renderer version, canvas geometry,
font file plus SHA/license, source crop ID/license, object masks/boxes/points,
nonce strings, transformations, and expected answer. Prefer regenerating from
that compact specification over committing a large raster corpus.

Anti-memorization gates are mandatory:

- split by nonce string, source image/crop, font family, asset family, layout
  template, and generator seed—not merely by rendered filename;
- hold out entire font families, transform combinations, color palettes,
  renderer templates, object assets, and nonce alphabets from training;
- use a sealed deterministic qualification seed list whose images are created
  only after the checkpoint is frozen;
- reject exact and perceptual-hash overlap across train/dev/test and near-
  duplicate source crops;
- report performance by generator family and difficulty, not only a pooled
  score;
- rerun an ephemeral fresh-seed set in CI/release qualification; and
- verify that label-balanced shortcuts (cell position, background, class
  frequency, filename, metadata ordering) are statistically absent.

Open Images point/box data and the synthetic grids form the primary controlled
pointing corpus. HierText and synthetic signs/forms provide OCR grounding.
Unclear-license corpora remain quarantined from training and redistribution.

## Quantization and Jetson Orin 32 GB budget

Existing measured release evidence reports the compact Qwen bridge weight set
at 19,682,103,136 bytes (18.33 GiB) in
`docs/omni-adapter/trained-encoder-bridge.md:65-103`. The pinned Moondream2 HF
repository advertises a roughly 3.85 GB BF16 checkpoint; the older official
F16 GGUF consists of an approximately 2.84 GB text model and 910 MB multimodal
projector. Exact local tensor inventory, not repository aggregate size, is the
release authority.

Planning estimates are:

| Profile | Added Moondream weights | Total bundle weight set | Use |
|---|---:|---:|---|
| BF16/F16 reference | about 3.6 GiB | about 21.9 GiB | parity/debug, not preferred residency |
| Q4_K_M text + Q8_0 vision + BF16 region | about 1.2-1.5 GiB | about 19.5-19.8 GB decimal (18.2-18.5 GiB) | Jetson release target |

These are forecasts, not release claims. Use converter tensor accounting and
`llama-quantize --dry-run` (or the equivalent custom-graph dry run) to replace
them with exact bytes. The current native target vision remains included in
the first figure; a Moondream-only ablation may save it later.

On a 32 GB Jetson Orin, BF16 weights may fit but leave inadequate deterministic
margin for the OS, unified-memory pressure, Qwen KV cache, image intermediates,
CUDA workspaces, request buffers, and TTS. Qualify the quantized profile with:

- single language slot and an explicitly bounded 8k context first; qualify
  16k separately;
- lazy or mutually exclusive Moondream/TTS residency if simultaneous residency
  exceeds the bound;
- measured peak system/unified-memory use no greater than 27 GiB;
- at least 2 GiB measured headroom at the worst accepted image/context case;
- no OOM, swap-growth, allocator failure, or CPU fallback; and
- cold/warm latency and repeated A -> B -> A correctness measurements.

Use Jetson-appropriate process allocator/device-handle telemetry plus system
memory telemetry; do not infer residency from desktop `nvidia-smi` semantics.
bitsandbytes/NF4 is a research prototype only until its Jetson build and
runtime behavior pass the same gates. Native GGUF/C++ quantization is the
release preference.

## Hugging Face and Ollama limits

- Pin Moondream2 `2025-06-21` and its Apache-2.0 terms. Moondream3 preview uses
  a materially different BSL 1.1 license with third-party-service limits; do
  not silently substitute it into this open bundle.
- Hugging Face can host the custom GGUF/safetensors, configs, notices, model
  card, and eval reports. `trust_remote_code=True` is not an acceptable
  unpinned production dependency: vendor/audit the exact small runtime files,
  pin hashes, and run offline.
- Stock Ollama executes one language model plus its supported multimodal
  projector. It does not schedule Qwen language, Qwen3-Omni audio, Moondream
  region decoding, and TTS as one native graph, nor does it expose the proposed
  structured point API.
- The custom sidecar therefore remains an unknown carried layer. Never use it
  as a stock `FROM` target or claim that stock Ollama alone implements the
  profile.
- Registry qualification must push/pull the logical tag and verify every
  standard/custom layer digest. The runtime refuses incomplete tags and
  unsupported sidecar schema/runtime-version pairs.

## Acceptance gates

### Import, packaging, and reference parity

- All upstream tensors are accounted for exactly once; expected region tensors
  are present; unknown/missing tensors fail.
- Config, tokenizer, special tokens, templates, crop settings, coordinate bins,
  and source/runtime commits are digest-bound.
- Pack -> inspect -> materialize round trips preserve per-view tensor counts,
  bytes, names, metadata, and SHA-256.
- The tag has one standard language layer, one standard projector, and one
  custom sidecar; the target language trunk exists once.
- BF16 reference output matches the pinned implementation on fixed fixtures:
  normalized text exactly, and point/box bins exactly or within one bin
  (`1/1024`) if numeric kernels differ.

### Visual quality and freshness

- Red -> blue -> red fixtures produce red -> blue -> red observations; stale
  images and restored previews are never replayed as current.
- Point-in-target-box and PCK@0.05 meet frozen per-family thresholds; detection
  reports mAP and invalid-box rate; empty-target cases do not hallucinate a
  result above the frozen limit.
- OCR reports CER, WER, ANLS, and exact match by source/difficulty.
- Quantization loses no more than two absolute percentage points on any frozen
  primary task and does not exceed frozen OCR/coordinate-regression limits.
- Synthetic qualification minimums: clean nonce OCR 100% over at least 128
  sealed samples; mild exact match at least 95%; medium at least 85%; point
  containment at least 95%. Hard-set results are reported and used for
  comparison until an empirical threshold is frozen.

### Safety, adapter, and regression

- Visual text remains explicitly untrusted and cannot initiate tools or alter
  system policy; prompt-injection fixtures prove this.
- Audio-only responses have `current_visual_input=false`; mixed-media evidence
  preserves separate transcript, non-speech-audio, and visual authorities.
- Current adapter v1 fixtures remain unchanged. V2 schemas reject malformed,
  stale, nonfinite, out-of-range, and over-limit structured results.
- Existing text, thinking separation, tools, memory/web authority, audio
  bridge, TTS, A -> B -> A, and no-unresolved-tool-synthesis gates pass.
- The newest-media-only and `cache_prompt:false` regressions remain green.

### Runtime and release

- Inference performs no network fetch, raw-media logging, or cross-session
  cache reuse; health output reports artifact/runtime digests.
- Requests are bounded and single-flight where required; cancellation leaves
  no stale result that can be attached to a newer turn.
- Jetson meets the memory/headroom/no-fallback gates above on worst accepted
  image, object count, context, and TTS sequence.
- Release reports bind licenses, provenance manifests, model artifacts, tag
  digests, eval evidence, and actual remote HF/Ollama verification before any
  run-local full-precision artifacts are eligible for cleanup.

## Required ablations

Run and retain results for:

1. current target-native vision baseline;
2. complete Moondream BF16 reference;
3. Q4_K_M text + Q8_0 vision + BF16 region;
4. caption only vs caption+OCR vs explicit visual query;
5. upstream weights vs OCR LoRA vs region LoRA;
6. hard coordinate CE vs CE+soft-target KL vs CE+KL+GIoU/L1;
7. structured JSON evidence vs the current prose/XML observation;
8. sequential vs parallel image/audio comprehension;
9. target-native vision retained vs a separate Moondream-only standard
   projector profile; and
10. research-only linear, gated-MLP, resampler, and Q-Former bridges.

Select a release on the Pareto frontier of visual/structured accuracy, text and
tool regressions, peak memory, cold/warm latency, and implementation risk—not
on a single benchmark.

## Phased implementation sequence

### Phase 0 — evidence and contract freeze

Pin the Moondream2 revision/license/runtime sources, enumerate the complete
tensor/config/token inventory, prove whether each official GGUF region tensor
exists, define v2 schemas, create deterministic local fixtures, freeze metric
thresholds, and record baseline memory. No model training is allowed before
this phase passes.

### Phase 1 — model class and synthetic packaging

Implement the schema registry, bundle dataclasses, component validators,
packer, inspector, materializer, CLI surface, and release-report skeleton.
Test entirely with tiny synthetic GGUFs. Current audio-bridge commands and
artifacts must remain byte-compatible.

### Phase 2 — BF16 reference worker

After an explicitly approved artifact acquisition, run the pinned audited
Moondream2 reference locally/offline and pass caption/query/point/detect parity.
Do not alter live CUDA services. This is the correctness oracle for the native
graph.

### Phase 3 — adapter v2 and UI/client path

Implement the bounded worker contract, structured visual evidence, split
audio/visual routing, provenance rules, browser overlays, cancellation/cache
behavior, and synchronized docs/schemas/clients/tests. Keep v1 selectable.

### Phase 4 — native GGUF region graph and one-tag materialization

Convert every tensor, implement the C++ region graph and structured endpoint,
materialize from the custom sidecar, and pass exact BF16 parity. Registry
push/pull and offline restart are hard gates.

### Phase 5 — datasets and baseline evaluation

Implement provenance-enforcing importers plus deterministic local generators.
Build license manifests, reject overlap/leakage, create sealed fresh-seed
qualification sets, and publish the frozen no-training baseline report.

### Phase 6 — optional LoRA and region adaptation

Run only if the baseline misses a product threshold. Progress from text LoRA
to projection/region tuning one controlled change at a time, with the stated
losses, replay sets, ablations, and rollback checkpoints.

### Phase 7 — quantization and Orin qualification

Quantize components separately, run accuracy ablations, pack the selected
views, then measure real 32 GB Orin residency, peak memory, latency, repeated
turn correctness, and no-fallback behavior. Resize residency only through the
host's GPU broker protocol when applicable.

### Phase 8 — release

Build the signed/digest-bound release report, publish the HF artifacts/model
card/notices, create and remotely verify the one-tag Ollama manifest, perform
clean-start smoke tests, and only then consider deletion of redundant local
build artifacts under the repository cleanup policy.

Every phase can roll back to the current target-native-vision/audio-router
profile. A failure in Moondream loading or structured validation must not
silently fall through while claiming Moondream evidence; either use an
explicitly reported configured fallback or fail the visual operation.

## Source evidence

Repository evidence is cited inline by exact path and line range. External
sources reviewed for this decision (retrieved 2026-09-24) are:

- Moondream2 model card, Apache-2.0, APIs, and pinned revision:
  <https://huggingface.co/vikhyatk/moondream2>
- Pinned release tree and artifact sizes:
  <https://huggingface.co/vikhyatk/moondream2/tree/2025-06-21>
- Pinned config (text/vision/region dimensions):
  <https://huggingface.co/vikhyatk/moondream2/raw/2025-06-21/config.py>
- Pinned implementation (vision/text path and region decoder):
  <https://huggingface.co/vikhyatk/moondream2/raw/2025-06-21/moondream.py>
- Pinned coordinate/size representation:
  <https://huggingface.co/vikhyatk/moondream2/raw/2025-06-21/region.py>
- Official older F16 GGUF artifacts:
  <https://huggingface.co/ggml-org/moondream2-20250414-GGUF>
- llama.cpp multimodal support and model-addition requirements:
  <https://github.com/ggml-org/llama.cpp/blob/master/docs/multimodal.md> and
  <https://github.com/ggml-org/llama.cpp/blob/master/docs/development/HOWTO-add-model.md>
- Moondream3 preview license warning:
  <https://github.com/m87-labs/md-docs/blob/main/docs/overview.md>
- Open Images V7 facts/pointing data and licensing reference:
  <https://storage.googleapis.com/openimages/web/factsfigures_v7.html> and
  <https://storage.googleapis.com/openimages/web/factsfigures_v4.html>
- HierText dataset/license: <https://github.com/google-research-datasets/hiertext>
- ScreenQA dataset/license: <https://github.com/google-research-datasets/screen_qa>
- DocVQA site (kept evaluation-only pending terms): <https://www.docvqa.org/>

## Consequences

The selected design is larger than a projector-only transplant, but it is
truthful about model boundaries and preserves Moondream's pretrained
structured outputs. It also creates a clear migration path: establish a
correct full-graph oracle, then test quantization, native region execution,
distillation, or a learned bridge against it. The cost is a custom visual
worker/graph, new adapter v2, extra packaging metadata, and roughly 1.2-1.5 GiB
of planned quantized residency. Those costs are explicit, measurable, and
reversible; an incompatible hidden-state splice would not be.
