# Execution status

Branch `research/sophon-omni-native` starts from local HEAD `43408fe6d2af94bc68601aace1962e76a6d0f9ba`, after fetching origin main `8a9958a90e9b50cc1710c7109bb3669473305265`. The original checkout contains modified audio bridge code/tests, notes and model runs. Its tracked patch SHA-256 at intake was `5d3b84f4d5b7ed6ebac82c568bf01f30a1dffb47df770cdd0e4034bcde8a42b1`. The worktree branch excludes those edits. Raw local receipts are under `/work/fine_tuning_suite/runs/sophon-omni-native/` and `/eval/fine-tuning-suite/sophon-omni-native/`.

## P0 implementation and measurements

- `sophon-extract` verifies the pinned speaker, Talker, decoder, vocoder and tokenizer assets. `sophon-serve` exposes the unmodified worker to both single and batch Omni PCM transports. The reference speech worker and original Qwen3-TTS were measured on one A100 across nine paired utterances per backend. The median first non-silent PCM was 60.154 ms with Sophon and 163.910 ms with Qwen3-TTS. Median completion was 1670.664 ms and 669.611 ms, respectively. This is a finalized-text transport measurement, separate from full-turn playback latency.
- The reference adapter produced matching text, tool arguments and answer after a fixture result. Both image paths identified the color, but detailed observations differed. The rebuilt projector matches the published combined projector SHA-256. Both video routes failed in the smoke. The newer batch adapter verified tagged transcription preservation and spoke just the transcript. Its streamed language-only case did not produce a usable baseline on either backend.
- The stock 32B E2E and 32B Flash controls both emitted a native structured Melbourne weather call and spoke the sandbox result. The 4B E2E control emitted zero calls and asked the caller to speak louder. The pinned 32B audio, vision, tokenizer and adapted Thinker shard inventories agree across these 32B product variants.
- Qwen3-4B-Instruct-2507 produced identical text-path logits from IDs and embedded IDs. On the native audio path, changed waveform inputs and zeroed features changed the logits. The first 16-update connector and a resumed 64-update connector improved held-out loss while still failing the two transcription probes. Both remain smoke checkpoints.
- All 335 pinned CANDOR clips and 100 Full-Duplex-Bench v3 examples were acquired on `/eval`. An editable CANDOR copy and complete file inventory live in `/eval/fine-tuning-suite/sophon-omni-native/datasets/candor-full-duplex-bench-editable`. It is a private local copy under the BetterUp license. Use the revision-pinned sibling for evaluation. Use the local copy for changes only.
- Full-Duplex-Bench v1 timing completed on four clips. A first concurrent replay hit a 32B E2E Talker scheduler assertion and the missing v1 clip completed in isolation. The v3 ecommerce fixture failed its structured argument gate after retry. This is partial benchmark coverage.

## Work in progress

- Reproduce the 555 original Inkling holdout cases. The local test manifest, the exact prompt and the combined projector reproduced the published SHA-256 values. The 555 source clips were present. The brokered replay uses the same model and 8,192-token slot limits with six parallel slots.
- Complete the native Inkling reference probe on the existing two-layer connector. Vendored Transformers needs pinned Hub, tokenizer, safetensors and Jinja dependencies. The runtime uses its native eager attention path after rejecting SDPA.
- Progress the first controlled acoustic connector comparisons only after recording these results. Continue with video compatibility, exact native adapter routing, 32B full-duplex stability, authenticated evaluation, general acoustic and AV transfer and artifact-bound release qualification.

The source and metrics register carries aggregate evidence. Raw CANDOR inputs, derived replay recordings, and private receipts stay off Git. No model release has been approved or published.
