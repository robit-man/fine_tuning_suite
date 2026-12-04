# Quantized Qwen4 acoustic diagnostic

The standalone probe uses the llama.cpp b12973 public headers at `59b716523f1ba73be12a9f0f51eb4c072b7fa523` and the shared libraries shipped in the verified Ollama 0.40.21 distribution. The Ollama HTTP chat message schema handles text, image and tool fields. This probe calls the bundled C libraries directly to supply projected rows and a per-instance model metadata override. It exercises one acoustic span and runs no Ollama service.

## Inputs and evidence

`--text-tokens` takes whitespace-delimited IDs from the Qwen4 codec. `--audio-tokens` takes the codec's native text prefix and suffix with one `<|audio_pad|>` ID `248076` between them. `--embeddings-a` and `--embeddings-b` take distinct, equal-shape row-major little-endian float32 matrices with 2048 values per row. The paired input generator uses the frozen Qwen-Omni acoustic encoder and the existing lexical initializer. It records the input waveform, connector, codec and row hashes separately.

At b12973 `llama-graph.cpp` selects the token table for a non-mixed microbatch with token IDs. Adding text with `llama_batch_ext_add_token` and embeddings with `llama_batch_ext_add_embd` creates the row-typed mixed microbatch. `qwen4exp.cpp` maps each embedding row to the configured image marker in its PLE input. `llama-kv-cache.cpp` records that same configured marker for cached PLE predecessors. The probe gives only this model instance the `qwen4exp.ple.image_token_id` override `248076` and requires the loader's acknowledgment. The source GGUF and separate vision runtime retain their own settings.

The public b12973 header exposes `llama_model_rope_type`. The internal `llama_hparams::n_pos_per_embd` returns `GGML_MROPE_SECTIONS` for IMRoPE, which is four in the same pinned `ggml.h`. This checkpoint uses three active sections, `[11,11,10,0]`, and TYXZ input order. The pinned Transformers text execution replicates the linear position `p` across its three active rotary axes. Consequently the probe passes `[p,p,p,0]` for embedding rows and the scalar `p` for text rows, which the native batch expands to the same slots.

The probe checks that the input contains quantized weight tensors. It requires that `--gpu-uuid` match `CUDA_VISIBLE_DEVICES`, one registered CUDA device, the matching PCI bus, and reported CUDA model, compute and KV buffers. It expects full repeating and output layer offload. The pinned library's input token table uses its standard host placement. The host plugin supplies the host-side work in this CUDA execution path.

The receipt compares the paired readouts at prefill and after one shared cached input token. Each run starts with clean sequence memory. An exact A repeat checks drift. The following greedy IDs are conditional on the shared cached token, and the receipt records the unconditioned prefill argmax separately. The 512-position context and 32-row decode limit keep the diagnostic bounded. A passing receipt establishes native quantized sensitivity to the paired acoustic embeddings and a cached decode step on these inputs.

## Build and local validation

Use the exact pinned source include directories and the verified distro's `lib/ollama` directory.

```bash
g++ -std=c++20 -O1 -Wall -Wextra -Werror \
  -I"$llama_source/include" -I"$llama_source/ggml/include" \
  experiments/sophon-omni-native/probe_qwen4_quantized_acoustic.cpp \
  -L"$ollama_lib" -Wl,-rpath,"$ollama_lib" \
  -lllama -lggml -lggml-base -o "$probe"

"$probe" --validate-inputs --text-tokens "$text_ids" --audio-tokens "$audio_ids" \
  --embeddings-a "$embeddings_a" --embeddings-b "$embeddings_b"
```

For an authorized run, use one broker-assigned UUID, a positive budget verified against the artifact and active reservations, and the normalized PCI bus ID for that UUID. Use the distro's compatible CUDA plugin and pinned CPU host plugin. Pass a fresh `--ready` file path to the probe and use that file for broker readiness. Capture the library placement logs from stderr and the JSON result from stdout.
