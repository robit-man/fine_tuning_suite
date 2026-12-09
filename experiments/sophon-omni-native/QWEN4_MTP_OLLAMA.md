# Qwen4 Ollama draft evaluation

The public `robit/qwen4-35b-a3b-obliterated:latest` passed native completion, thinking, streaming and nonstreaming structured calls, a tool-result follow-up, and red and blue image checks with Ollama 0.40.21.

The [shared experimental revision](https://huggingface.co/manitcor/Qwen4-35B-A3B-OBLITERATED-MTP-experimental/tree/0e5dcdbe8580d75401f24b86a53bfb00b83dc164) pairs a split Q4_K_M target with the stock BF16 draft from ggml-org revision `06c1bf24df22f0045948928730f4ac8169a81f30`. The public port lacks the external draft layer and runs normal autoregressive generation by default. Both draft candidates retained the public release's verified F32 vision projector and the native Qwen4 parser and renderer.

| Target | Draft off, median tokens/s | Draft on, median tokens/s | Native checks with draft |
| --- | ---: | ---: | --- |
| Current public Q4_K_M target | 24.20 | 20.63 | All passed |
| Shared split Q4_K_M target | 19.31 | 21.08 | All passed |

These are three paired short raw continuations per target, at temperature zero, with a 4,096-token context, 12 host threads, and up to three draft tokens. The broker admitted one target layer to A100 GPU 1 while keeping the remaining target layers and the full draft on the host. Output lengths varied on some prompts. The current target accepted 87 of 152 draft proposals across the timed continuations. The shared split gained 9.2% relative to its own control and still trailed the public release's 24.20 tokens/s. This comparison leaves fully offloaded throughput unmeasured. The existing backplanes stay in service and the MTP candidate stays local.

The public `56b` alias has the same manifest as `latest`, SHA-256 `0d82c6c6a3cbb98c2e0442313fd11025db47e863de0054f522d2da606086a14e`. Direct GGUF inventory counted 55,518,065,792 decoder tensor elements, including 20,480,458,752 in the n-gram embedding table. The separate vision projector adds 446,571,248, for 55,964,637,040 across the package. Qwen's 35B designation refers to the decoder core, and A3B refers to active parameters per token. [Qwen model card](https://huggingface.co/Qwen/Qwen4-35B-A3B)

Use `stage_qwen4_mtp_ollama.py` with the pinned Hub revision's LFS inventory, acquired GGUFs, and the public manifest and blobs. Post the generated request to the isolated stock Ollama server's `/api/create`. Use `smoke_qwen4_mtp_ollama.py` with the broker-assigned placement, explicit draft budget, and `--compare-draft` to repeat the native gates and continuation timings. Preserve the broker receipt, native runner log, response JSON, and layer residency together.

The workstation receipts are in `/eval/fine-tuning-suite/sophon-omni-native/experiments/qwen4-obliterated-mtp.LrSuop`. Each run directory contains `evidence.sha256`, and the `badge-audit` directory contains the tensor inventory and verified registry manifests.
