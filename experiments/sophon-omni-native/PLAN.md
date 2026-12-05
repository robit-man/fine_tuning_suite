# Sophon–Omni execution plan

FT-OMNI-001 revision 1.1 and the 32B P0 amendment govern this experiment. The release gates in RFC §15 apply in full. The measurements below are stage exits.

| Order | Work | Exit evidence |
|---|---|---|
| 1 | Freeze sources, assets, and baseline fixtures | Hash published Inkling IQ4_XS/IQ3_XS, checkpoint views, and original Sophon speech. Reproduce published Inkling speech, negatives, vocabulary, vision, video, and tools. Freeze prompt, clip, device, runtime, and output traces. |
| 2a | Extract standalone speech and replace output in the existing adapter | Original Talker, decoder, vocoder, and voice hashes match. Run fixed-text streaming, expressive tags, cancellation and reconnect. Pair identical Inkling media and tool turns across original Qwen3-TTS and Sophon. Require identical deterministic text and call arguments and apply G0–G2 and G5–G11. |
| 2b | Compare stock Sophon 4B E2E, 32B E2E and 32B Flash or Tag | Compare shared files and per-tensor lineage. Use the same audio and deterministic tool fixtures to measure schema, argument, continuation, turn drafting and cancellation behavior. Separate implementation presence from live output. Pin Full-Duplex-Bench v1/v3 and record exact subsets. |
| 3 | Qualify interchangeable Inkling and Qwen3-4B-Instruct-2507 backplanes | Verify independent native renderers/parsers, embedding injection, cache positions, protected recurrent state, and identical Sophon assets. Demonstrate same-question audio counterfactuals and text/vision preservation. |
| 3b | Add the exact OBLITERATUS Qwen4-35B-A3B variant to the Sophon 32B replacement comparison and Omni deployment matrix | Verify the pinned Transformers and Ollama architectures against the modified tensors, qualify native structured tools and result reinjection, pair the backend's visible output with frozen Sophon speech, then measure preserved audio and vision. Test the unchanged 32B E2E baseline on the same fixtures. The separate Ollama port needs a qualified native GGUF and remote pull-and-run verification. |
| 4 | Build verified training trajectories and learn audio connectors | Audit and split by recording/source, check exact donor feature parity, demonstrate nonzero projector gradients, then train the smoke and 5k pilots. Compare random, ridge and Inkling warm start with equal budgets. |
| 5 | Native audio/video and tool supervision | Train on verified Sophon 32B conversational/tool trajectories, Qwen-Omni sensory targets, and Inkling retention replay. Require G3–G9. Test ordered AV and causal window behavior with frozen counterfactuals. |
| 6 | Representation, tool retention and efficiency ablations | Compare equal-budget SFT and activation/relational distillation, compatible same-base deltas and LoRA composition, fusion, and unified encoder candidates. Keep measurements for negative runs. Test isolated variable-loop research only on its own checkpoint. |
| 7 | Duplex, optimizations and export | Record p50/p95/p99 TTFA/TTFT and cancellation at 1/2/4 sessions with actual playback. Require G9–G12. Validate each quantized variant against its reference and exercise crash/resume. |
| 8 | Qualification, consolidation and publication | Freeze exact candidate bytes and code, complete required evaluations and clean installs, verify redistribution rights, publish qualified artifacts, and independently re-download and execute. |

The 32B control matrix includes original and tool-capable Sophon 32B, stock and tool-restored 4B, both Inkling speech paths, Inkling and Qwen 4B distillations, and expanded multimodal candidates. Freeze tool definitions, histories, result fixtures and sandbox state before running them. The standalone speech engine is independent of the teacher. Only committed turns can dispatch tools.

### Learned-procedure breadth and recovery

1. Reproduce promotion and retirement failures against the existing Egg tool service with an isolated ledger. Verify positive navigation and negative preconditions against local HTTP requests. Preserve every baseline result.
2. Qualify the corrected state machine using the same browser corpus. Require the two post-retirement demonstrations to count on previously seen paths, and reject distinct totals without a jointly independent pair.
3. Qualify model-selected tool use, realized browser effects, and spoken completion on the deployed voice service. Re-run the paired prompts and keep the unseen cases separate, including missing links and dependent navigation. Record redundant calls and recognition errors separately.
4. Run focused recovery for remaining failure classes and preserve the original outcome beside each retest. Verify runtime and package hashes before promotion.
