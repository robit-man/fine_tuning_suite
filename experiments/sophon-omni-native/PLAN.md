# Sophon–Omni execution plan

FT-OMNI-001 revision 1.1 and the 32B P0 amendment govern this experiment. The release gates in RFC §15 apply in full. The measurements below are stage exits.

| Order | Work | Exit evidence |
|---|---|---|
| 1 | Freeze sources, assets, and baseline fixtures | Hash published Inkling IQ4_XS/IQ3_XS, checkpoint views, and original Sophon speech. Reproduce published Inkling speech, negatives, vocabulary, vision, video, and tools. Freeze prompt, clip, device, runtime, and output traces. |
| 2a | Extract standalone speech and replace output in the existing adapter | Original Talker, decoder, vocoder, and voice hashes match. Run fixed-text streaming, expressive tags, cancellation and reconnect. Pair identical Inkling media and tool turns across original Qwen3-TTS and Sophon. Require identical deterministic text and call arguments and apply G0–G2 and G5–G11. |
| 2b | Compare stock Sophon 4B E2E, 32B E2E and 32B Flash or Tag | Compare shared files and per-tensor lineage. Use the same audio and deterministic tool fixtures to measure schema, argument, continuation, turn drafting and cancellation behavior. Separate implementation presence from live output. Pin Full-Duplex-Bench v1/v3 and record exact subsets. |
| 3 | Qualify interchangeable Inkling and Qwen3-4B-Instruct-2507 backplanes | Verify independent native renderers/parsers, embedding injection, cache positions, protected recurrent state, and identical Sophon assets. Demonstrate same-question audio counterfactuals and text/vision preservation. |
| 4 | Build verified training trajectories and learn audio connectors | Audit and split by recording/source, check exact donor feature parity, demonstrate nonzero projector gradients, then train the smoke and 5k pilots. Compare random, ridge and Inkling warm start with equal budgets. |
| 5 | Native audio/video and tool supervision | Train on verified Sophon 32B conversational/tool trajectories, Qwen-Omni sensory targets, and Inkling retention replay. Require G3–G9. Test ordered AV and causal window behavior with frozen counterfactuals. |
| 6 | Representation, tool retention and efficiency ablations | Compare equal-budget SFT and activation/relational distillation, compatible same-base deltas and LoRA composition, fusion, and unified encoder candidates. Keep measurements for negative runs. Test isolated variable-loop research only on its own checkpoint. |
| 7 | Duplex, optimizations and export | Record p50/p95/p99 TTFA/TTFT and cancellation at 1/2/4 sessions with actual playback. Require G9–G12. Validate each quantized variant against its reference and exercise crash/resume. |
| 8 | Qualification, consolidation and publication | Freeze exact candidate bytes and code, complete required evaluations and clean installs, audit rights, get explicit approval, then publish and independently re-download and execute. |

The 32B control matrix includes original and tool-capable Sophon 32B, stock and tool-restored 4B, both Inkling speech paths, Inkling and Qwen 4B distillations, and expanded multimodal candidates. Freeze tool definitions, histories, result fixtures and sandbox state before running them. The standalone speech engine is independent of the teacher. Only committed turns can dispatch tools.
