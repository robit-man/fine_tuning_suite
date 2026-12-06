# Decisions

- Keep the primary speech engine frozen. The Ornith and Prism backplanes supply native tool and speakable events using the original speech worker. A staged interface experiment is labeled separately from a native model release.
- Reuse verified local assets and all frozen evaluation fixtures. Use the earlier 536-update Qwen4 checkpoint as a failed control for native speech tool grounding.
- Treat learned duplex behavior, comprehension, speaker identity, and latency as separate measurements. Inspect the stock control before asserting that any behavior is inherited.

- The local 4B and 32B E2E inventories have eight byte-identical output files including all checked speech tensors, the Talker tokenizer and the upstream voice. The ninth file is the Talker configuration. Its parsed JSON matches and only the trailing newline differs. Retain the exact 32B configuration and validate the same derived Phosphor profile with live PCM.
- The Qwen4 cache contains all three shards from the pinned 1db0dcad checkpoint. The separate Qwen3-Omni cache contains the full donor snapshot at 26291f79. Both full tower namespaces are present in the donor index and tensor headers. Native feature parity and training are the next verification steps.
