# Decisions

- Keep the primary speech engine frozen. The Ornith and Prism backplanes supply native tool and speakable events using the original speech worker. A staged interface experiment is labeled separately from a native model release.
- Reuse verified local assets and all frozen evaluation fixtures. Use the earlier 536-update Qwen4 checkpoint as a failed control for native speech tool grounding.
- Treat learned duplex behavior, comprehension, speaker identity, and latency as separate measurements. Inspect the stock control before asserting that any behavior is inherited.

- The local 4B and 32B E2E inventories have eight byte-identical output files including all checked speech tensors, the Talker tokenizer and the upstream voice. The ninth file is the Talker configuration. Its parsed JSON matches and only the trailing newline differs. Retain the exact 32B configuration and validate the same derived Phosphor profile with live PCM.
- The Qwen4 cache contains all three shards from the pinned 1db0dcad checkpoint. The separate Qwen3-Omni cache contains the full donor snapshot at 26291f79. Both full tower namespaces are present in the donor index and tensor headers. Native feature parity and training are the next verification steps.
- Use shared byte-identical prefixes to compare early release on stock and Ornith. Keep stock's 450 ms release overshoots in the evaluation. Use response IDs to attribute stream data after the cancel event. Track physical buffer drain independently at playback.
- Import the licensed synthetic tag replay as authored supervision and carry its original held-out split forward. Use the existing speech grammar to screen labels. Group by decoded PCM and retain row lineage. Establish speaker independence with separate audio that contains speaker and session identities.
- Preserve full-span emphasis as a renderer stress case. Both samples acquired extra or wrong words in the ASR check. Focused spans on the same two sentences passed the rerender check. Include span placement and audible correctness when reviewing expression supervision.
