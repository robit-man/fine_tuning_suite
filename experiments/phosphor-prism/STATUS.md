# Status

The plan starts from the latest pushed Fine-Tuning Suite release. The workstation broker sees all three A100 devices with admissions open. Current leases make simultaneous ownership a scheduling question. The next executable actions are to verify the local source and clone inventory, run a short broker-scoped CUDA smoke on the repaired GPU, and qualify the existing runtime tests before training.

No Prism training or weights have been qualified. The Egg continues to run its existing Phosphor deployment.

## First qualification checks

- GPU 1 at PCIe 82:00.0 passed the broker-scoped single-device CUDA computation and host-readback check. The lease released and health remained clear. This bounds the check to the repaired card under a short light workload.
- The focused Suite baseline passed all 105 tests after enabling the existing local MCP dependency and sandbox fixture. Initial dependency-limited runs and their skip reasons are retained.
- The pinned clone digest matched the existing Phosphor release. The four original Talker/decoder tensors, tokenizer and bundled upstream voice matched across the resident 4B and 32B speech assets. The Talker configuration has the same parsed values. The next step is to compare PCM for neutral and expressive text before training any backplane.
- The complete donor checkpoint is in the speech evaluation cache. The primary Hugging Face cache contains only the corresponding configuration and tokenizer. Preserve both paths and read the full donor from its verified revision.

The shared original E2E speech worker rendered the tagged and plain controls with the exact three-recording Phosphor clone. The tagged clip played on the workstation's selected speaker. The synthesis receipt records first PCM at the speech client. This component probe leaves microphone-to-speaker timing, the accuracy of each audible tag and the adapted backplane open.

The next pending experiment is a pinned stock-behavior capture with paired causal prefixes for ordinary speech, expressive events, delayed responses, backchannels and interruption. Use those verified observations to seed the Ornith pilot and retain stock Silero and original Egg fixtures as controls.
