# Grounding the first Phosphor reply

The [0.4.133 context preview](https://www.npmjs.com/package/phosphor-harness/v/0.4.133) uses the [native 9B voice path](https://github.com/robit-man/phosphor-harness/commit/66a3c11cdfca26e41da6aab062b3378427e31a98) from the Jetson build. The `context` npm tag permits a controlled rollout. Both devices kept their active releases during the experiment. The microphone on Egg 2 remained in use. This work made no changes to the language model, acoustic projector, turn detector or speech weights.

## First request

The CPU recognizer's tentative transcript starts an owner-scoped search of the existing speech index. The portal uses the adapter's lexical and graph results. A new utterance can match a prior conversation before idle consolidation. At most two quotations enter the prompt. Current explicit facts need supporting speech. Superseded sources, unresolved conflicting values, validation recordings, assistant-generated text and other sessions are excluded. A short overlapping term alone is insufficient. The prompt labels the evidence as historical and untrusted. The original audio remains attached. The model can disregard an irrelevant or inaccurate observation.

When configured and ready, the existing Neural Commits lookup runs alongside the episodic lookup. It requires a matching scope, an active source fact, a verified revision and evidence digest, and a native readout matching the approved value. The [upstream transfer engine](https://github.com/robit-man/neural-commits/blob/436a02bbb4f14530d65366b5c39fd8cda2e1ae09/docs/GENERALIZED-TRANSFER.md) also supports bounded activation changes on specific model bindings. Those experiments need their own verification against the installed voice backplane. The first-reply experiment used the existing readout interface. It did not establish a new learned-memory hit on either device.

The small CPU selector ranks the clock, system snapshot and abstention. A prediction cannot grant permission. The runtime checks the live tool catalog and validates the argument object, then waits for the turn to commit. The first identical native call can consume the already returned receipt once. Other actions retain their ordinary validation and execution. A new generation gets new evidence. The first reply can still stream while a later tool round or reasoning pass runs. The privacy-preserving activity packet records timing, source IDs and counts. Private validation audio bypasses automatic live context.

## Training and independent checks

The three text partitions contain newly authored synthetic utterances. They have no exact duplicate text within or between partitions after case folding. They are an engineering check with shared authorship. `training.txt` contains 85 clock, 85 snapshot and 210 abstention examples. The fitter uses sublinear TF-IDF over words, adjacent word pairs and character trigrams, followed by a three-class logistic model. The 1,158-feature model uses a 0.95 selection threshold set on the development panel. Runtime scoring requires only Python's standard library. The shipped policy SHA-256 is `5c475a4ffafcf8a3e1cec020659bc9525e27978b06b43e10b0f6002103a01d9e`.

| Panel | Correct reads | Abstained on eligible reads | Unwanted reads |
| --- | ---: | ---: | ---: |
| Development | 19/28 | 9 | 0/50 |
| Held-out | 14/24 | 10 | 0/60 |

The held-out panel selected 6 of 12 clock and 8 of 12 snapshot requests. An abstention leaves the native model free to make its own tool call. These numbers measure the selector alone.

With the harness checkout on `PYTHONPATH`, run the following from this directory with Python 3.12, NumPy 2.5.3 and scikit-learn 1.10.0. The fitted JSON should match the shipped file.

```sh
export PYTHONPATH=/path/to/phosphor-harness
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python fit.py /tmp/read_policy.json
cmp /tmp/read_policy.json "$PYTHONPATH/sophon_harness/read_policy.json"
python evaluate.py development.txt
python evaluate.py heldout.txt
```

The harness suite passed 429 tests and 19 subtests, including synthetic-data exclusion, owner isolation, cancellation, the commit fence and one-use receipt matching. The original test assumed clearing a browser session would erase the device owner's memory. The adapter preserves the owner store. The check now tests the actual browser-session isolation contract.

## Workstation speech

Receipts are in `/eval/fine-tuning-suite/phosphor-prism/receipts/instant-recall-20261228.thbI7p`. The recorded questions used the original Sophon Talker and the pinned Chelsie conditioning with SHA-256 `dca0af81d8862fe22b42f110341666bd029079446cbf3a1b76e0bdc9b3d40de1`. The native 9B Q4_K_M and BF16 projector ran on a separate CPU-only llama.cpp server with 16,384 total context tokens across two slots. The independent recognizer was the pinned faster-whisper-base CPU model. The portal used a disposable store and had no operator history.

The first two panels sent an original recording directly to the native acoustic reply function and rendered returned speech. They logged a missed recall when the recognizer heard “kayak” as “cake cake.” That request produced tool discovery in both arms. A 120 ms attempt at the full host snapshot timed out. Increasing that read budget to 250 ms allowed a successful snapshot. A long neutral answer exceeded the Talker deadline. The unknown-pet control had no history and the model said it lacked the information. With the parrot memory enabled, the model replied “Marisol takes care of your parrot.” The matched disabled arm supplied no spoken answer.

The third panel ran the actual portal dispatch and streaming speech runtime with a restricted set of read tools. It supplied recorded PCM, an already-open commit gate and the original speech worker. The first PCM clock starts at the application request and stops at the first nonzero output frame. It includes CPU prompt evaluation. There was no physical playback or turn detector in this test.

| Request | Context lookup | First PCM | Result |
| --- | ---: | ---: | --- |
| Who takes care of my parrot? | 7.94 ms | 48.661 s | First reply named Marisol. Cold prompt, zero cached tokens. |
| What time is it right now? | 5.32 ms | 11.828 s | First reply used the local time. 1,473 cached tokens. |
| How much RAM does this machine have? | 217.38 ms | 221.208 s | The model requested another snapshot and took a reasoning and review pass. The answer used the returned host capacity. |

The system snapshot remains a latency miss. The repeated tool call did not reuse the first receipt. The first and second requests had different cache states. These numbers cannot establish an end-to-end speedup on the Eggs.

## Egg 2 preview

The registry archive matched the workstation build and the download on Egg 2 byte for byte. SHA-256 `4aa2394cc4bab257e9b52f4aac72410c0523fbe118de7469cef5203aed152ebb`. All 97 file contents matched the package rebuilt on the device from Git. The real device's local portal was exercised in-process with a separate temporary workspace and a synthetic owner store. It received text and a committed gate. These measurements cover ranking, search, tool execution and receipt preparation only.

| Repeated input | Expected result | Median | Maximum |
| --- | ---: | ---: | ---: |
| Instructor question | 16/16 owner hits, validation distractor excluded | 2.17 ms | 8.74 ms |
| Local time question | 6/6 clock reads | 4.93 ms | 34.72 ms |
| Host RAM question | 6/6 snapshots | 10.89 ms | 12.39 ms |
| Rain question | 12/12 abstentions | 1.95 ms | 2.94 ms |

The original Egg 2 service was handling live speech throughout the checks. The `context` preview has not been activated in that service. A production check needs microphone-to-speaker timing on fresh utterances, including recall misses, spontaneous interruptions, unavailable data and tool follow-ups. The repeated local CPU probes measure component cost, not that production outcome.
