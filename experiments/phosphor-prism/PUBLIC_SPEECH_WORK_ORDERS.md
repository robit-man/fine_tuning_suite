# Phosphor public speech regression work orders

The release must answer the person who addressed it, stay quiet during unrelated speech, and speak the approved words once. Preserve the native 9B and Prism response paths, the trained Sophon floor decision and the original Talker. The work below adds regression tests to the [duplex work orders](DUPLEX_WORK_ORDERS.md) and [release gates](CONVERSATION_GATES.json). It starts from the observed failures in the [December 30 receipts](PUBLIC_SPEECH_REGRESSION.md).

## Execution and evidence

| Order | Owner | Dependency | Deliverable |
| --- | --- | --- | --- |
| [SR-01](#sr-01-reproduce-and-localize) | Evaluation | Archived audio and parent release | Frozen paired replay and failure attribution |
| [SR-02](#sr-02-isolate-the-current-speaker) | Harness and native runtime | SR-01 | One current user input and generation-bound recognition |
| [SR-03](#sr-03-distinguish-addressed-speech-and-quotation) | Intent training and runtime | SR-01 and SR-02 | Independently tested address and quotation decisions |
| [SR-04](#sr-04-review-every-public-output) | Native runtime | SR-02 and SR-03 | Grounded speech, approved actions and preserved overlap |
| [SR-05](#sr-05-correct-repeated-audio) | Speech modeling | SR-01, in parallel with SR-02 through SR-04 | Native audio attribution and verified correction |
| [SR-06](#sr-06-qualify-and-publish) | Device and release engineering | SR-01 through SR-05 | Exact production qualification, release and automatic activation |

Use the [repository rules](../../AGENTS.md) and [grafting SOP](DUPLEX_GRAFT_SOP.md). Record the active Observatory stages, broker placement, input and output hashes, model and tokenizer revisions, native precision, voice, recognizers, prompt, tools, thresholds, seeds and source commits. The harness paths below refer to the [Phosphor Harness repository](https://github.com/robit-man/phosphor-harness). Use the committed harness and Suite together. Keep raw speech, prompts and device data in the private receipt directory.

Keep the archived incidents as regression tests. Freeze a second speaker-, scene- and template-disjoint panel before fitting or selecting a candidate. Keep pairs, derivatives and duplicate recordings in the same split. A positive control must exercise each otherwise rejected behavior. Preserve every attempt, including timeouts, silent responses and failed actions. A missing required observation leaves a gate open. A single reproduced regression fails its gate.

## Current execution record

The first incident manifest contains 11 distinct recordings, including seven quiet cases, three conversational requests and a direct quotation. Its SHA-256 is `9ba41b561956d6328293a19e83ada46c66a184264e58550822dd58a22426bbce`. It is a regression panel, with fresh independent qualification still required. [Frozen manifest](</eval/fine-tuning-suite/phosphor-prism/receipts/public-speech-orders.aim4rw/incidents.json>)

| Order | Measured state |
| --- | --- |
| SR-01 | The scorer caught the previous unsolicited response, four digital timing misses and a quotation mismatch. Five of the 11 inputs were missing from that historical run. |
| SR-02 | Software tests cover early recognition, private preparation and prompt roles. The first 9B replay stalled on an auxiliary review. The bounded uncached retry completed all 11 inputs. One room review later timed out and the turn stayed private. The scorer counts the unavailable review as a failure. |
| SR-03 | The held quotation model recognized 110/165 direct requests and falsely accepted 3/7,865 negatives. Its INT8 export recognized 101/165 and falsely accepted 5/7,865. The learned readout failed qualification. |
| SR-04 | Both models produced zero PCM and zero calls on all seven room clips. The first 9B retry answered two of four addressed clips. The next answered three, missing a topic change. Prism answered four, including an inaccurate weather explanation. Both models reproduced the same compound-word boundary discrepancy on the quotation. |
| SR-05 | The independent terminal-readiness model activated on two of 16 matched pairs. A second intervention directed a skipped native terminal step through punctuation in seven of 16 pairs. Both interventions left the repeated ending audible to the independent recognizers. |
| SR-06 | Managed speech asset checks pass in software. The installed Prism configuration requires 66,500 MiB and could not fit on the assigned GPU. The workstation speaker signal failed to produce an input on either Egg. Physical qualification remains open. |

The 9B clock starts at submission of a completed recording to the native runtime. Prism uses a paced WebSocket with a retained conversation and starts at the final input frame. Both clocks end at first nonzero digital PCM. Each row below is a separate isolated replay. The measured Prism route uses 36 of 40 INT8 layers under a 47,000 MiB scope. The installed route uses 11.

| Replay | Greeting | Knowledge | Quotation | Topic change |
| --- | ---: | ---: | ---: | ---: |
| [9B bounded review](</eval/fine-tuning-suite/phosphor-prism/receipts/public-speech-orders.aim4rw/9b-score.json>) | 5.860 s | Silent | 3.703 s | Silent |
| [9B recovery](</eval/fine-tuning-suite/phosphor-prism/receipts/public-speech-orders.aim4rw/9b-recovery-score.json>) | 3.503 s | 12.910 s | 2.568 s | Silent |
| [Prism](</eval/fine-tuning-suite/phosphor-prism/receipts/public-speech-orders.aim4rw/prism-wire-score.json>) | 6.475 s | 10.631 s | 4.333 s | 4.632 s |

The latest source adds an admitted recovery path that retains the tool menu and removes the redundant disposition decision after positive review. A failed quotation extraction now suppresses the entire unrelated draft, including its action. These two changes have software coverage and require a fresh replay. The [harness source](https://github.com/robit-man/phosphor-harness/commit/8d5f7eff8f167221ece86a0948a87756101a9508) and the Suite candidate are on `experiments/phosphor-single-source-duplex-dec30`. The live package remains 0.4.169.

The [paired decoder trace](</eval/fine-tuning-suite/phosphor-prism/receipts/public-speech-orders.aim4rw/cursor/traces.jsonl>) shows the original lexical-to-end jump on frame 18. The diagnostic used the already scheduled end frame for the skipped punctuation and retained the same 3.08-second duration. The [readback](</eval/fine-tuning-suite/phosphor-prism/receipts/public-speech-orders.aim4rw/readback/results.jsonl>) still yielded a repeated final word in Large-v3 and a partial repeat in CTC. The new PCM matched the independent terminal-readiness output byte for byte. The [recognition inventory](</eval/fine-tuning-suite/phosphor-prism/receipts/public-speech-orders.aim4rw/readback/inventory.json>) covers 73 logical outputs, 31 distinct PCM and text pairs, 22 new Large-v3 runs and 12 new CTC runs. Reuse required the original waveform and reference. Four historical cue records had a different text annotation and were excluded from reuse.

For a new run, freeze the input manifest before decoding. Each row contains an ID, expected behavior, audio path, digest and, for quotations, the intended words. Bind the output to that recording and its committed generation. Keep the prompt, model, exact speech, tool receipts, packet order, timing and independent reviews with each record. Use the [scorer](score_public_speech.py) with the frozen manifest digest and all attempt rows. Exit code 0 means passed, 1 means a failure and 2 means missing evidence. An in-memory or WebSocket replay without physical speaker evidence remains pending even when its digital checks pass.

```sh
python experiments/phosphor-prism/score_public_speech.py \
  --panel "$panel" --panel-sha256 "$panel_sha256" \
  --attempts "$attempts" --output "$report"
```

## SR-01 Reproduce and localize

**Code.** [Acoustic session](../../training_suite/sophon_acoustic_session.py), [native assistant decoder](../../training_suite/models/native_turn.py), [runtime](../../training_suite/sophon_runtime.py), [speech transport](../../training_suite/sophon_speech.py), [9B replay](replay_ornith_workstation_duplex.py), [Prism replay](replay_prism_workstation_duplex.py) and [regression scorer](score_public_speech.py).

**Work.** Pair the installed 0.4.169 control and candidate on identical PCM, prior dialogue, tool catalog and device settings. Include the three archived room exchanges, distinct requests that elicited the same 43-word answer, repeated progress within one task, a topic shift and the final-word repeat. Replay individual turns and the original chronological context. Capture the committed span, native raw output and role, public proposal, approval, submitted Talker text, numbered PCM packets, client playback and actual tool effects. Map every event to its session, turn and generation. Compare the first divergence and retain the original input and output evidence.

**Completion gate.** Each known failure has a reproduced parent trace or a sealed historical trace with its first failing boundary identified. The scorer rejects a deliberately copied assistant reply, repeated progress, leaked instructions, a room response, a missing addressed answer and a duplicated PCM segment. It accepts a deliberately requested quotation and a legitimate repeated question. Report unknown attribution separately. A component result cannot certify playback.

## SR-02 Isolate the current speaker

**Code.** [Prism prompt and decoder](../../training_suite/models/qwen4_audio_backplane.py#L854), [Ornith direct turn](https://github.com/robit-man/phosphor-harness/blob/8e46529/sophon_harness/ornith.py#L1812), [Prism reference worker](https://github.com/robit-man/phosphor-harness/blob/8e46529/scripts/prism_acoustic_reference.py#L169), [acoustic session](../../training_suite/sophon_acoustic_session.py#L437) and [preview tests](https://github.com/robit-man/phosphor-harness/blob/8e46529/tests/test_live_delegation.py#L213).

**Work.** Keep system guidance in the system role and one representation of the latest utterance in the native draft. Run independent recognition for the final committed audio while drafting privately. Keep speaker history distinct from the current turn. Bind recognition, private PCM and approval to the generation that produced them. Exercise delayed, cancelled, missing and out-of-order recognition, including a new input while the previous worker is still busy.

**Completion gate.** On both backplanes the captured prompt contains one current utterance, correct speaker roles and zero private instructions in user content. A replaced preview cannot start a second recognition of the same span or authorize any speech or tool. No expired result, empty evidence or later turn can release an obsolete draft. A greeting about the assistant, a speaker self-report and a third-person question each receive the correct perspective in blind review. Verify that the genuine next turn still succeeds after cancellation.

## SR-03 Distinguish addressed speech and quotation

**Code.** [Addressee fit](fit_public_addressee.py), [CPU inference](../../training_suite/sophon_addressee.py), [address review](../../training_suite/sophon_runtime.py#L388), [quotation policy and source validation](../../training_suite/sophon_public_delivery.py#L48) and [native runtime tests](../../tests/test_native_turn_runtime.py#L156).

**Work.** Separate the decision to address the device from the decision to reproduce words. Train and calibrate on independent direct requests, quoted requests, reported speech, self-talk, named other recipients and ongoing room exchanges. Include ordinary commands containing an identical quoted span. Keep the draft out of the independent decision. Only an explicit, independently supported request can reach literal extraction. Bind the exact ordered source span to the current turn and keep the literal path free of tool effects. Record speech recognition uncertainty and score direct and overheard cases after a prior exchange.

The first fit used `prepare-quotation` on the sealed delivery partitions, followed by `fit --quotation --epochs 2 --batch-size 64 --allocator-mib 10000` with the original pinned DistilBERT checkpoint. Selection required zero false acceptance on the calibration negatives. The 30,522 training, 7,897 calibration and 8,030 held examples are text controls. They include synthetic request forms and share the original scene boundaries. Keep the failed held results separate from future calibration. [Fitting inventory](</eval/fine-tuning-suite/phosphor-prism/receipts/public-speech-orders.aim4rw/quotation-data/inventory.json>) · [Held scores](</eval/fine-tuning-suite/phosphor-prism/receipts/public-speech-orders.aim4rw/quotation-fit/result.json>)

**Completion gate.** Both models keep every archived quiet case silent with zero public replies, PCM, tool calls or effects. Each model passes at least 300 independently registered negatives with zero unsolicited speech or action. Every direct quotation in the incident panel and at least 40 independent matched direct requests reproduce the requested span once, without the instruction or extra words. All corresponding overheard, reported and other-person controls stay quiet. A generic address decision plus a matching extract must fail authorization. The same build answers every ordinary addressed incident control and passes the registered positive action thresholds. Report each family separately.

## SR-04 Review every public output

**Code.** [Public delivery checks](../../training_suite/sophon_public_delivery.py#L91), [native dispatch](../../training_suite/sophon_runtime.py#L720), [private PCM preparation](../../training_suite/sophon_runtime.py#L1533), [native call and speech tests](../../tests/test_native_turn_runtime.py) and [tool-effect scoring](score_prism_intent_replay.py).

**Work.** Review the exact words and actions proposed for each opening, progress segment, continuation and final reply. Ground each against the latest committed request, prior audible output and real receipts. Compare a fresh reply, copied prior speech, a correction, an interrupted tool and a repeated progress segment separated by other updates. Keep preparation concurrent with capture, recognition and review. Trace first decoder token, private PCM, approved PCM and physical onset. Test stale audio and cancellation at each boundary.

**Completion gate.** Zero unrelated tangents, unintended imitation, repeated progress, role inversions, leaked private instructions, false completion claims or stale audio on all incident and fresh regression turns. Every addressed incident turn receives a relevant audible answer. A valid repeated question and an authorized quotation still work. Each task produces the verified effect and a grounded spoken result. No public words or effects precede commit. Preserve the overlap, interruption and tool limits in WO-05 through WO-07. Report every miss and the separate first-PCM and first-audible clocks.

## SR-05 Correct repeated audio

**Code.** [Native cursor capture](../sophon-voice/capture_reply_endpoints.py), [stop-head guard](../sophon-voice/stream_stop_guard.py), [terminal readiness](../../training_suite/training/sophon_voice/terminal_readiness.py), [punctuation readout](../../training_suite/training/sophon_voice/punctuation_advance.py), [native speech client](../../training_suite/sophon_speech.py#L394) and [paired endpoint scoring](../sophon-voice/score_talker_endpoint_factorial.py).

**Work.** Hold the approved words, original Talker, conditioning and decoder fixed. Compare the native cursor, stop logits, emitted frames, E2 windows, HiFT output, wire PCM and playback. Use the archived lexical-to-end jump and controls with normal punctuation, long words, short answers, extended speech and deliberate terminal cues. The earlier stop guard never activated on the failure. Removing an end frame lost the intended word in Large-v3. Test a learned lexical completion decision or decoder correction using only separate training material. Reuse recognition for identical waveform, reference and recognizer settings.

**Completion gate.** The original incident retains the complete final word exactly once in full Whisper Large-v3, independent CTC and two blind listening reviews. At least 40 fresh matched endings per affected family retain their intended terminal words and cues, with zero unrequested repeated or inserted syllables and no new omissions. No new lexical errors on unchanged controls. Keep the frozen pronunciation, voice identity and expression gates. Verify packet order, sample counts and interruption behavior through the real client. A shorter waveform alone earns no credit.

## SR-06 Qualify and publish

**Code.** [Physical clock scorer](score_physical_latency.py), [Egg replay](replay_egg_production_voice.py), [release gate](DUPLEX_WORK_ORDERS.md#wo-08-verify-physical-playback-and-release), [bundle verification](publish_duplex_grafts.py) and [harness release script](https://github.com/robit-man/phosphor-harness/blob/8e46529/tools/release.py#L72).

**Work.** Test the same frozen candidate on the installed 9B and Prism profiles. Verify that each device actually loads the reviewed addressee assets and voice. Use an independently audible source at each microphone and record speaker output with bounded clocks. Repeat the incident and fresh panels after a clean installation, restart and rollback. Run the full registered capability, duplex and pronunciation gates. For a model change publish the verified affected weights, manifests and instructions to their matching Hub repositories. For a runtime change use the committed harness release workflow. Verify the package and remote revisions, promote the qualified commit and observe automatic updates on both Eggs, the laptop and the workstation.

**Completion gate.** SR-01 through SR-05 pass on the exact release configuration. Each physical route meets WO-08 with at least 100 warm responses and 80 interruptions. Every first useful reply is under five seconds from the last voiced sample on each Egg. Apply the stricter under-three-second duplex target and the registered percentile limits for promotion. A missing microphone capture, failed response or wrong placement cannot count as a pass. Verify immutable Hub and npm readback, matching running hashes after automated delivery and a fresh successful physical replay on each target. Record the rollback identities and final decision.
