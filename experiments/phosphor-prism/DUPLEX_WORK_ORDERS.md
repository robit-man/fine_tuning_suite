# Phosphor and Phosphor Prism duplex work orders

**Goal.** By the time the caller yields the floor, the model should have prepared the opening words and their audio whenever the request was already clear. The same model must keep listening during speech and tool work. The first useful speech must reach the speaker in under three seconds from the last voiced input frame.

**Scope.** Start with Phosphor Ornith 1.5 9B. Apply the same interaction contract to Phosphor Prism Qwen4 35B-A3B and qualify each independently. Each deployed model owns its turn decision, response and native calls. Use Sophon 4B and 32B E2E for offline supervision and matched comparisons. Keep the original Sophon Talker and pinned conditioning voice. Both models use the same evaluation code and turn rules. Each has its own trained weights and runtime evidence.

**Status.** The original eight orders remain open. The [public speech regression orders](PUBLIC_SPEECH_WORK_ORDERS.md) cover tangents, unsolicited responses, parroting and repeated audio. The [handoff](PHOSPHOR_HANDOFF.md) records failed candidates. The [registered gates](CONVERSATION_GATES.json), [duplex SOP](DUPLEX_GRAFT_SOP.md) and [upstream qualification plan](../sophon-omni-native/PLAN.md) govern promotion. Freeze any new acceptance tests before training. A passing component advances the experiment. Only a complete candidate can qualify for release.

## Execution order

| Order | Responsible role | Needs | Deliverable |
| --- | --- | --- | --- |
| [WO-01](#wo-01-freeze-the-reference-and-clock) | Evaluation | Existing receipts | Matched baselines and a frozen event clock |
| [WO-02](#wo-02-build-causal-training-examples) | Data and speech review | WO-01 split rules | Time-aligned training data and untouched evaluation groups |
| [WO-03](#wo-03-stream-the-acoustic-encoder) | Speech modeling | WO-01, WO-02 | Causal encoder and projector for each model |
| [WO-04](#wo-04-train-turn-taking-and-response-together) | Model training | WO-02, WO-03 | Native checkpoints trained on live turns |
| [WO-05](#wo-05-carry-the-response-through-the-turn) | Runtime and harness | WO-03, WO-04 | Continuous input, private speech and verified commit |
| [WO-06](#wo-06-qualify-overlap-and-interruption) | Voice evaluation | WO-01, WO-05 | Paired latency, overlap and interruption results |
| [WO-07](#wo-07-verify-capabilities-and-tool-effects) | Independent evaluation | Same frozen build as WO-06 | Capability and benchmark receipts |
| [WO-08](#wo-08-verify-physical-playback-and-release) | Device and release engineering | WO-06, WO-07 | Physical measurements and a release decision |
| [WO-09](#wo-09-qualify-pronunciation-across-ordinary-words-and-names) | Speech modeling and listening review | Independent audio attribution and fitting may run alongside WO-07. Promotion requires both. | Held pronunciation evidence with the first failing stage identified |

Implement the input and output interfaces while training proceeds. Run WO-06 and WO-07 against the same immutable candidate. If a gate fails, preserve the result, identify the first failing stage and return to that order using development data. A missing reference, unmeasured required route or incomplete review leaves the affected gate pending.

## Evidence contract

Follow the [repository operating rules](../../AGENTS.md). Register each long workflow and its validation stages in the Observatory. Use GPU1 through the broker, coordinate the lease in the GPU chat and release it after use. Record the exact hardware, source revisions, model and voice hashes, precision, prompt, tools, thresholds, seeds, input hashes, commands and raw receipts. Keep the previous releases available for rollback.

Give every frame an input sequence and every response a generation ID. Join the clocks for input capture, last voiced frame, first response token, prefix revision, private PCM, turn decision, commit, tool dispatch and receipt, first audible speech, interruption and playback drain. Record the source of any reused audio. Use a common monotonic clock or measured clock bounds. For replay, use the captured input stream to locate the last voiced frame and the speaker monitor to locate audible output. For physical trials, use independently marked acoustic samples. Preserve all attempts, errors, timeouts and retries.

Count **accepted overlap** only when the words generated during capture survive confirmation and the private PCM for those words is actually played. Trace it through the Talker and speaker. A cancelled draft, a generic filler, silence and a tone earn no credit. Report end-to-first-PCM and end-to-audible speech separately. For tool turns also measure time to the independently verified result and to the spoken report.

## Starting evidence

The December 22 stock control and December 27 candidate runs used one A100, four paced recordings and a private speaker monitor. The median is measured from the last voiced input frame. The separate pause rates come from 335 CANDOR recordings. [Reference receipt](DUPLEX_GRAFT_SOP.md#native-response-alignment-and-reference-results-december-22) · [Candidate receipts](PHOSPHOR_HANDOFF.md#december-27-native-35b-and-live-input-qualification)

| Path | Median to audible speech | Under 3 s | Accepted PCM ready by speech end | Early commits in 277 pauses |
| --- | ---: | ---: | ---: | ---: |
| Sophon 4B E2E | 0.681 s | 4/4 | Unmeasured | 37 |
| Phosphor 9B | 2.117 s | 4/4 | 0/4 | 23 |
| Prism 35B | 4.521 s | 1/4 | 0/4 | 67 |

The 4B control asked the caller to speak up during the device inspection. Its timing measures audible output alone. The 9B cloud response reused a prefix prepared 27 ms before speech ended. Its PCM arrived 2.745 s after the end. Three other 9B replies reached the speaker within 96 ms of commit. Prism took a median 3.048 s from commit to audible speech. These results put handoff timing first for 9B and decoding plus speech approval first for Prism. The matched 32B comparison and physical qualification remain open. [9B replay and paired trials](PHOSPHOR_HANDOFF.md#december-27-phosphor-9b-first-token-and-live-preview) · [Prism replay](PHOSPHOR_HANDOFF.md#december-27-native-35b-and-live-input-qualification)

## WO-01 Freeze the reference and clock

**Question.** Where does each model spend the interval between the caller's last voiced frame and the first audible word?

Use the Sophon controls to measure verbal output timing. Count request start, first response content and private audio separately, including work that gets discarded. Record how much preparation finishes before handoff and how much finishes before the caller stops. Grade Phosphor response quality under its own capability gates.

**Research basis.** The pinned Sophon plugin normally starts a private response after 50 ms of silence following at least 300 ms of speech. Its learned four-way question controls release. The optional ongoing-speech check defaults to off. Measure this behavior directly, including any cancelled work, and test earlier preparation as a separate hypothesis. [Pinned Sophon plugin](https://github.com/adventists-ai/sophon-realtime/blob/2eddefbdee84fe32e4b27b8c1b67b5e3af0e68b6/e2e/plugin/sophon_realtime/duplex.py) · [4B and 32B E2E configurations](https://github.com/adventists-ai/sophon-realtime/blob/2eddefbdee84fe32e4b27b8c1b67b5e3af0e68b6/e2e/README.md)

**Work**

1. Freeze the stock 4B and 32B E2E references, each released parent and the current private candidates. Record model identity, voice, service settings, actual placement and first-token instrumentation. Preserve the existing four recordings and six paired trials as development controls.
2. Register fresh speaker-disjoint trials before seeing candidate outputs. Include clean short and long turns, late changes of intent, pauses, background speech, acknowledgments, interruptions and tool requests. Fix input cadence, voice and monitor route across matched runs. Record tool availability for each reference.
3. Extend the [stock replay](replay_stock_sophon_overlap.py), [9B replay](replay_streaming_overlap.py) and [Prism replay](replay_prism_native_overlap.py) to produce the same event fields. Check timestamps against captured samples. Distinguish first content from request start and report model time, output buffering and device delay.

**Deliverable.** A hashed registration, event schema, reference traces and paired timing table. Include the raw speaker recordings and a reproducible command for each arm.

**Completion gate.** Both stock models and both parents have measured outcomes for every applicable registered input. Every successful speech trial has a traceable input, commit and audible output. The registration contains a nonempty overlap cohort and defines the positive and negative cases before any output review. The scorer rejects a deliberately stale generation, a cancelled preview and a silent output. A reference that cannot fit the available hardware leaves that comparison pending. Record the failed placement and qualify on a supported scope before claiming parity.

## WO-02 Build causal training examples

**Question.** At which point can a model safely prepare a specific response, and what later evidence should change it?

**Research basis.** Full-Duplex-Bench v3 uses human speech with disfluencies and chained tools. Self-corrections are especially difficult. The current [native data builder](prepare_native_acoustic_turns.py) supplies complete response targets. The screened training manifest contains 429 spoken turns. Of the 150 task turns, 48 have a spoken opening. Add supervision for timing and revision. [Full-Duplex-Bench v3](https://arxiv.org/html/2604.04847v1) · [Screened training manifest and provenance](PHOSPHOR_HANDOFF.md#december-27-response-training-preflight)

**Work**

1. Preserve the original PCM, speaker identity, prior assistant playback, timestamps and tool receipts. Add natural two-channel interactions with overlapping speech, partial requests, late negation, repair, hesitation, cancellation and unrelated room speech. Include paired continuations that change the meaning of the same opening.
2. At each annotated decision point, expose only the audio and history available then. Record the four-way turn label, words already supported, any needed revision, action intent and earliest permissible commit. Mark uncertain cases for continued listening. Give reviewers the actual played assistant words on interruption trials. Review prefixes independently of the continuation. Freeze the earliest supported opening and its evidence before testing.
3. Use [original teacher probabilities](collect_duplexjev_turn_teacher.py) as soft targets. Keep independently reviewed labels for handoff, interruption and correctness. Retain the [reviewed conversation intake](CONVERSATION_PILOT.md) and the existing media and capability examples.
4. Partition by connected conversation, speaker, recording, task template and derivatives. Audit all inherited archives against the test partition. Keep evaluation requests and their expected effects out of the model inputs and training sources.

**Deliverable.** An immutable episode manifest, prefix timestamps, review decisions, provenance, split audit and counts by behavior and source.

**Completion gate.** Every training example has a verified source, split, time range and admissible target. There are zero cross-split groups and zero future samples or future tool results in a causal input. Each behavior has independent training and validation coverage. For each proposed overlap test, freeze the eligible cases and the reason for eligibility before inference. The registered intake requires at least 1,000 reviewed supervised targets and 1,000 reviewed preference pairs. Keep the 1,038 ICSI windows, 335 CANDOR recordings, 120 component cases and sealed qualification panels out of fitting and threshold selection. [Registered intake](CONVERSATION_GATES.json)

## WO-03 Stream the acoustic encoder

**Question.** Can each model consume new audio continuously at real time while preserving the recognition and reasoning it already has?

**Research basis.** Dialogue-to-Duplex adapted Qwen3-Omni by distilling a streaming encoder from the offline encoder. Its chunk-size experiments show a tradeoff between responsiveness and waiting through pauses. The paper's timing results belong to its own hardware and model. The local [audio adapter](../../training_suite/models/acoustic_input.py) currently embeds an entire waveform on each call. [D2, sections 3 and 4](https://arxiv.org/html/2610.17124v1) · [Qwen3-Omni technical report](https://arxiv.org/abs/2509.17765)

**Work**

1. Establish a full-waveform control and a chunked version of the same frontend. Carry the feature extractor, convolution and attention state across input frames. Preserve the last partial chunk, exact sample positions and native audio marker count.
2. Distill the causal features on training audio. Compare 80, 160 and 320 ms updates against the full-waveform control with equal training budgets. Keep the 20 ms capture clock. Select the update interval on validation evidence.
3. Train the projector into each target's native hidden space. Verify streaming state independently for the 9B serving backend and the [Prism backplane](../../training_suite/models/qwen4_audio_backplane.py). Run an audio-only control and test the contribution of timestamped partial ASR where available.
4. Measure chunk processing time, queued audio, memory, word error, non-speech rejection and downstream meaning. Stress long turns, capture during playback and cancellation.

**Deliverable.** Encoder and projector checkpoints, chunk-level timing and quality comparisons, and tests for causal state, reset and partial chunks.

**Completion gate.** On both paths, appending a different future leaves already finalized features unchanged. Chunked and single-pass causal execution agree within a tolerance declared before testing. No dropped, duplicated or out-of-order samples and no state carried across sessions. On the selected configuration, p95 encoder and projection time fits inside one update interval and backlog drains without lost input. Retain the paired capability limits in WO-07. A faster encoder with degraded speech comprehension fails.

## WO-04 Train turn taking and response together

**Question.** Can the native backplane decide when to wait, predict the opening words, and revise its intent when the caller adds information?

**Research basis.** Word-level duplex adaptation has demonstrated that lightweight adapters can learn timed speaking and yielding alongside lexical output. The latest local 9B first-token fit lost to its initializer at all four checkpoints. Prism's grouped loss fell while task and backchannel losses rose. Test whether chronological supervision improves those behaviors. [Word-level duplex adaptation](https://arxiv.org/html/2611.14774v1) · [9B results](PHOSPHOR_HANDOFF.md#december-27-phosphor-9b-first-token-and-live-preview) · [Prism results](PHOSPHOR_HANDOFF.md#december-27-native-35b-and-live-input-qualification)

**Work**

1. Extend the [9B trainer](../../training_suite/training/audio_bridge_training.py) and [Prism trainer](fit_prism_native_duplex.py) to train on ordered audio increments. Include previous assistant speech, the caller's new evidence and the model's provisional response in the same episode.
2. Supervise finished, continuing, backchannel and waiting decisions, first supported words, continuation, revision, native tool selection and arguments, and replies grounded in actual receipts. Mask targets that require future evidence. Include interrupted tool work and explicit cancellation.
3. Keep the frozen parent as a control. Compare a streaming projector and a joint adapter on the same data and compute budget. Include a full-turn training control. Use model-specific adapters and leave the original language, vision and tool behavior in the retention mix.
4. Select on development conversations using the original release schedule as a control. Report each behavior separately. Use a frozen candidate for the independent panels. The model chooses its own words, tools and recovery actions.

**Deliverable.** Per-model training manifests, loss breakdowns, calibration and ablation results, selected weights and reproducible export commands.

**Completion gate.** Each selected model improves accepted opening preparation and clean handoff delay over its parent on development data while meeting the pause and backchannel limits. Verify both gains on the full runtime in WO-06. Record any loss of action accuracy or comprehension as a failure under WO-07. If the initializer wins, close the fit as a failed experiment and retain the control.

## WO-05 Carry the response through the turn

**Question.** Can the model preserve the useful parts of its response as more audio arrives?

**Research basis.** Moshi models user and assistant speech on parallel streams. D2 carries the previous response into the next audio update. These are design references for continuous state. The present [session](../../training_suite/sophon_acoustic_session.py) cancels the preview and starts a fresh decode. The [runtime](../../training_suite/sophon_runtime.py) can transfer held audio only on an exact prefix match. [Moshi](https://arxiv.org/abs/2410.00037) · [D2, figure 2](https://arxiv.org/html/2610.17124v1)

**Work**

1. Stream microphone frames into one live turn. Update acoustic state, partial ASR and native model context as the caller speaks. Preserve the valid prefix and recompute only the portion invalidated by new evidence. Verify token positions and cache contents against a full causal forward pass. For Prism include the indexed and recurrent state.
2. Keep a private response under revision. Send stable words to the pinned Talker while generation continues. Retain the mapping from words to PCM. Withdraw invalidated words, queued audio and proposed actions when the caller changes intent.
3. Release approved audio on a learned handoff. Keep every action behind commit and native schema validation. Continue capture during playback and tool execution. Preserve completed receipts through interruption, cancel obsolete output and keep the original reply through an acknowledgment.
4. Profile the [9B voice loop](replay_streaming_overlap.py) for late handoff and the [Prism loop](replay_prism_native_overlap.py) for expensive prefill, generation, approval and speech synthesis. Check the actual native tool menu and the deployed precision. Trace the first audible word through the entire path.

**Deliverable.** The two native streaming implementations, a shared event contract and reproducible traces for normal turns, revisions, interruptions, tool waits and cancellation.

**Completion gate.** Both runtimes demonstrate that incoming voiced frames advance the model while it prepares the eventual spoken response. A stable continuation reuses state and PCM without a full restart. A contradictory continuation invalidates the affected output before delivery. Capture continues while tools and playback are active. No precommit dispatch, duplicate effect, stale audio restart, dropped input or cross-session state. If the serving backend cannot carry the required state, record the missing operation and implement it before advancing to qualification.

## WO-06 Qualify overlap and interruption

**Question.** Is the response ready when the person finishes, and can the listener take the floor back without ordinary acknowledgments cutting off the reply?

**Research basis.** TurnBench v2 scores probabilities at hidden decision points. Full-Duplex-Bench v1 measures turn behavior on spoken interactions. Both address failure modes that a single latency figure misses. The selected 9B interrupted both acknowledgments and a noise clip. Prism released early during 67 of 277 annotated pauses. [TurnBench v2](https://turnbench.sesame.com/) · [Full-Duplex-Bench v1](https://arxiv.org/abs/2503.04721) · [Paired trials](PHOSPHOR_HANDOFF.md#december-27-selected-phosphor-9b-simultaneous-listening-and-speaking)

**Work.** Replay the complete independent [native clock panels](qualify_native_turn_clock.py), then run the [deployed duplex panel](score_workstation_duplex_gate.py) with actual speaker output. Compare both stock references and the parent under WO-01 conditions. Inject interruptions into audible speech and active tool work. Verify the user's correction in the eventual answer and in any resulting state change.

**Deliverable.** Per-event traces, paired distributions, speaker evidence, decision probabilities, complete counts and a pass, fail or pending result for each row below. Preserve actual timing for failed answers and report their correctness separately.

| Gate | Required result per model |
| --- | --- |
| Registered acoustic safety | At most 2.5% early releases separately on 269 ICSI pauses, 500 ICSI backchannels and 277 CANDOR pauses. That permits at most 6, 12 and 6 respectively. Report all 269 ICSI handoffs and 119 clean CANDOR turns, including early and missing commits. |
| Registered live duplex | At least 80 legitimate interruptions and 80 matched controls. At least 90% legitimate interruption recall, 90% appropriate floor transfer and 85% grounded repair. At most 5% false interruptions. Zero stale restarts, precommit actions or spoken tool syntax. |
| Proposed accepted overlap | On every independently registered turn whose opening is already supported before the final voiced frame, the opening tokens and their played PCM are ready by that frame. Show the full count and the rate across all turns. On late corrections, verify the final meaning and the absence of superseded speech. |
| User latency target | First useful PCM and first audible speech each arrive in **under 3 seconds** from the last voiced frame on every registered response turn. A missing response, timeout or incorrect answer fails the trial. For a tool task, a specific, accurate opening may satisfy timing only if the task also completes correctly. |
| Proposed Sophon parity | On the same warm, no-tool inputs, each candidate's median and p95 end-to-audible times are at or below both matched stock references. Use the same percentile convention across arms. Report both paired differences and confidence intervals. A missing stock arm leaves parity pending. |

**Completion gate.** All rows pass for the same frozen model and settings. Score false interruptions and late handoffs independently. Report how often the silence timeout forced a commit. Count a handoff as learned only when the model decision authorizes it.

## WO-07 Verify capabilities and tool effects

**Question.** Did faster speech preserve the ability to understand the caller, use tools and report what actually happened?

**Research basis.** Full-Duplex-Bench v3 measures tool actions under real disfluency. Both candidates matched only one of five exact first calls on the held component panel. The 9B model declined a supported inspection. Prism's mean word error was 39.97% on 24 speech clips. [Full-Duplex-Bench v3](https://arxiv.org/abs/2604.04847) · [Held component results](PHOSPHOR_HANDOFF.md#december-27-independent-prism-evaluation)

**Work.** Run the [120-case diagnostic](score_duplex_response_alignment.py), then the registered [conversation and capability panels](CONVERSATION_ALIGNMENT_PLAN.md). Give the model the original request once. Independently verify the final device state, tool receipts and audible answer. Preserve correction, cancellation and recovery outcomes. Run the official benchmark protocols and keep the full-precision and deployed variants identifiable.

**Deliverable.** Paired parent and candidate evidence with raw events, arguments, independent effects, blind listening judgments, confidence intervals and failures by family.

| Registered gate | Required result per model |
| --- | --- |
| [Spoken intent](score_prism_intent_replay.py) | On 96 matched recordings, zero unsolicited calls in 48 conversational turns and at least 44 of 48 exact effects with completed grounded playback. On the [extended panel](score_extended_spoken_intent.py), zero unwanted calls in at least 300 negatives and at least 90% exact completion on at least 120 positives. |
| [Action and recovery](score_tool_horizon.py) | At least 40 tasks per horizon and 40 induced failures. At least 75% exact end state in each horizon and 75% verified recovery. Cover every supported tool with a successful effect and an applicable failure or cancellation. |
| [Naturalness](score_naturalness_qualification.py) | At least 240 blinded pairs across 60 conversations with two independent reviewers per pair. Preference points at least 60% with the conversation-cluster 95% lower bound above 50%. At least 90% grounded responses and 90% correct callbacks and corrections. At most 2% unrequested echo. |
| [Expression](score_expression_qualification.py) | At least 80% appropriate expression per affect, 95% neutral specificity and 85% correct adjacent intensity ordering. Zero unsolicited actions on expressive negatives. Apply all registered slice counts. |
| [Capability retention](score_capability_retention.py) | In each applicable family, the paired candidate-minus-parent 95% lower bound is at least −3 percentage points. Preserve absolute gates for reasoning, tool use, audio, supported vision and video, spoken words and voice identity. |
| [Benchmark coverage](CONVERSATION_GATES.json) | Run Full-Duplex-Bench v1 and v3 and TurnBench v2. Preserve official subset scores, all 100 v3 attempts, full lineage and contamination checks. |

**Completion gate.** All applicable registered gates pass for the exact build from WO-06. Only a verified effect with a grounded spoken result earns tool completion credit. A missing review or unsupported required capability leaves the corresponding gate open.

### Live conversation and desktop qualification

On the deployed laptop, give the model short, ordinary requests covering at least two installed browsers, a file manager, an editor, and a native application such as Calculator or Settings. Freeze several variations in each family. Include launching or bringing an app forward, using the current tab or opening a new one, navigating folders, and entering text. State the desired outcome in ordinary language and let the model infer the steps using the available desktop capabilities. Set up the starting state, give the request once, and independently verify the final native window, document, or device state. Accept any authorized action sequence that achieves the requested outcome.

Review the audible replies for realistic conversation, correct speaker perspective, and disclosure of internal recognition notes, prompts, or implementation details. When something was unclear, score whether the model asked a specific, conversational question. Run follow-ups after tool calls because the model must keep the same conversational voice while acting.

Apply the registered naturalness and action gates. Keep failures by app family visible so success in one browser cannot hide failures in the other desktop tasks. Score setup and operator-driven tool checks separately from model-owned trials. Freeze held variations before making changes to the model or harness.

Include paired examples of a request to act and a question about the same application or device, with several independent speakers and phrasings. Check the action disposition on the same resident model before public speech can be finalized. A model acknowledgment can overlap a proposed native call. Verify the actual call, effect, and grounded completion separately. A speech-only promise earns zero effect credit. Evaluate spoken addresses against their exact authorized hostname, port, and path before navigation, including readbacks that split digits into separate tokens. [December 30 admission and browser diagnostics](PHOSPHOR_HANDOFF.md#december-30-desktop-and-voice-checks)

## WO-08 Verify physical playback and release

**Question.** Does the exact candidate meet the conversation target on its intended device under normal service conditions?

**Research basis.** The workstation monitor measures a virtual route. The [physical scorer](score_physical_latency.py) uses captured audio and clock bounds. The two Egg services previously reached first PCM 159.039 and 54.295 seconds after commit on the installed release. That history makes physical verification essential. [Device evidence](PHOSPHOR_HANDOFF.md) · [Deployment procedure](DUPLEX_GRAFT_SOP.md#bundle-and-deployment-procedure)

**Work**

1. Stage each candidate privately. Run 9B through both Egg services and the laptop path. Verify Prism on its intended workstation and each claimed supported device. Record actual placement, memory, capture and playback routing. Log any hardware mismatch as uncovered.
2. Use the real microphone, production turn handling, selected voice and physical speaker at the original PCM level. Capture the last voiced user sample, commit, first non-silent PCM, first audible word and last sound of an interrupted generation. Include cold starts, warm turns, echo, background speech, tool waits and cancellation.
3. Verify clean installation, upgrade, restart and rollback. Compare the exact bundle, harness, voice and runtime hashes against the qualified candidate. Keep the previous release available.

**Deliverable.** Per-device recordings and clock bounds, deployment receipts, release manifest, rollback evidence and a release decision for each model.

**Completion gate.** For each supported physical route, record at least 100 warm no-tool turns and 80 interruptions. Commit-to-audible p50 must be at most 500 ms and p95 at most 900 ms. Interruption onset to the last audible sample of the old generation must be at most 150 ms at p95. Apply the under-three-second user target from WO-06 on the physical route as well. Use the upper clock bound for a pass. A measurement interval that straddles a limit leaves that trial unresolved. Report cold and tool turns separately, with all misses and timeouts included. [Physical thresholds](CONVERSATION_GATES.json)

Publish only after both bundles pass the applicable gates on their frozen configurations. Verify immutable Hub readback, a clean install and the exact qualified npm package. Record the release and rollback revisions, update the Observatory and use the [voice presentation pipeline](../sophon-voice/presentation/README.md) for review material. If either model fails, retain the current public release and record the failing order.

## WO-09 Qualify pronunciation across ordinary words and names

Run isolated audio attribution and fitting alongside WO-07. Keep promotion gated by WO-07 conversation and autonomous desktop qualification on the same build. Include the reported pronunciation of “Firefox” as “fire X” in development examples. Freeze separate held lists of ordinary words, software names, proper names, abbreviations, and numbers in natural sentences. Preserve each word's intended reading and the intended context. The [development panel](../sophon-voice/pronunciation_context_development.json) supplements the [original boundary panel](../sophon-voice/pronunciation_context_panel.json) for attribution.

For each miss, record the model's exact final text, the text submitted to the original Sophon Talker, the resulting PCM, and physical playback. Run the full Whisper large-v3 checkpoint on the original PCM and the playback recording. Pin its revision and decoding settings, omit an initial prompt, and preserve the raw readbacks before normalizing equivalent written forms. Use VoxRN ASR as an additional readback when available. Review disagreements with two independent listeners to distinguish a wrong word, an unclear rendering, and a recognizer error. Apply corrections to the first stage that changed or mispronounced the intended word. [Whisper large-v3](https://huggingface.co/openai/whisper-large-v3) · [Pinned CTranslate2 conversion](https://huggingface.co/Systran/faster-whisper-large-v3/tree/edaa852ec7e145841d8ffdb056a99866b5f0a478)

If additional pronunciation examples are needed, use the VoxRN TTS service to find candidate synthesis models. Include Chatterbox Turbo and models that can condition on authorized reference audio. Keep the reference voice consistent when comparing readings. Audit stratified samples and all ambiguous readings with two listeners. Screen the full generated corpus with the pinned recognizer and exclude unresolved examples. Record the provider, model revision, voice, settings, intended reading, and the hashes of the reference and generated audio. Use the original Sophon Talker for candidate PCM and playback qualification.

Before distilling into Phosphor voice weights, inventory difficult readings across ordinary words, irregular spellings, rare sound sequences, homographs and stress changes, loanwords, people's and place names, software names, acronyms and initialisms, units, dates, currencies, identifiers, and arbitrary large numbers. Include alternate valid readings, neighboring words that change the reading, and realistic sentence positions and punctuation. Cover the supported languages and accents in scope. Aim for at least 25,000 distinct contextual readings and 100,000 screened utterances. Report distinct words, target readings, speakers, and sentence contexts by family. Separate held speakers, word families, and sentence templates before generating any audio. Preserve a frozen audit of sparse families and known edge cases, fill those coverage gaps before fitting, and evaluate the whole corpus and the rare families separately. Distill the screened training partition into the Talker and compare the new weights with the exact parent on the held panel before export.

Seed English phone and stress coverage from a pinned CMU Pronouncing Dictionary revision, and review context-dependent readings and names separately. Build paired written and spoken forms for numbers, units, and identifiers using the existing number evaluator and the NeMo normalization conventions. Use the existing phone audit to inspect ambiguous cases from the original Talker and keep the independent readback as the primary automatic score. Record any candidate teacher's actual reference-conditioning settings and screen its output before using it for distillation. [CMU Pronouncing Dictionary](https://github.com/cmusphinx/cmudict) · [NeMo text normalization](https://docs.nvidia.com/nemo-framework/user-guide/25.07/nemotoolkit/nlp/text_normalization/wfst/wfst_text_normalization.html) · [Chatterbox Turbo reference conditioning](https://github.com/resemble-ai/chatterbox/blob/master/src/chatterbox/tts_turbo.py) · [Number evaluator](evaluate_spoken_numbers.py) · [Talker phone audit](../sophon-voice/audit_pronunciation_phones.py)

**Completion gate.** On a frozen held panel, full Whisper large-v3 and two independent listeners each recover at least 95% of the target readings, with no tested word family below 90%. Report the recognizer and listener rates separately and preserve every miss, including names with multiple valid readings. Compare the same source text and voice to the parent and retain the natural-conversation, desktop, and latency gates on the exact candidate.
