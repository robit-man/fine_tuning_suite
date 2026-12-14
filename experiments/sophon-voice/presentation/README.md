# Voice evaluation presentation

The pipeline builds a portable report with registered decisions, measured counts, evidence hashes and playable paired excerpts. The live lab uses the same page assets and adds typed synthesis, duplex conversation, voice enrollment and an input queue. The first filled report uses the frozen Phosphor word-control replay.

## Build a report

Run from the Fine-Tuning Suite checkout. Choose a new output directory so each shared edition stays reproducible.

```bash
python3 experiments/sophon-voice/presentation/build_report.py \
  --manifest experiments/sophon-voice/presentation/phosphor-word-control.json \
  --input-root /eval/fine-tuning-suite/sophon-voice/receipts/expressive-controls.Ikt529 \
  --out /path/to/voice-evaluation-report
```

Open `index.html` or serve the output directory. The output includes `results.json` and the verified PCM files. The builder publishes metric fields selected by the manifest and copies only the selected audio. The private receipts, source paths, voice profiles, live session logs and full transcripts from the input receipts stay outside the output. The report carries the report-manifest digest and the sealed source digests.

Use `native_delivery_manifest.py` for the registered six-style native delivery comparison. The `preview` edition uses the first graded prompt in each style once its original and all strength-arm captures are present. The `scored` edition checks the complete paired report and adds the independent transcripts and gate decisions. Supply `--run` with the evaluation directory, `--fit` with the sealed optimizer summary, and `--root` with the receipt root. Pass the resulting manifest to `build_report.py` using the same input root. Keep the preview at the original PCM level and preserve the later scored edition even when a gate misses.

For the four-direction affect run, freeze the panel with [`qualify_native_affect.py`](../qualify_native_affect.py) `freeze --out DEVELOPMENT --hold HELD_REGISTRATION`. Use an empty `DEVELOPMENT` directory with a `human/` subdirectory under the frozen qualification receipt. Pin the panel, the development-only acquisition helper, the independent CTC helper and the execution files in `execution-plan.sha256`. Start [`run_native_affect_development.sh`](../run_native_affect_development.sh) with the development directory, selected fit directory, held registration, screened source directory and optimizer service name. If CPU scoring stops after all native renders complete and the broker releases, preserve the failed logs and rerun with `--score-only` appended. The runner verifies the pinned scores’ model assets before capture or scoring and checks that the retained renders belong to the selected fit and held registration. It waits for sealed optimizer evidence before acquiring human references and registers native capture and each CPU score on the Observatory. Reserve readers and Parquet groups stay outside the development job.

The four-direction development decision covers 204 native captures, 144 adjacent-strength comparisons, 48 exact-zero checks and 240 paired logical takes per word clock. `decision.json` retains the Whisper and CTC counts by direction and strength. Once every native render is present, use [`native_affect_preview.py`](native_affect_preview.py) with `--run`, the sealed `--fit` summary, `--hold`, the common receipt `--root` and `--out`. Build a separate listening preview from that manifest while the word clocks and acoustic scoring continue. The scored `listening-report/` includes the first registered script at all five arms, the pinned measurements and the frozen gate decisions. Verify original PCM bytes, browser playback, authenticated access and a fresh-browser Copy share link round trip for each edition. Use Egg or the training workstation for physical validation.

For independent reserve confirmation, use `qualify_native_affect.py freeze --cohort reserve` with the original held registration and a new receipt directory. Start `run_native_affect_development.sh` with the reserve receipt, unchanged fit, original held registration, screened source, the completed development service as the dependency, and `--full reserve DEVELOPMENT_RECEIPT`. The reserve acquisition validates the original development qualification seal, exact checkpoint digest and all four passing gates before opening the reserve audio. A miss or an incomplete development receipt leaves the reserve sealed. Score the same thresholds on the new donors and scripts, with the cohort identified in the score and portable report.

For matched voice transfer, use [`prepare_native_voice_transfer.py`](../prepare_native_voice_transfer.py) with the pinned default audit, two reproduced enrollments, their original corpus metadata and the frozen affect development registration. The isolated model views replace the three English acoustic-conditioning tensors and verify the original Talker assets. [`run_native_affect_transfer.sh`](../run_native_affect_transfer.sh) takes the transfer receipt, completed development directory, original fit directory and development service name. It waits for a passing development decision and reapplies the exact condition bytes, preserving the default-voice comparison. Inspect the generated report by voice and direction. It shows strength ordering, zero-strength PCM, both word clocks and the established paired CAM++ margin of −0.01. Keep the enrollment profiles and source recordings in the private receipt.

Use `contextual_shared_report.py` after the frozen shared Talker comparison seals `comparison.sha256`. Supply `--run` with the comparison directory, `--fit` with the selected fit summary, `--root` with their common receipt root and `--out` with a new directory inside that root. It checks all 182 PCM files against the native capture and independent scores, reports the scored decision and prepares a blinded worksheet covering all 91 prompts. Share `report/` with engineering reviewers and give blind listeners `reviewers/` on a separate route. Keep `organizer-key.json` in the private receipt and use `voice_parity_review.py score` with the returned ratings and the worksheet directory. Continue to use the separate registered ElevenLabs comparison for provider qualification.

Use `contextual_vowel_report.py` for training comparisons scored with `--independent-readers` after the replay and acoustic receipts seal. Supply `--replay` with the `vowel-replay` directory, `--root` with the common receipt root and `--out` with the report manifest path. Pass that manifest to `build_report.py` with the same input root. The engineering report includes every original, word-aligned and phone-aligned recording and the complete independent scores. Keep learned generation, blind listening and provider qualification on their registered routes.

Use `whisper_held_report.py` after both native word clocks seal the held checkpoint comparison. Verify `comparison-evidence.sha256`, then pass the held directory to `--run`, the capture date to `--date` and a new manifest path to `--out`. Run `build_report.py` with the same directory as the input root. The report preserves every script's original neutral audio and both paired strengths, source-screen exclusions, measured gates and automatic transcripts. Pass the verified `word-attribution.json` inside that directory to `--parakeet` for the independent diagnostic on the identical cohort. Run `score_whisper_identity.py` with the sealed comparison, source and stock-source digests, pinned voice and CPU speaker model to generate `identity.json` for `--identity`. The original recognizers still determine the registered verdict. Give blind reviewers the separate randomized worksheet.

For a new held comparison, set `--title`, `--baseline-label` and `--candidate-label` to distinguish the exact scope and checkpoint arms. Verify the same five audio tracks per admitted script through the browser and verify the authenticated report and Copy share link before sharing the archive.

Create independent scorer logs before starting both processes and their progress attachments. Show CTC and Whisper separately so a quick CTC finish cannot distort the Whisper ETA. If a scorer fails after verified GPU release, verify the sealed render registration, original waveform digests and catalogs, then rerun the incomplete CPU clocks against those same WAVs. Preserve the original failure log and the registered gate.

Attach Observatory render progress to `comparison/*/*-replay.wav` for native captures with exact replay. Each completed prompt and arm has one matched replay file. The worker also writes the original WAV, so a glob that includes both files doubles the visible progress.

For a sealed native reply comparison, run [the source attribution audit](../../phosphor-prism/audit_native_reply_attribution.py) on the paired instruction-copy audit, evaluation journal, native report and input registration. Pass its result and the unchanged qualification decision to [`native_reply_attribution_report.py`](native_reply_attribution_report.py) with both SHA-256 digests. Publish the aggregate report on the authenticated archive route. It excludes raw system instructions and response text, and covers generated reply text before synthesis.

The native `fit_shared_talker.py capture --compact-weights` profile keeps the token embedding table on the host and uses the original CUDA graph precision. Record the profile and exact broker scope in the capture receipt. Before pairing a compact candidate with archived stock from the standard profile, replay the complete registered stock panel and compare the original PCM hashes, latents, cursor traces, adapter plans and decoder batches. If any differ, give paired renders from the compact profile their own comparison and register the observed difference.

The shared native waveform scorer accepts `--cpu-workers` with `--asr-device cpu` and `CUDA_VISIBLE_DEVICES=''`. Size the pool around concurrent jobs. Each worker loads the same pinned Whisper and CAM++ models, keeps the original CPU INT8 decoding settings and measures both arms for each prompt. Summary rows stay in the frozen panel order.

The report and lab use the Observatory stylesheet from the checkout. Both have the same section spacing, collapsible panels, and interface scale controls. The **Training** page uses the Observatory renderer, with the three Phosphor curricula in the local ordering and live stages, run counters, ETAs, workflow history, and resource summaries. It polls the local Observatory through the lab's read-only endpoint. Local file paths, private feed settings, process commands, and unrelated workload details stay behind the local boundary. The lab server loads the current Observatory interface on request. Rebuild a portable report to update its saved copy of the interface.

## Instructions for evaluation authors and future agents

1. Open the Observatory before long capture, scoring and live work. Link each workflow to its curriculum and report current work, misses, retries and completion. Keep the exact evidence receipts available.
2. Copy [manifest.template.json](manifest.template.json) for each evaluation, freeze the prompts and intended comparisons before scoring, and record the measured model, speaker configuration, model and scorer versions, route, hardware and clock endpoints. State how the cohort was selected and how many items were registered, completed, scorable and excluded. This follows the reporting approach of [Model Cards for Model Reporting](https://research.google/pubs/model-cards-for-model-reporting/).
3. Resolve measurements through `sources` and JSON pointers rather than retyping them. Pin each source with SHA-256. For a fraction, fill `denominator` with the registered denominator and document excluded cases. Give each threshold its original direction and value. Put alternative scorers, component measurements and exploratory estimates in a diagnostic group. Preserve a miss even when a later diagnostic produces a different result.
4. Include the exact baseline and candidate for the same prompt at the original PCM level. Use originals with verified digests and document the selection rule. Include representative cases and failures. Provide reference text and any transcripts needed to follow the audio, including relevant non-speech cues. Identify machine transcripts as automatic. [W3C guidance on audio-only alternatives](https://www.w3.org/WAI/WCAG22/Understanding/audio-only-and-video-only-prerecorded.html)
5. Use the labeled examples for engineering review. For preference, MOS, naturalness or instruction-adherence claims, use an independently randomized, blinded study with the required cohort, rating instructions and reported uncertainty. Keep the blind key outside the reviewer directory. Phosphor's existing [blind review tool](../voice_parity_review.py) prepares and scores that registered comparison. [ITU-T P.808](https://www.itu.int/rec/T-REC-P.808-202106-P/en)
6. Use each live receipt for the path it measures. Record browser, server and hardware timing separately. A queued file is recorded-input evidence. A browser audio schedule gives browser playout timing. The physical gate requires the actual microphone, model, selected voice and speaker, with turn completion and interruption measured on that route.
7. Review the generated page and `results.json` against the sealed receipts before sharing. Open all examples in a browser, check their duration and played level, verify the evidence digests, and confirm the output contains only the exemplars and metadata intended for the audience.

## Collect blind listening ratings

Use `prepare_whisper_checkpoint_review.py` for a blinded comparison between the previous and expanded whisper fits. Supply either `--held DECISION SHA256` from the sealed fresh-panel score or both opened development decisions with `--previous DECISION SHA256 AUDIO_DIRECTORY` and `--expanded DECISION SHA256 AUDIO_DIRECTORY`. The worksheet includes every matched script at both positive strengths with original-level WAVs and independently randomized labels. Keep `--key` and `--receipt` outside `--out`. Score returned CSVs with `voice_parity_review.py score`. The local checkpoint preference study and the ElevenLabs comparison each have their own registered scope.

Use `voice_parity_review.py plan-phosphor` to freeze the exact line, direction, target span and pronunciation request for each comparison route. `capture_phosphor_directed.py` can send those requests through a named model on the local lab's queued-text route. Pass the same registration and digest, `--route`, `--model`, and the loopback `--endpoint`. The tool records each acknowledged request, the model's reply text, original-level PCM and incomplete attempts. `--wait-for-idle-slot` allows scheduled evaluations to wait for shared inference capacity. The measured route begins at queued text. Capture the separate microphone and audible playback clocks for the physical conversation gate.

Use `score_phosphor_directed.py stage` with the registration and complete Phosphor capture index pinned by SHA-256. Run the CPU CTC and Whisper auditors against the generated catalogs, then give both pinned receipts to `score`. Keep registered misses in every exact-reading denominator. Use `manifest` with the signed score, receipt root and original recording directory to prepare an engineering report. The report keeps the direction visible beside the spoken reference. Queueing the registered example through the lab sends the full directed prompt. The provider comparison and blinded listener votes have their own evidence.

For a reference direction that changes within a line, register short `reference_cues` at `opening`, `before_focus` or `after_focus` as appropriate. Bind the focus to a unique span in the original text. Place the return to ordinary delivery after a local whisper or emphasis. `capture_eleven_reference.py plan` writes the requests for Eleven v4 over HTTP and Eleven v4 Turbo over WebSocket. Verify the underlying spoken text before capture. Run `capture` with the pinned registration, route, reference voice ID and `--api-key-file` or `ELEVENLABS_API_KEY`. Keep reference voice settings and pronunciation method with the private capture receipts. [ElevenLabs audio tags](https://elevenlabs.io/docs/help-center/product/core-capabilities/text-to-speech/how-do-audio-tags-work-with-eleven-v3-and-v4) · [Dialogue WebSocket](https://elevenlabs.io/docs/api-reference/text-to-dialogue/ttd-websocket)

Run `voice_parity_review.py prepare` with the pinned registration and both complete capture indexes. Keep each `request-plan.json` beside its index. The reader checks the registered direction against the recorded request in every attempt. Use neutral stock captures for diagnostic listening. Keep the organizer key in a private directory and share only the generated reviewer directory. Reviewers open `index.html`, listen at a fixed volume and rate both criteria for each pair they can judge. The page saves drafts in the current browser when local storage is available. Reviewers select **Download ratings CSV** and return that file. The packet also includes a blank CSV for browsers with JavaScript disabled.

Run `voice_parity_review.py score` with the original packet, the pinned organizer key and one CSV per reviewer. Each new CSV carries its packet ID, so keep that column intact if entering ratings manually. The scorer rejects duplicate files and preserves unavailable takes and unrated pairs in the study denominator. Provider qualification requires a packet with both directed request bindings. Use fixture browser ratings and exploratory within-model comparisons as diagnostic evidence.

To include a reviewer packet in a portable report or the authenticated lab, add an entry to `listening_reviews` in the report manifest with `id`, `title`, `description`, `directory` and `receipt`. Use a lowercase ID with letters, digits and hyphens. Set `directory` to the generated reviewer directory and `receipt` to an object with `path` and `sha256`. The receipt JSON contains a `files` object mapping each approved relative path to its SHA-256 digest. Include `index.html`, `observatory.css`, `report.css`, `ratings.csv` and each referenced `audio/*.wav`. Include `blind-review.js` for preference and stress packets, or `point-cue-review.js` and `point-cue-review.css` for contextual cue packets. Verify the audio hashes against the organizer key before sealing the receipt. The report builder publishes those files and a link from **Blind listening reviews**. Keep the reviewer packet's key, rating returns and internal analysis outside the report root. For a remote review, share the report link with preview access and verify that the worksheet and WAVs require authentication through the tunnel.

### Mark contextual cue boundaries

Use `review_point_cue_boundaries.py prepare` with the pinned registration and proposals, and generate one worksheet per registered fold. The reviewer hears the intact recording and marks the event, its onset and offset, and any overlap with speech. Keep the proposed event, timing and reference annotation in the private organizer key. The exported CSV carries its packet ID. Use `reconcile` with that blinded packet's key and files from at least two independent reviewers to identify agreed nonoverlapping intervals. Keep browser fixture votes out of the returned ratings.

### Listen for word stress

Use `word_stress_review.py prepare` with a pinned manifest containing a `cases` array. Each entry gives `id`, `text`, `word`, `file`, `sha256`, `group` and `expected`. Set `expected` to `FIRST` or `SECOND` from the chosen reference before opening the worksheet. Record whether that reference comes from a dictionary, a generated direction, or an independent annotation. Include original 24 kHz mono PCM16 recordings with the target word in context.

`prepare` takes `--manifest`, `--manifest-sha256`, `--out` and `--key`. Keep the key outside the reviewer directory. Reviewers listen at a fixed system volume and choose the stronger syllable, even stress, or unclear speech. Have each person return their own packet-bound CSV. Run `word_stress_review.py score` with `--key`, `--key-sha256`, `--ratings` and `--out`. The result gives complete denominators by registered source group and keeps even, unclear, and unrated recordings distinct. Treat dictionary and prompt expectations as comparison labels. Human stress agreement and voice naturalness require their own listener evidence.

### Collect matched pacing readings

From the suite checkout, build a microphone worksheet from a pinned `prepare_matched_boundary_reads.py register` result.

```bash
PYTHONPATH="$PWD" python3 experiments/sophon-voice/presentation/prepare_recording_packet.py \
  --registration /path/to/registration.json --registration-sha256 "$REGISTRATION_SHA256" \
  --out /path/to/recording-packet
```

Add it to `recording_packets` in the report manifest using `id`, `title`, `description`, `directory` and the generated `receipt` path and SHA-256. Serve the generated report through the authenticated lab. Share the preview link and have readers open **Record matched readings**.

Assign each reader one code and one group. The worksheet records neutral and directed takes at the browser capture rate and exports complete pairs in a tar archive with `capture.json` and the original WAVs. Readers keep the tab open until they download. Extract returned archives into a private directory, verify the hashes in the manifest and combine records against the original registration. Use `prepare_matched_boundary_reads.py prepare` to qualify the matched corpus before measuring both word clocks. Keep browser fixture archives out of the returned readings.

### Collect graded affect readings

Use [the graded affect prompts](../graded_affect_prompts.json) with `prepare_graded_affect_reads.py register` to seal separate fitting and optimizer passages. Build the microphone worksheet from that registration with `prepare_recording_packet.py` and publish its receipt in `recording_packets`. Each passage uses the same words for neutral, subtle, clear and strong readings. Keep the microphone position and capture gain fixed. Assign each reader one code and one group.

```bash
PYTHONPATH="$PWD" python3 experiments/sophon-voice/prepare_graded_affect_reads.py stage \
  --registration /path/to/registration.json --registration-sha256 "$REGISTRATION_SHA256" \
  --archive /path/to/returned-readings.tar "$ARCHIVE_SHA256" \
  --out /path/to/staged-graded-readings
```

Repeat `--archive` for each return. Intake reads the WAVs directly from the tar, verifies every original digest, keeps complete four-take groups together and logs incomplete passages. The manifest includes model-rate audio, links to the original capture digests and the intended grades. Use both word recognizers on the matched text and obtain blind judgments of heard strength before admitting a recording as graded supervision. Keep the original returned archives in private storage and keep browser fixture recordings out of the corpus.

Run `audit_opening_breath.py align` on the staged `manifest.json` and `audit_playback_words.py` on `whisper-catalog.json`. Pass the staged manifest and both SHA-256-pinned score files to `review_graded_affect_reads.py prepare`. Each take in a listening group must match the registered words through both clocks. The review packet randomizes the presentation of the three adjacent comparisons. Keep the key private and publish only the blinded listening directory.

For the pinned public MEAD mirror, use `prepare_mead_graded_mirror.py stage` to verify the archive and grade index and exclude actors already used in the earlier MEAD screen. Run both word clocks on the staged original WAVs and pass their pinned receipts to `match`. The admission receipt retains missing grades and transcript disagreements. Use `review_mead_graded_mirror.py` on confirmed groups to blind the three adjacent comparisons. Its organizer key works with `review_graded_affect_reads.py score`. Treat the publisher's acted levels as prompts until independent listeners agree on heard intensity.

Use `review_graded_affect_reads.py score` with one `--rating REVIEWER CSV SHA256` per independent listener. An adjacent step needs at least two judgments and a majority for the higher requested grade. Ties and omissions stay in the record. Admit a group only when all three steps meet the rule. The resulting split counts measure the corpus available for training and optimizer checks.

Use `fit_ravdess_ordinal_strength.py` to compare training on observed intensity distributions with the prior fit using only supported orders. Pin the original ratings join, waveform archive, prior fit and independent endpoint manifest. The ordinal training target counts wins across the two clips' independently observed ratings, with ties counting half. Report the original 79 scored contrasts and the coverage of each held-actor and held-statement fold. Keep the MEAD endpoint results descriptive because they measure publisher directions.

For the long-reading source diagnostic, use `prepare_paced_reading_source.py` with the pinned metadata, original PCM, publisher transcripts, disjointness ledger and original Talker splitter. Choose the closest annotated quiet neutral take on the same text before running either word clock. Keep takes with other microphone conditions or mixed directions outside this diagnostic. Run both clocks on identical original PCM and pass their sealed results to `score_paced_reading_source.py`. Report the first and later junctions, every omitted word boundary and the reader and script count. This published source measures transfer of the timing procedure on one reader. The multi-reader pacing collection supplies the training and independent qualification panels. [Recording inventory](https://huggingface.co/datasets/danielrosehill/ASR-WPM-And-Background-Noise-Eval) · [Publisher transcripts](https://github.com/danielrosehill/Whisper-WPM-Background-Noise-Eval/tree/134868efa651e67549a3e073c879594808b43ee3/samples)

For an ordinary-reading timing target, use `prepare_natural_pace_panel.py register` with the original EARS transcripts, prior text manifests and the pinned Talker splitter. Assign disjoint fitting and held readers before staging any waveforms. Stage the original fitting WAVs, bind both word clocks to their hashes, and use `fit_natural_pace_targets.py` to compare the fixed gap, the learned median and causal text context. Report script-macro timing errors separately for both clocks, all gaps and later gaps. If a fit advances, pin its receipt, stage the held cohort and call the same scorer with `--fit-evidence` and its digest. Held scoring uses only the frozen parameters. A passing independent human timing screen admits a native replay with its own exact-zero, pronunciation and clone checks. [EARS dataset](https://github.com/facebookresearch/ears_dataset)

Use `audit_pacing_clock_disagreement.py` to examine the original CTC interval when Whisper reports adjacent times. It reports the longest quiet run at three clip-relative levels on 10 ms frames. Preserve the clock outputs and qualification decision. Breath and other audible material can occur within a word gap.

Use `capture_pacing_recognizer.py` on the original pacing manifests to compare an independent Parakeet transducer and a diagnostic Whisper run with voice activity detection. Pin both model files, the original word clocks and the original recording hashes. The diagnostic recognizers share the same 16 kHz PCM conversion. Pass their receipts to `compare_pacing_recognizers.py`. Report timing coverage, then compare the two Whisper settings on boundaries timed by Parakeet and both Whisper runs. Retain the original gate decisions.

### Collect held Whisper readings

Register [the 24 held prompts](../whisper_holdout_prompts.json) with `prepare_whisper_holdout_reads.py register`. Pass each earlier native fitting or opened panel with `--exclude PANEL SHA256`. Build the microphone worksheet with `prepare_recording_packet.py` and publish its receipt in `recording_packets`. The worksheet has one independent evaluation group. Assign reader codes outside fitting and preserve the same words, microphone position, and gain across neutral and whispered takes.

Pass each returned tar and digest to `prepare_whisper_holdout_reads.py stage` using `--archive TAR SHA256`. The intake preserves the captured WAVs and prepares separate model-rate copies and word inventories. Run `audit_opening_breath.py align` and `audit_playback_words.py` on the appropriate staged inventories, then run `prepare_whisper_holdout_reads.py admit` with the manifest and both pinned word results. The automatic check retains pairs with no word edits from either recognizer. Keep incomplete pairs and clock disagreements for review. Reserve the recordings for qualifying a frozen checkpoint.

Run `score_whisper_third_recognizer.py` when the original word clocks disagree on a sealed native comparison. Use the exact comparison digest and pinned independent CPU checkpoint. For a comparison between two fitted guards, pass `--compare-guards` to both the diagnostic and report. Show all waveforms and the original registered pass or miss alongside the third recognizer.

### Verify a fitted Whisper voicing guard

Register the original Talker PCM and matching native mel captures for each fitting voice. Record the voice, stock, mel and source digests, the matched fitting scripts, and the reserved voices and scripts. Run `compare_whisper_guard_features.py` with the pinned registration to compare features on fitting data. Keep each omitted voice out of both the fit and its threshold calibration. Record the retained voiced and protected unvoiced frame counts for every voice.

Use `fit_whisper_voicing_guard.py --feature normalized-band-texture` with the same banks and `--audit-voice-transfer` to reproduce the registered feature result. Pass the digest-pinned fit registration, guard and native replay registration to `verify_whisper_guard_packets.py`. Record the neutral identity and bit equality across packet boundaries at the registered strengths. This check measures the mel transform. For the original Talker waveform report, replay both guards with the same spectral fit, strengths and frozen native source, then run both original word clocks and the acoustic decision. Run the frozen independent human and listening gates before promoting weights.

Use `compare_whisper_guard_history.py` with the same fitting registration to compare 20, 40 and 80 ms of past spectral texture. Reproduce the established current-frame control counts exactly. Select a history only if it retains the weakest voice recall and unvoiced protection while reducing guard switches in active spans whose voicing labels agree. Compute the history before selecting active frames so quiet spans stay on the original mel clock. Reset the state for every utterance and verify bit equality across packet sizes before rendering.

Use `fit_whisper_guard_confidence.py` with the pinned history fit and fitting registration when testing continuous gain. Reproduce the hard history coefficients and omitted-voice counts before comparing ramps. The fitting test measures retained voiced gain, protection of unvoiced frames and gain variation in stable spans. Native ordered strengths and both word gates still require original Talker waveforms.

Use `fit_whisper_guard_relative_envelope.py` with the pinned fitting registration, exact history receipt and original spectral plan to compare utterance-relative features at 250, 500 and 1,000 ms. Report the previous guard alongside each fit and preserve the original active-frame denominator. The envelope updates only on active original mel frames. For a candidate that meets the training rule, verify packet equality and exact neutral mels before replaying the frozen default and enrolled voice panels with both word recognizers.

Use `fit_whisper_voicing_continuity.py` with the pinned fitting registration and envelope receipt to test a causal voiced/unvoiced state. The fitter learns transition probabilities from its training scripts and resets at mel-inactive frames. Reproduce the earlier envelope results with continuity disabled. Require the existing omitted-voice recall and unvoiced protection alongside fewer switches during stable intervals before proceeding to native packet verification and waveform replay.

Use `fit_whisper_fourth_voice.py` after an additional fitting voice reproduces its enrollment and the broker releases the original capture scope. Supply the original three-bank registration, envelope fit and exact fourth-voice capture registration. Keep the reserved voices out of the expanded fitting inventory. Check the new bank on the original three-bank model and retain it in the shared comparison denominator. Advance only if the four-bank fit preserves the weakest held-voice recall and protection and reduces stable-span switches.

Use `audit_whisper_voice_calibration.py` with the pinned comparison, expanded registration and envelope when a new fitting voice changes that tradeoff. Report the limiting calibration voice, the held-voice ranking and both original operating points. The legacy-voices-only threshold and the threshold matched to observed held-voice recall are diagnostics. Keep both out of deployment artifacts.

Use `fit_whisper_balanced_calibration.py` with the sealed attribution receipt and its private feature cache to compare per-voice label balancing with and without extra weight on phonation boundaries. Keep each omitted voice out of the optimizer and threshold estimates. Report both variants against the same three-bank control on the common four-voice denominator. Candidate coefficients are written only when the existing recall, unvoiced protection and switch gates pass.

Use `fit_whisper_tail_calibration.py` with the same receipt to test whether learning from the score tails helps at the fixed operating point. For each training fold, fit the initial classifier and identify the low-scoring voiced and high-scoring unvoiced tails using only that fold's training examples. Preserve each voice and label's total weight in the second fit. Record the threshold for each calibration voice and the held-voice counts. Keep the same three advancement gates and run packet verification only for a qualifying fit.

Use `audit_whisper_periodicity.py` with the sealed attribution, its exact feature cache and the expanded registration to inspect changes at the operating point. It checks every original waveform against the mel clock, reproduces both guards and groups frames by the original stock label and guard decisions. Report each group's count, waveform periodicity, level and proximity to a label or activity boundary. This diagnostic uses fitting PCM only. The original label, word and listening gates determine qualification.

Use `audit_whisper_pitch_range.py` with the waveform audit receipt when original stock-unvoiced frames have high lag correlation. Vary one end of the pitch range at a time and keep the mel centers fixed. Report recovered and lost decisions near boundaries and inside spans, and count how many recovered frequencies fall outside the original range. Confirm that high lag correlation has a local peak after detrending before treating it as evidence of periodicity. Keep the original pYIN labels and counts as the registered benchmark.

Use `fit_whisper_peak_calibration.py` with the sealed local-peak audit and the original fitting cache to test optimizer weighting by acoustic agreement. The local waveform peak changes only the weights on training examples. Preserve every frame, the total weight of each voice-script pair, the held-voice exclusions and the original threshold calibration. Show all three original gates before considering packet verification or an audio report.

Use `fit_whisper_timing_calibration.py` with the original envelope and expanded attribution to test timing-dependent thresholds. Reproduce the global-threshold control. Derive the onset phases from the original causal mel activity, then use script-grouped predictions to calibrate each phase with the same 95% recall rule in every fitting voice. The omitted voice stays outside both fit and calibration. Require all three original gates before implementing a selected timing profile in streaming replay.

Use `fit_whisper_envelope_activity.py` to test whether a past loud frame suppresses envelope updates for another fitting voice. Reproduce every original envelope feature before substituting a releasing peak or an absolute update floor. Keep the original mel clock, scored labels, grouped calibration and omitted voices. If a profile qualifies, verify that the envelope update state spans packets and resets for a new utterance. The waveform transform's separate activity gate and zero-strength identity stay part of qualification.

Use `fit_whisper_nonlinear_guard.py` to compare small nonlinear extensions of the linear frame score on the identical 344 causal inputs. Verify the original four-voice counts, calibrate the exported forward pass from grouped-script predictions and report the omitted-voice score distributions alongside all three operating gates. Serialize only a qualifying guard. Verify bit-identical playback features across packet widths and exact neutral output before running the original waveform and word gates.

Use `fit_whisper_nonlinear_guard.py --align-tail` when the training voices' 95%-recall score cutoffs are far apart. The optimizer penalizes differences between low voiced-score quantiles within its learning batches. Use original labels and fresh grouped-script predictions for the calibration itself. Compare the cutoff spread, held-voice counts and all original gates against the unpenalized 32-unit fit on the same frames.

Use `fit_whisper_nonlinear_hysteresis.py` with a sealed aligned fit to test causal entry and retention margins. Keep unscored frames in the mel stream for state updates and keep the original stock frame selection for scoring. Reproduce the aligned framewise counts before comparison. Calibrate the complete stateful decision to 95% fitting recall, check the original held-voice gates and verify packet and utterance resets before waveform replay.

Use `audit_whisper_hysteresis_errors.py` with the sealed hysteresis result to locate recall misses on the full mel clock. Check that short runs, onsets, offsets and interiors account for every voiced frame. The held-label oracle shows the best protection attainable at the required recall for a fixed set of scores. Keep its thresholds diagnostic and use the registered fitting-only rule for candidate calibration.

Use `fit_whisper_nonlinear_hysteresis.py --trend` with a pinned recall audit to compare recent score changes inside active spans. Fit and calibrate on grouped-script predictions and exclude the test voice. Use the audit only to verify the earlier mild hysteresis control. The comparison must preserve the original fitting recall rule, held-voice protection and switch criteria.

Use `--trend history` to compare a current score against the mean of the preceding 40 or 60 ms within the same active span. Verify that splitting packets keeps the same history and that a silence boundary clears it. Use the same mild hysteresis, calibration, and held-voice gates as the adjacent-frame comparison.

Use `--trend adjacent --onset-supervision` to train the shared nonlinear representation to recognize unvoiced frames, voiced onsets, and established voicing. Derive the onset targets from continuous pinned stock speech while respecting recording and activity boundaries. Fit the auxiliary head with the same training-only scripts. Score the ordinary exported binary voicing head, recalibrate the causal guard and report the original held-voice gates.

Use `--trend history --onset-supervision` with `--onset-reference` and its receipt digest to compare both registered histories on the same onset-supervised network. Reproduce the adjacent-frame control for every omitted voice before testing the two histories, then use the original fitting-only recall rule for both cutoffs.

For a qualifying nonlinear guard, pin its exported score, history and hysteresis alongside the original causal relative-envelope settings. Run `verify_whisper_guard_packets.py` against the registered linear guard using all original fitting mel banks. Record exact neutral identity and equality at each packet width. Run the original Talker on the registered strength and word panels after packet verification, then follow with independent listening and device qualification.

When errors concentrate in the first three words, audit pronunciation support in that region on the original training recordings before running a new fit. Use `fit_whisper_phone_objective.py --opening-lexical` with the registered original packet clock and dual-clock lexical plan. The opening phone loss is an additional objective at each strength. Keep the original phonetic, full-utterance lexical and correction-norm gates. For a bounded direction screen, pin its direction plan before synthesis and preserve the exact neutral waveform check. Use the waveform qualification audio only for evaluation.

For an opening-specific spectral fit, add `opening_fade_frames` and the pinned `timing_evidence` path and digest to the direction plan. Measure candidate fade durations from the first active frame of the original training mels against both archived word clocks. On a qualifying fit, `render_native_whisper_packets.py` loads the fitted opening weights and fades into the parent spectrum on the original mel clock. Verify exact neutral output, packet equality, and exact return to the parent mels after the fade. Render the parent and candidate with the same guard on the sealed transcripts for each originally pinned voice. Use the existing paired fit scorer and report each voice's ordered strength, word edits on both clocks, original-level examples and separate listener results.

Use `extend_whisper_opening_grid.py measure` to add original native training recordings without repeating an unchanged direction grid. Pin the original grid, fitting plan, supplemental source and the two native word receipts. Capture each supplemental script on previously registered fitting voices, retain the actual HiFT window boundaries, and verify exact PCM before measuring the same directions and strengths. Run `combine` with the digest-pinned score receipts for every supplemental voice. The four script folds keep both recordings of a repeated text together. Include the original and supplemental counts, all six held-fold objectives and the norm bound. Bind the new checkpoint to the separate qualification only after the combined fit passes.

For an opening contrast fit, pin the prior combined result and a `contrast_plan` with the signed shape and motion directions, their radius and the original fade duration. Include the `original` bank and score every registered bank again through the scheduled Talker packets. Verify exact neutral PCM, equality across packet widths and exact return to the guarded parent after the fade. Report all six objectives and the correction norm before opening the independent replay panel.

Register a prospective native replay cohort before the fit result is available. Exclude normalized scripts and PCM already used in fitting and earlier panels, including earlier preregistered takes. Run the original human word clocks and admission on every staged pair. When reusing held readers, describe the result as new-script transfer on those readers and retain separate reader and enrollment evidence.

Use `probe_whisper_joint_opening_direction.py` on a sealed signed grid to check whether multiple spectral axes can jointly reduce the training losses within the existing radius. Compare the estimated held-fold changes and prediction errors on rendered paired directions. Treat the result as a local diagnostic and run the original packet scorer on any direction proposed for qualification.

For a multi-bank Talker replay, set `TALKER_REPLAY_READY_RELATIVE_PATH` to the first renderer's actual readiness file, such as `default/balanced-guard/ready.json`. The renderer writes this file after loading the model on its reserved device. Use the broker-confirmed release as the handoff to CPU scoring.

Bind the acoustic scorer to the original baseline decision whose rows identify the stock, expanded half and expanded unit waveforms. Check the per-waveform digests when reusing acoustic measurements. Use `observe_whisper_comparison.py --fresh-only` for exact-input word reuse runs. It reads each bank's fresh manifest and reports parallel CTC and Whisper work within each voice and sequential time across voices.

Use `check_whisper_training_vocoder.py` on the registered fitting records to measure whole-utterance CPU HiFT against original scheduled neutral audio. Report per-voice voicing differences and the number of cases with ordered strengths. Keep this component result separate from the scheduled Talker waveform and lexical qualification.

When a native replay preserves its original control WAVs, use `reuse_native_word_clocks.py prepare` with the sealed prior decision to stage the new inputs. Decode both new catalogs with the same pinned models and settings, then run `reuse_native_word_clocks.py merge` with the reuse plan digest before scoring the full catalogs. The merge preserves which inputs were decoded in each run. The report shows the reused counts alongside full coverage. Run `observe_whisper_comparison.py --fresh-only` with the new recording count and the separate `--reference-takes` count from the timing receipts.

For a supervised word-clock forecast, launch `observe_whisper_comparison.py` with the repository as its working directory and on `PYTHONPATH`. Bind it to the scoring service. The two recognizers for one voice run concurrently and the voice banks run in sequence. Keep live throughput and the historical estimate for the next bank visible separately.

## Run the live lab

Use the broker for the original Talker. The isolated lab worker verifies the pinned speech audit, runs the original Talker and acknowledges enrolled voice IDs. Private prompt profiles are read from the live state directory. Use the existing `docker gpu discover` and `training_suite.observatory fit` workflow to select and inspect the GPU lease before running the following command. `$FIT_UUID` and `$FIT_MIB` are the broker's selected values.

```bash
install -d -m 700 "$LAB_STATE/profiles"
PYTHONPATH="$PWD:$NATIVE_RUNTIME" docker gpu run \
  --gpu "$FIT_UUID" --owner phosphor-voice-evaluation-talker --vram-mib "$FIT_MIB" \
  --justification 'Original Talker and private speaker prompts for evaluation' \
  --expected-duration 7200 --ready-timeout 180 \
  --ready-command 'curl -fsS http://127.0.0.1:20871/health' -- \
  "$NATIVE_PYTHON" experiments/sophon-voice/presentation/clone_worker.py \
  --upstream "$SOPHON_SOURCE" --model "$SOPHON_MODEL" \
  --audit "$SPEECH_AUDIT" --audit-sha256 "$SPEECH_AUDIT_SHA256" \
  --profiles "$LAB_STATE/profiles" --port 20871 --gpu "$FIT_UUID" --memory-mib "$FIT_MIB"
```

Use a local Python environment with `aiohttp`, `numpy`, `onnxruntime`, `faster-whisper` and the Suite speech client dependencies. The lab runs the tool-free **Whisper → Ollama → original Sophon Talker** route. Choose the local model explicitly. The enrollment interpreter needs the native tokenizer, CAM++ and decoder-prompt dependencies. The clone worker and lab point at the same private state directory. Record the approved frontend checkpoint digests with the evaluation run.

```bash
PYTHONPATH=. CUDA_VISIBLE_DEVICES='' "$LAB_PYTHON" \
  experiments/sophon-voice/presentation/serve_lab.py \
  --report "$REPORT_DIR" --state "$LAB_STATE" --port 20870 \
  --talker ws://127.0.0.1:20871/tts --ollama http://127.0.0.1:11434 \
  --model "$OLLAMA_MODEL" --asr "$WHISPER_SNAPSHOT" --vad "$SILERO_ONNX" \
  --upstream "$SOPHON_SOURCE" --speech-model "$SOPHON_MODEL" \
  --frontend "$VOICE_FRONTEND" --enroll-python "$NATIVE_PYTHON"
```

Open `http://127.0.0.1:20870/lab.html`. Generate a stock take, then optionally enroll 6–24 seconds of mono PCM16 WAV at 16–48 kHz. The API removes the uploaded reference after enrollment, retains the derived profile in private state and scopes selection to the browser session. Use recordings cleared for cloning. In Conversation, connect and start the microphone, or queue a typed model turn or an audio recording. Open an example from the report to queue its reference text or its first published take. The receipt links registered injections to the example ID. The mic uses continuous input with speech-triggered interruption. The queue accepts a single recorded input of up to 25 seconds per entry. Export the latest audio and timing receipt from the page. A voice profile name identifies the selected conditioning. A verified clone evaluation requires separate speaker fidelity results.

**Microphone input** selects the device for conversation and reference recording. Browsers may require microphone permission before revealing device names. Start and then stop the microphone to refresh the list after granting access, then select the intended input and start again. Use the capture settings in the downloaded receipt to check sample rate, channel count and audio processing. Verify the actual physical route independently for release qualification.

The browser and lab record timing and input provenance. Server traces omit original user speech content. The browser's downloaded event receipt includes displayed text. Review exported receipts and audio before sharing them.

The conversation model receives the original Talker's point and span cue syntax in its speech prompt. Save `reply_prompt_sha256` and `speech_cues` from `/api/status` with live captures. Confirm the reply uses the native cue around the intended words and verify the original audio separately. For a cue interface change, submit the same registered directions to both versions without tag-syntax hints in the recorded requests.

Browser receipts include `playback.first_scheduled`, `playback.underrun`, `playback.cancelled` and `playback.drained`. The server's `response.done` marks the end of transmission. The browser marks the reply complete after its scheduled audio buffers end. Compare events within their own clock domains. The browser clock covers receiver scheduling and drain. Physical microphone and speaker timing requires a separate measurement. Live lab pages load the current lab HTML, script and microphone worklet together. Portable reports retain their bundled versions.

The lab shows when a committed turn is waiting for the model and when text starts arriving. With the current server, `response.model_timing` records wall time from the model request to headers, first text and the final stream frame. It includes the Ollama duration fields in milliseconds and token counts when available. `broker_queue_ms` records the admission wait when the broker returns that measurement. Keep pre-header timeouts in the attempt denominator and report broker timing only when the response supplies it. Record the model, request shape and runner occupancy alongside comparisons. [Ollama usage metrics](https://docs.ollama.com/api/usage)

Use `--progressive-speech` for controlled comparison on a separate lab instance. It starts eligible complete public sentences with the original stock Talker while the model finishes the turn. The selected speaker is bound to the whole reply. Requests with learned segment pacing use finalized synthesis to retain the worker's boundary controls. The default live route synthesizes finalized replies. In the controlled test the early sentence shortened first-PCM time, and one full reply had additional words and a longer tail. Keep that miss in the evaluation and use a separate microphone-to-speaker run for physical latency.

In **Direct generation**, open **Pronunciation** to supply a word or phrase and how the Talker should say it. If the phrase repeats, select its occurrence from the start of the utterance. The original text stays in the editor and the supplied spelling goes to the Talker for that occurrence. The lab's `POST /api/speech` and the English `/synthesize` and `/synthesize/stream` routes accept `pronunciations`, a list of objects with `text`, `spoken_as` and optional one-based `occurrence`. For an evaluation, freeze the written prompt and requested pronunciation, then compare stock and directed audio. Use listener judgments for the target sounds and automatic transcripts for the surrounding words.

### Prerecorded caller fixtures

Use `audit_segment_gateway.py import-caller` to screen a new recording of a frozen request. Pin the original `--plan` and the `--recordings` JSON with their SHA-256 digests. The recordings manifest supplies one `caller_voice` identifier and a `recordings` object keyed by existing request IDs. Each entry supplies the adjacent WAV `file` and its `sha256`. Record every turn in a paired scene with the same caller. Use mono PCM16 WAV at 16–48 kHz, up to 25 seconds per request.

Run the same lexical `screen` command with the import's `input-plan.json` and `manifest.json`. The import retains the original WAVs and writes the 16 kHz PCM used by the gateway. Include only exact, hash-matched records in the final full-panel manifest. Keep rejected takes and their transcripts. A file replay qualifies the recorded-input path. The live microphone and speaker gate uses a separate run.

### Clone identity comparisons

Register the enrollment clip and at least two separate reference readings per speaker. For read-speech corpora, use different chapters for enrollment and comparison. Generate the same texts and cue settings through the live enrollment and speech endpoints for every clone and the default voice.

Score captured PCM with a speaker encoder independent of enrollment and verify that it separates the human references. Report target similarity, the margin over the nearest other registered speaker, and the count attributed to the intended reader. Keep each registered take in the denominator. Score the exact words separately and say when default-voice controls are reused. Reserve likeness and cue naturalness claims for independent listening.

For the learned boundary controller, add `--segment-pacing-fit MODEL_JSON` and `--segment-pacing-fit-sha256 DIGEST` to the Talker command. Add `--segment-pacing` to the corresponding lab command. Select a style and strength in **Voice** before direct generation or queuing a turn. Each queued turn keeps the speaker and pacing settings selected when it entered the queue. Strength zero uses the stock boundary duration. The paced worker gives each native step a render opportunity by default and honors an explicit `S220_RENDER_EVERY` override. The one-step setting preserved both sentences at all four pacing strengths in the counterbalanced repeatability check.

## Share through Cloudflare Tunnel

For a static preview, serve the generated report directory on its own loopback port. This exposes only the curated report files.

```bash
python3 -m http.server 20872 --bind 127.0.0.1 --directory "$REPORT_DIR"
```

In another terminal, create a temporary preview tunnel for material cleared for link sharing. Use the URL printed by `cloudflared` and keep both commands running while colleagues need the report. Anyone who has a public Quick Tunnel URL can open it. For email-restricted previews, use `cloudflared` 2026.9.2 or later with `--allowed-mail`, or use a named tunnel with Access. [Cloudflare Quick Tunnels](https://developers.cloudflare.com/tunnel/get-started/quick-tunnels/)

```bash
cloudflared tunnel --url http://127.0.0.1:20872
```

For the **live lab**, use a named tunnel protected by Cloudflare Access:

1. Create a self-hosted Access application for a hostname such as `voice-eval.example.com`, and allow the intended colleagues or identity group. Apply the policy to the entire host so the report, `/api`, and WebSocket upgrades use the same policy. [Self-hosted applications and access policies](https://developers.cloudflare.com/cloudflare-one/access-controls/applications/http-apps/self-hosted-public-app/)
2. Create a Cloudflare Tunnel in the Cloudflare dashboard and run its generated `cloudflared` connector command on the evaluation host. Use its private token for that host and keep it out of the report, command logs and shared instructions. Add a published application route from `voice-eval.example.com` to `http://127.0.0.1:20870`. Enable **Protect with Access** on the route and choose the Access application from step 1. [Cloudflare Tunnel setup](https://developers.cloudflare.com/tunnel/get-started/) · [Protect with Access](https://developers.cloudflare.com/cloudflare-one/access-controls/applications/http-apps/self-hosted-public-app/)
3. Launch the lab with `--share-origin https://voice-eval.example.com` in addition to the local command. The HTTP origin and WebSocket handshake must use that exact HTTPS hostname. Forward port 20870 only. Keep the Ollama, Talker, Observatory and private state directories on their existing local boundaries.
4. From a separate browser profile, verify that an unauthenticated visitor receives the Access login. Sign in as an allowed user and verify the report, a sample WAV, microphone permission, a short model turn and playback. Share the lab URL after those checks. Stop the published route or connector when the evaluation window closes.

For a preview with a shared access key, start an independent Quick Tunnel to a loopback lab instance. This works without configuring a Cloudflare Access application. The key has no expiry. Reuse the same private key file when restarting the lab. A visitor starting a new browser session can use the same copied link to sign in again. Keep the connector and lab running while colleagues need the link. Quick Tunnel addresses belong to the running connector. Use a named tunnel when a stable address must survive connector restarts. [Cloudflare Quick Tunnels](https://developers.cloudflare.com/tunnel/get-started/quick-tunnels/)

```bash
test -f "$LAB_STATE/preview-key" || (
  umask 077
  set -o noclobber
  python3 -c 'import secrets; print(secrets.token_urlsafe(32))' > "$LAB_STATE/preview-key"
)
cloudflared tunnel --url http://127.0.0.1:20875
```

Start the lab using the earlier launch command with port `20875`, the printed HTTPS URL as `--share-origin`, and `--share-key-file "$LAB_STATE/preview-key"`. Open `/preview` to enter the key. Use **Copy share link** to copy the current page on the public origin, including a selected example, Training run or section anchor. The key stays in the fragment until the browser submits the preview form and opens the destination. The button is available to authenticated preview visitors and on a loopback server configured with the same preview flags. Verify in a fresh browser that both the lab and Training require authorization, then verify audio, a WebSocket turn, and a live training update after signing in. Keep the key and complete preview link out of public logs and the report.

The served Training page uses the current Observatory interface and polls its live state for the Phosphor curricula. It opens on the newest run and includes the same run arrows, stage status and countdowns, active work, workflow history, and accelerator claims. Future runs and stage updates reported to the Observatory appear without rebuilding the evaluation report. Shared logs redact credentials and local paths.

To keep a scored listening edition available at the same authenticated lab, publish the generated report directory under `reports/<report-id>/` within the served report root. Use a lowercase ID containing letters, numbers and hyphens. Verify the report and WAV digests, and copy only the generated report files. The archived `index.html` and `lab.html` support **Copy share link**, and `training.html` uses the live Observatory. Verify the preview sign-in and confirm that WAV and JSON assets require authentication before sharing.
