# Duplex reference timing and causal episode receipts

## December 27 matched duplex work orders

The [work orders](DUPLEX_WORK_ORDERS.md#wo-01-freeze-the-reference-and-clock) now have a frozen 18-case input registration at `/eval/fine-tuning-suite/phosphor-prism/receipts/duplex-orders-20261227.Dvtygh`. The panel SHA-256 is `553ec41969683addc857c87ad0f0db5153466aee4de584b14ee94f8cd7c2c97a`. Four speech prompts and six paired follow-ups are development controls. Eight reserved human turns come from disjoint DataHive speaker groups. Their prefix eligibility is unreviewed. Use a new independently registered cohort for the accepted-overlap gate.

The [stock runner](run_stock_duplex_reference.py) uses the original Sophon E2E checkpoints on GPU1, 20 ms input packets, the pinned Chelsie voice, and the private speaker monitor. Its session advertises speech and text without a live tool catalog. The [native runner](run_matched_phosphor_reference.py) pins the installed parents and private controls separately. The [clock scorer](score_duplex_reference_clock.py) joins the generation, first content, commit, PCM and monitor blocks. It rejects silent playback, cancelled generations, early commitments and truncated inputs. Use the raw receipts for each arm to inspect actual tools, platform placement, profile, capture path and clock differences. Use physical recordings for the device gate.

The first 4B capture in `stock-4b` ended two human inputs on early response completion. The client sent 112 of 205 frames on one and 124 of 390 on the other. The corrected audit is `stock-4b-initial-audit-clock.json`. Keep this attempt for diagnosis. The fixed runner finishes the entire caller sequence and records the input count before ending the trial.

### Causal examples and review

The [episode builder](prepare_duplex_episodes.py) wrote `episode-v2b` with registration SHA-256 `27dbc38c9ca3bca6176a302632dbde23103642d55f3f856c7dc0849081305bb8`. The manifest contains 2,658 training and 362 validation turn-decision windows, 429 training and 79 validation complete native responses, and 336 training and 30 validation media examples. It separates response targets and tool calls from the caller waveform and available tool definitions. Complete responses supervise the full turn only. Teacher-only labels cover 540 windows. The source-hash audit found zero cross-split PCM matches and zero exact matches with the checked reserved hashes. This includes the 1,038 ICSI windows, 335 CANDOR input hashes, 120 component cases, 160 sealed dialogue cases and the matched replay registration. The broader audit of inherited speaker, template and derivative groups remains open.

The [prefix builder](prepare_duplex_prefix_review.py) created `blind-review/a` and `blind-review/b` for separate reviewers. Each contains 522 stereo clips from 174 source windows at three cuts, ending at the last complete frame before the listener response, 320 ms earlier and 960 ms earlier. Both channels match the original samples through the cutoff. Keep `private-key.jsonl` and the continuation index private during review. The packets cover 405 training and 117 calibration clips. These are 174 source windows, with zero additional reviewed labels. The ICSI speaker partition check found 1,022 training and 162 calibration floor rows, with zero fitting rows from the test meetings.

The existing [conversation intake](CONVERSATION_PILOT.md) has 1,570 offered supervised targets and 1,136 offered preference pairs. The receipt at `/eval/fine-tuning-suite/phosphor-prism/receipts/conversational-reviewed-training-intake.47zPyh/complete-packet-summary.json` records zero approvals in each population. The [intake gate](CONVERSATION_GATES.json) requires 1,000 of each. Keep the unreviewed prefixes out of fitting. The next data work requires independent decisions on early support, revision, handoff and action intent, plus coverage of the paired continuations and played assistant speech.

### Matched 4B and 32B verbal timing

Both reference runs delivered all 18 initial inputs and six scheduled follow-ups using the same replay client. The [clock scorer](score_duplex_reference_clock.py) saved `stock-paired.json` with SHA-256 `4b026cc3ef7a02bc1ca9c51e9dd0e44a029e910e670b76d61bda01772c1d86ee`. For 4B, use `stock-4b-full-input` and `stock-4b-full-input-clock.json` with clock SHA-256 `85f37303ffc85c7a298c2c8a3ca283bb89e596017a3650202b8318844490c117`.

| GPU1 A100 private speaker replay | Sophon 4B | Sophon 32B |
| --- | ---: | ---: |
| Registered cases | 18 | 18 |
| Valid timing traces | 16 | 15 |
| Under three seconds with a valid trace | 15 | 14 |
| Premature speech on held recordings | 2 | 2 |
| Missed active playback at follow-up | 0 | 1 |
| Cold first prompt to speaker | 11.064 s | 35.898 s |
| Median last voice to first response request | 103 ms | 123 ms |
| Median last voice to first text | 150 ms | 309 ms |
| Median last voice to learned commit | 554 ms | 423 ms |
| Median last voice to first published PCM | 581 ms | 634 ms |
| Median last voice to speaker monitor | 637 ms | 688 ms |
| First content by commit | 15/16 | 14/15 |
| Linked private PCM by commit | 9/16 | 1/15 |
| First content and linked private PCM by last voice | 0/16 | 0/15 |

Each median uses the valid traces for its model. The 4B human subset had a 646 ms median across six valid traces of eight. Both models responded during the same mid-turn pauses on `human-en_000013` and `human-en_000019`. The 4B cold start overlapped the runtime warm-up. The 32B cold start had failed warm-up checks and an audio cache miss. The separate clock for a pair starts at the initial caller's last voiced frame. The follow-up tests whether playback is still active at injection.

These timings establish the architecture target. The original models begin inference on short gaps and can run the turn check while preparing a response. Preserving that concurrency can reduce the wait after commit. The earlier target of ready speech by the caller's final voiced frame needs evidence from a separately registered causal cohort. Measure proposed preparation on continuing speech with grounded revisions and discard obsolete generations before public output.

### Sophon 32B architecture timing

The original 32B control completed all 18 inputs. Its clock is `stock-32b-clock.json` with SHA-256 `b0e3683333639e392e2d2f6fe00c23deaf36f80d2d8166be67d212508b3c2075`. The three warm-up checks failed at startup and the worker recovered. The first speaker onset was 35.898 s after the last voiced frame. Two human recordings had premature commits, and one follow-up missed active playback. Fourteen of 18 registrations reached the speaker within three seconds with a valid timing trace.

Among the 15 valid traces, five response requests started by the last voiced frame. Fourteen produced their first text before commit, with zero first text or linked private PCM ready by the last voiced frame. The medians from the last voiced frame were 123 ms to request start, 309 ms to first content, 423 ms to commit, 634 ms to published PCM and 688 ms to the monitor. Six of eight human recordings were valid, with a 625 ms median. The remaining timings include development controls. These measurements describe the generation path without grading the replies.

The `human-en_000029` trace links the first held PCM to the output by request ID and identical block digest. Its request started 5 ms after the last voiced frame. Content arrived at 238 ms, held PCM at 600 ms, commit at 1,944 ms and audible output at 2,192 ms. The model spent most of that interval waiting for the learned release decision while response preparation ran in parallel. This example demonstrates preparation before commit. The caller was already quiet when preparation began.


### Released Phosphor 9B

The installed 0.4.129 parent used its trained transcript bridge. The first attempt completed the 12 single recordings before an empty speaker-monitor read stopped the first pair. The corrected replay in `parent-9b-retry` completed 15 cases. A microphone reset abandoned generation 27 during `packing-with-clock`. The remaining three cases ran from a fresh session in `parent-9b-resumed`. The clock scorer joined those two sessions in `parent-9b-clock.json` with SHA-256 `f2fb44e99063d1318ded0d992a4484b087e615984eb9892c8bfc786de7e5e78d`. Each record includes its capture directory. Stock sessions restart per case. The native service retains recent dialogue within a run, so these are architecture timings for the actual service paths.

The 9B parent reached the three-second target on zero of 18 registrations. The 15 valid traces had a 9.826 s median to generated PCM and 10.275 s to the monitor. Two recordings had early commits and one had a generation failure with no PCM. All six follow-ups landed during active playback. Both acknowledgments interrupted the existing reply.

The service recorded 197 requests across the 18 registrations, including 15 before the caller's last voiced frame. Those requests did not produce audible PCM by the end of speech. The first cloud prompt in the initial attempt required eight sequential post-commit requests. The service prepared the reply 9.157 s after commit, generated PCM at 9.305 s and reached the monitor at 10.609 s from the last voiced frame. The non-streamed parent calls expose completion timing. The first-token clock remains unavailable on this path.


### Private Phosphor 9B

The private 9B control used its own model for the four-choice turn decision and the reply. It used two inference slots on the same 9B weights and the original Talker. The harness trace pin is `d60337f`. The clock at `private-9b-clock.json` has SHA-256 `cac3194b1181e36047a012fe9a0654030217295e553739e30a3bc73dc753fcd7`. The combined table `four-arm-paired.json` joins the two stock controls and the 9B parent and private arms by registered case.

Fifteen of 18 trials reached the speaker monitor within three seconds. The 17 valid traces had a median of 2.232 s from the last voiced frame to the monitor, 1.989 s to commit and 156 ms from commit to the monitor. The seven valid human traces had a median of 2.250 s. Of the 16 observable first-content timings, all 16 were before commit and zero were by the last voiced frame. Thirteen of 17 valid trials linked private PCM to the first generated speech block by identical digests. The final accepted response request started after the last voiced frame in all 17. The earlier speculative requests were separate drafts.

The first cloud prompt shows the timing path. The final request started at 165 ms, content arrived at 624 ms, private PCM at 844 ms, commit at 1,983 ms and playback at 2,174 ms. The digest confirms that the model handed the prepared block to the output stream. The 1,139 ms between prepared PCM and commit is an actionable handoff delay.

The private control still spoke prematurely on `human-en_000019`. The `human-en_000006` case reached the monitor at 14.042 s after renewed intent and speech requests. On `human-en_000020`, a progress sentence was prepared at 2.326 s, first PCM arrived at 39.924 s and the monitor registered speech at 40.159 s. A Talker WebSocket keepalive timeout appeared during this case. The trace identifies the interval for further investigation. One of the two acknowledgments interrupted the old response. Preserve all three timing misses and the acknowledgment failure.


### Released Prism 35B

The installed 35B parent used its BF16 profile with 17 expert layers on host memory. The [clock scorer](score_duplex_reference_clock.py) joined `parent-35b` and `parent-35b-resumed` in `parent-35b-clock.json` with SHA-256 `be5172342bee60ae38217142b4c2282b70985db92b48d7321ea20cf83c05d34e`. The first session lost its microphone route during `human-en_000014`. The resumed session began at that input. That case lost its route a second time and remains a miss. Both acknowledgments lost their trigger to prior-turn cancellations. The noise pair had a failed response. A separate unpaired trial reported completion with no audible speech.

The parent reached the three-second target on zero of 18 inputs. The median of the 13 valid timings was 52.445 s from last voice to the monitor. Median commit occurred at 548 ms, first public content at 52.284 s and emitted PCM at 52.383 s. The first prompt took 125.625 s, including 28.894 s for intent assessment, token-budget exhaustion and a recovery pass before speech. The clock shows substantial delay after the model had already committed. The private 35B configuration uses different expert placement and native turn decisions. Compare the two paths as complete systems.

The four diagnostic repeats in `parent-35b-retest` used the same source hashes in a new session. The restarted human recording reached the monitor at 84.801 s. Both acknowledgments reached active playback and interrupted the reply. One of those trials also lost its route. The noise follow-up reached active playback and the reply continued. These separate outcomes preserve the original denominators.


### Private Prism 35B

The private control used one 35B model for speech and turn decisions, with all expert layers resident and layers 29 through 39 using group-128 INT8. The clock at `private-35b-clock.json` has SHA-256 `72474d5f8bbc080d59f77d0548e2270d988142cdb940ced0a9d5ce6f5a4b0ff1`. It joins `private-35b` and `private-35b-resumed`. The first session lost its microphone route on the first acknowledgment and then lost the next session before the reply could finish. The second session resumed with the pause pair and completed the last four cases. The first acknowledgment remains a failed trial. The diagnostic repeat in `private-35b-ack-retry` reached the monitor at 3.271 s and delivered the follow-up during playback. The interruption stopped the initial reply, as it did for the other acknowledgment in the registered panel.

Eight of 18 reached the monitor within three seconds, including seven of the eight human recordings. The human median was 2.361 s. The 17 valid timings had a median of 3.716 s to the monitor and 1.892 s from commit to playback. The median first decoder token came at 638 ms from the last voiced frame. All 17 first tokens arrived before commit. Only two public text events came before commit. No trace linked a privately generated PCM block to the final output before the caller stopped. The first cloud response had its model reply ready at 1.191 s, commit at 1.222 s and PCM at 3.634 s. The 2.412 s from commit to PCM is the interval to isolate in the next experiment.

### Joint timing table

The six-arm table is `six-arm-paired.json` with SHA-256 `5554336e58b57770f979327ea23ebdfcfca6c5478e412dd2eda78814271d5388`. It records the 18 registered inputs for each arm. All medians below use that model's valid traces. The timing target counts every registered outcome, including cold starts, missed follow-ups, lost routes and silent or premature responses.

| Workstation control | Valid traces | Under 3 s of 18 | Last voice to monitor | Commit to monitor |
| --- | ---: | ---: | ---: | ---: |
| Sophon 4B | 16 | 15 | 637 ms | 72 ms |
| Sophon 32B | 15 | 14 | 688 ms | 272 ms |
| Phosphor 9B parent | 15 | 0 | 10,275 ms | 9,736 ms |
| Phosphor 9B private | 17 | 15 | 2,232 ms | 156 ms |
| Prism 35B parent | 13 | 0 | 52,445 ms | 51,932 ms |
| Prism 35B private | 17 | 8 | 3,716 ms | 1,892 ms |

Across the four stock and private model controls, zero valid traces established linked PCM readiness by the last voiced frame. The current implementations overlap the turn check and response preparation. The desired earlier behavior requires an ongoing input update that retains useful model state and the eventually played audio. Keep the early preparation, continuation and interruption tests tied to independently registered evidence. The installed 9B parent lacks a first-token clock for non-streaming calls. The physical route, independent prefix decisions, full training-source audit and reviewed-intake minima remain open. The stock controls are timing references only.
