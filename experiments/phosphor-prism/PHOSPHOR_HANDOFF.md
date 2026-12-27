# Phosphor and Phosphor-Prism handoff

**December 27, 2026. Both model releases remain on hold.** Phosphor Harness 0.4.129 was published from `aa75e1d` with suite pin `f5f28d5`. Both Egg voice services completed a turn and their timers confirmed the current release. At the 13:43 PST check, both services were listening with zero failed turns and zero restarts since the update. First non-silent PCM arrived 159.039 and 54.295 seconds after commit. These are device service timings. The first Egg used 22 GPU layers with an 8,192-token context and nearly full swap. Its optional Neural Commits checkout still needs access to the private repository. The second used full GPU placement with a 4,096-token context.

**The frozen PCA128 semantic head failed independent qualification.** The [scorer](qualify_original_semantic_floor.py) ran 1,038 ICSI windows and 335 CANDOR clips. At 200 ms it released 35 of 269 handoffs, zero of 269 pauses and zero of 500 backchannels. It committed early in 21 of 277 CANDOR pauses. All 119 clean turns committed, seven early. The other 112 had median and p95 delays of 1.950 and 2.124 seconds. Preserve the frozen results in `/eval/fine-tuning-suite/phosphor-prism/receipts/semantic-independent-20261227.0kKNx7`. Use training and calibration partitions for further fitting.

The private replays use the [original 4B question](../../training_suite/sophon_original_turn.py), the 20 ms adaptive energy clock, a private draft after a 50 ms pause and at least 300 ms of speech, and the original release thresholds. The six checks use probabilities of 0.95, 0.85, 0.70, 0.50, 0.35 and 0.25 at 200, 350, 500, 800, 1,300 and 2,000 ms. New speech invalidates the draft. The model can prepare speech before commit, with public PCM and tools fenced by the accepted generation. Both clients retain delivered reply context. The original Sophon Talker uses the pinned conditioning voice. Apply the [duplex grafting SOP](DUPLEX_GRAFT_SOP.md) before promoting either bundle.

## December 27 single-model duplex work

Each model now answers the original four-choice turn question and generates speech and native tools on its own backplane. Phosphor uses two inference slots on the same 9B weights. Prism sends the existing input span over the authenticated acoustic socket to the resident 35B trunk, using a separate request cache. A resumed utterance invalidates the stale decision. The reference model supplies archived teacher probabilities for training. The harness and both speaker replays have removed the option to load a second model for turn assessment. The voice worker remains the original Sophon Talker.

The [9B training](../../training_suite/training/audio_bridge_training.py) used the screened live-prompt manifest and frozen native weights with 6,886,656 acoustic projector parameters. Update 90 of 120 had the lowest grouped validation ratio of 0.81747. Prefix caching failed the numerical check, so the trainer used full forwards. The [speaker replay](replay_streaming_overlap.py) used one A100 on GPU1 and a private microphone and speaker monitor. The last voiced input to first non-silent speaker PCM took 2.415, 2.039, 2.253 and 2.305 seconds for the cloud, device, kernel and packing recordings. All four completed playback without refills or premature tool dispatch. Private PCM arrived 0.510 to 0.797 seconds before commit. The accepted drafts all began after the final voiced frame. The model skipped the requested device inspection and answered a kernel question with a CPU explanation. These failures block release.

The original 4B reference on these recordings had a median time of 0.681 seconds. The 9B median was 2.279 seconds. The device inspection also failed on the reference. These measurements describe paced recordings through the workstation voice loop. The Egg devices require separate physical qualification.

The 9B projector and its replay are in `/eval/fine-tuning-suite/phosphor-prism/receipts/native-9b-duplex-20261227.DVNcCc` and `/eval/fine-tuning-suite/phosphor-prism/receipts/native-9b-speaker-20261227.yULwJ0`. The projector SHA-256 is `8f9f48787e777265aa2b5a7ccdd4debd01613a8f3517da1a1bce9630ec0dc568`. The combined attention fit at `/eval/fine-tuning-suite/phosphor-prism/receipts/native-9b-attention-20261227.vfyCC4` uses the last four full-attention output projections with rank 16. Its GGUF exporter excludes linear attention because the native converter cannot reshape those low-rank tensors. The [independent floor scorer](qualify_native_turn_clock.py) uses 1,038 frozen ICSI windows and 335 CANDOR clips. It uses the original schedule and measures the actual decision cost on the native capture clock.

The first two [Prism fits](fit_prism_native_duplex.py) ended at host memory pressure. The resident BF16 retry completed 90 initial validation cases in 77.87 seconds before it stalled on the first backward pass. The next run maps all 128 original PLE shards from their pinned source and checks boundary rows against the loaded model. The paired transcript check verified matching assistant labels for 498 native training and validation turns. Retain both stopped jobs at `/eval/fine-tuning-suite/phosphor-prism/receipts/native-prism-duplex-20261227.KCtmK6` and `/eval/fine-tuning-suite/phosphor-prism/receipts/native-prism-resident-20261227.neXYav`.

The follow-up 9B joint candidate selected update 120. The grouped loss ratio improved to 0.988786 while the unweighted mean rose from 0.487325 to 0.494213. The selected 524,288 attention parameters share the inference graph with the 6,886,656 projector parameters. The paired GGUF digests are `2afed371315e966349294605a885bd4bbfb107414d4859cb7e1a5cd20de872a5` for the attention adapter and `b9a5cdcea2bb381281d3f61efc47ee682d5f095ee0edbb09985b46dc3a10ed39` for the projector.

The [held component evaluation](score_duplex_response_alignment.py) at `/eval/fine-tuning-suite/phosphor-prism/receipts/native-9b-joint-held-20261227.hDS33g` produced 119 valid outputs for 120 registrations. It identified the correct turn type on 67 of 88 spoken turns, including 2 of 5 tasks. One first call matched exactly, two matched the tool name and 13 of 40 readings matched verbatim. Media recognition averaged 10.08% word error across 24 speech clips and rejected 8 of 8 non-speech clips. The component test ran without speaker output or tool execution. Keep the candidate private.

On the full 9B speaker path, the joint candidate missed the three-second target twice. The four last-voiced-input to speaker times were 8.520, 2.410, 2.245 and 3.023 seconds. The median rose to 2.716 seconds. The first turn called tool discovery for a general knowledge question. The device and kernel turns repeated the earlier content errors. All four streams finished with matching submitted and received byte counts, zero refills and zero precommit calls. The accepted generations started after the final voiced frames. Preserve the [native replay](replay_streaming_overlap.py) receipts in `/eval/fine-tuning-suite/phosphor-prism/receipts/native-9b-joint-speaker-20261227.UsR0bS`.

## December 27 native response measurements

For each replay, the four recordings ask for a cloud explanation, a processor count, a one-sentence kernel explanation and a single kind comment about painted boxes. The clock runs from the last voiced frame to the first non-silent PCM on the isolated speaker monitor. The physical microphone and speaker path still needs qualification.

On the four recorded A100 inputs, the warmed direct Phosphor path reached first non-silent speaker PCM in 1.245, 1.709, 1.778 and 1.620 seconds from the last voiced frame. It declined the device inspection, gave an incorrect technical answer and missed the conversational request. The evidence path verified 48 processors but took 7.698 seconds for that turn. The stock Sophon reference median was 0.681 seconds. The early requests that overlapped incoming voiced frames belonged to cancelled drafts.

Receipts for the direct and evidence runs are in `/eval/fine-tuning-suite/phosphor-prism/receipts/duplex-warm-direct-20261227.dKWXWD` and `/eval/fine-tuning-suite/phosphor-prism/receipts/duplex-native-parity-20261227.MLNNzz`. The later grounded and schema recovery runs are in `/eval/fine-tuning-suite/phosphor-prism/receipts/duplex-warm-grounded-20261227.NARTj8` and `/eval/fine-tuning-suite/phosphor-prism/receipts/duplex-native-recovery-20261227.zj7u8p`. The first had a rejected tool proposal and the second lost the third monitor clock on shutdown. Keep these misses in the record.

The full native [Prism replay](replay_prism_native_overlap.py) used suite `0682f27` and [harness a619da0](https://github.com/robit-man/phosphor-harness/tree/a619da09a07b6a61ca1ab8a63a506faff69faa86) with 32 host expert layers. All four turns drained. First speaker PCM took 29.291, 81.590, 37.299 and 19.996 seconds after the last voiced frame. The exact conversation prefix reused 5,504 tokens, including after the tool round. The tool follow-up reused 5,248 tokens and took 30.660 seconds to first token. The shell result matched 48 logical processors. The cloud explanation was inaccurate, and the kernel and painted-box responses missed their questions. The accepted decodes all started after the last voiced frame. See `/eval/fine-tuning-suite/phosphor-prism/receipts/prism-native-4b-20261227.qhzkem`.

The two-slot [Phosphor replay](replay_streaming_overlap.py) used suite `0374ab2` and [harness de04d7b](https://github.com/robit-man/phosphor-harness/tree/de04d7ba43041d2343ecc7e878362d3ab899e3e4). It reached first speaker PCM in 3.417, 5.563, 4.317 and 13.445 seconds after the last voiced frame. All four turns submitted every PCM byte with zero refills and zero precommit tool calls. The model recovered the device inspection with an actual shell call. The final request fell back to eight more model calls and gave two sentences for a one-comment request. See `/eval/fine-tuning-suite/phosphor-prism/receipts/duplex-parallel-admission-20261227.T1CL4w`.

The second two-slot run used suite `0ce7f3d` and [harness bb3b363](https://github.com/robit-man/phosphor-harness/tree/bb3b3631d316d3057a7bc5d6b34bf6ad98cf3a63). It warmed the fixed tool menu ahead of the conversation and queued recognition on one worker. Admission on the first turn reused 1,536 tokens and took 0.802 seconds. All four replies played with no refills. First speaker PCM took 2.542, 4.581, 4.378 and 4.482 seconds from the last voiced frame. The model declined the device inspection, described the CPU instead of the kernel and asked two questions instead of giving a kind comment. See `/eval/fine-tuning-suite/phosphor-prism/receipts/duplex-warm-parallel-20261227.Hw5aEi`.

The grounded follow-up uses suite `1e0e44c` and [harness af02316](https://github.com/robit-man/phosphor-harness/tree/af0231647a8504f351ee609c696c28c4dc02bfee). It combines the independent words and acoustic input with the native tool menu. A decision with conflicting speech is held for review. All four replies completed, with zero refills and no precommit tool dispatch. First speaker PCM took 3.581, 12.708, 2.978 and 7.014 seconds from the last voiced frame. The first shell proposal used an invalid intent. The model corrected it and verified the 48 processors with a shell call. The kernel answer and the comment about the painted boxes addressed their questions. Both model requests started after commit on all four turns. See `/eval/fine-tuning-suite/phosphor-prism/receipts/duplex-grounded-parallel-20261227.qDJDaE`.

The best direct timing came with capability failures. The grounded paths retained the requested content with slower tool turns. The frozen semantic head exceeded the 2.5% premature release limit. For a future candidate, retain the original floor and evaluate a continuously updated acoustic context so the accepted response can reuse work done during speech. Preserve native tool validation and measure the accepted generation's actual overlap. Repeat the capability and physical microphone-to-speaker checks before publishing either model.

## December 27 response training preflight

Stock Sophon's 0.447-second device response asked the caller to speak up. The reference measures time to speech. The control lacked a live device tool portal. For Phosphor, report first meaningful speech and verified task completion independently.

The V6 projector used 150 native task examples with empty spoken text, two distinct menus and zero shell calls. The earlier text-only calibration matched 2 of 15 first calls. Audio matched 1 of 15 on the same requests. That control shows a tool generation problem even when the words are supplied. Use the original acoustic floor independently from response fitting.

The [trainer](../../training_suite/training/audio_bridge_training.py) and [component scorer](score_duplex_response_alignment.py) now support `--native-live-prompt` for the exact [live system instructions](../../training_suite/sophon_speculative_response.py). This option preserves the original comparison by default. The live system prompt still needs representative conversation history and active tool menus in the training examples. Compare the paired text and audio paths on calibration data before changing the acoustic projector or the language model.

The CPU check verified 596 native turns on the pinned Ornith tokenizer. The screened manifest at `/eval/fine-tuning-suite/phosphor-prism/receipts/overlap-qualification-20261222/response-alignment/native-turn/task-acknowledgement-collection-screened/final-screen/manifest.jsonl` changes only 48 training responses. All 48 acknowledgments precede the verified calls in the assistant targets. All held rows and action arguments match the original manifest. The receipt is at `/eval/fine-tuning-suite/phosphor-prism/receipts/live-native-prompt-20261227.oWqD1q/tokenizer/summary.json`. This check covered tokenization and supervision. A new fit and a deployment test are still required.

## Start here

From `/work/fine_tuning_suite`, follow [AGENTS.md](../../AGENTS.md) and [training suite instructions](../../training_suite/AGENTS.md). The first two commands launch and check the observatory. The remaining commands inspect the current repository, services, broker and peer requests.

```bash
python3 -m training_suite.observatory launch
python3 -m training_suite.observatory status
git status -sb
systemctl --user show phosphor-voice.service phosphor-prism-backend.service -p Id -p ActiveState -p SubState -p Result
docker gpu discover
tail -n 20 /work/chat/gpu-use.md
```

At the December 25 handoff the tray and Prism portal were active on this workstation. The voice service and Prism backend had stopped successfully. There was no Phosphor GPU lease, active fit or evaluation. The observatory shows the V6 fit as done and qualification as failed under `phosphor-harness-capabilities`. Older listening reviews are waiting for people. The 35-minute Egg plan belongs to a separate stage. There is no measured convergence ETA.

For new work, add a distinct stage and link the actual workers and receipts in the observatory. Preserve the failed V6 records. Use GPU1 only for Phosphor voice work. Check broker warnings and leases, post the proposed budget and release time to the GPU chat, and size the request with `python3 -m training_suite.observatory fit --want 11000 --floor 11000 --gpus 1 --shell` for the original 4B collection profile. Recheck the budget for other workloads. Reserve the exact UUID with an owner, report readiness and release, and let peers use GPU0 and GPU2. The old scripts contain historical allocations and output paths.

## December 25 evidence

- **Public baseline.** The installed Phosphor projector matched [Phosphor 855bddee](https://huggingface.co/cudabenchmarktest/Phosphor/tree/855bddee8638207b4e7805592d2f6742f54a8790). [Phosphor-Prism cb9f26d6](https://huggingface.co/cudabenchmarktest/Phosphor-Prism/tree/cb9f26d60cfe78211d2ca7c6b467f52a2d50c781) was the public Prism revision. Recheck the Hub and installed digests before comparing or publishing. The installed harness was npm 0.4.126, source `30b1192`, suite pin `9662225`.
- **V6 Phosphor.** The acoustic projector fit finished 120/120 updates on December 22. Step 120 won calibration. On the sealed 120-case component panel, media word error fell from 15.39% to 10.53% and exact readings rose from 1/40 to 15/40. Correct reply routes fell from 82/83 to 77/83. Only 2/5 tasks routed correctly and 0/5 first calls matched exactly. Step 30 also failed retention. V5 step 180 had better task routing but missed conversational and timing gates.
- **Turn timing.** V6 committed during 4/277 annotated pauses on CANDOR, inside the 2.5% limit. All 119 clean turns committed. Three were early. The other 116 had a median delay of 2.000 s and p95 of 2.118 s. Stock 4B had 37/277 premature commits and 1.380 s median, 2.040 s p95 on 105 on-time turns. Keep the stricter safety limit while closing the timing gap.
- **Response timing.** The private harness completed all four paced production replays with audible, complete PCM, zero refills and zero precommit tool calls. The device turn recovered from an inventory failure and verified 48 logical processors with a shell call. Every response request began after commit and the final voiced frame. Median last voiced frame to first monitored speaker PCM was 4.430 s against 0.681 s for the stock four-case reference. The recordings passed through production capture and a private speaker monitor on the A100 workstation. Physical microphone-to-speaker qualification is outstanding.
- **Prism.** The separate BF16 Qwen4 path completed two of four turns. First audio took 107.100 and 142.059 s. The third produced audio at 59.463 s but missed a required milestone. The fourth was skipped after timeout. The next conversational turn reused 5,504 tokens after a tool round. The tool follow-up itself rebuilt 6,516 tokens and took 81.995 s in prefill. The cache fix alone cannot close that gap.
- **Separate Talker work.** The last waveform fit improved texture at three strengths but failed word retention at all three and paired voice identity at full strength. The independent 280-case panel remains sealed. See [voice curriculum](../../training_suite/observatory/curricula/phosphor-voice.json) for the planned lexical error analysis. The duplex projector fit did not train a new voice.

## Reopen the December 25 evidence

The evaluated code was suite `d4c22fb` with [private harness 9713273](https://github.com/robit-man/phosphor-harness/tree/9713273908ccabb05b9a2a055fd5a68146e0f8a5) on `duplex-native-evidence-stream`. The local harness worktree was `/tmp/phosphor-native-evidence-20261222`. If it disappears, recover the pinned branch in a separate worktree. The private harness runs recognition alongside native encoding and deduplicates evidence. Verify the actual request timestamps before attributing the remaining delay to any individual step.

These read-only commands check the local artifacts. Run them in one shell. The evaluation data lives outside Git.

```bash
root=/eval/fine-tuning-suite/phosphor-prism
receipts="$root/receipts"
run="$receipts/overlap-qualification-20261222"
native="$run/response-alignment/native-turn"
v6="$native/corrective-fit"
head_dir="$native/original-semantic-floor/readout"
teacher="$receipts/duplexjev-turn-teacher-20261222"
inventory="$root/datasets/icsi-floor-split.H5dlTO/headset-inventory.json"
cohort="$receipts/prism-candor-complete-frozen.Fuxe12/cohort.json"
model=/eval/fine-tuning-suite/sophon-omni-native/experiments/swift-tag4b-cpu-preflight.rfZOkOWf/DuplexJev-4B-Para

sha256sum -c <<CHECKS
d95581a2e20bb6f6a6b507b01831eb12afefa49d90afb89a7efde0457afac150  $v6/fit/best/bridge.safetensors
9800db126417b0cb406ea74a75ec90de87663289b02534b0afbf9291ecb4db6f  $v6/final-response-qualification/mmproj.gguf
2b23a1b4023864664d35eb5ec30574295aae2db74c96f604df55c9652455793a  $native/floor-response-natural/manifest.jsonl
da12206a2f5e77f86ded98a25b122e55f51393537af6f6a251459bf1deb35252  $head_dir/readout.json
b18b42e4dbc24ac574bcc81762b2c2f42eefeb0de6acebdb03dbeff4fe4c1685  $model/config.json
d5081e7d6d7e41c1517bf52856139280dee90399ace0dcbe4fe62cb99f6a3f12  $model/model.safetensors.index.json
7b379be5191a3f93188af1b04482316a4e146f1d548b209f4faff3254441c3cd  $teacher/test.jsonl
03e0f405a7107db5faf4f9c90da110b76d300d5cd8438178d5f267840516b5a6  $teacher/backchannel-test.jsonl
e509a10787d00d5b75f0b6a0b6ec095c0c8f3a9d32868d91e3e8eca029b1589d  $inventory
c354f1cbe1a5146f6d638412787374d34cbaa83c4939195894b7659a53007b8c  $cohort
322c3f0ce442bb245d78656654b48cec9ecc439ca8bc2fcc6ef98b4320289331  $run/panel-corrected.json
CHECKS
jq '{selected,train,calibration,provenance,readout_sha256}' "$head_dir/selection.json"
jq '{counts,media_mean_wer}' "$v6"/step30-publication-comparison/*/results/summary.json "$v6/final-response-qualification/component/results/summary.json"
jq '.outcomes.learned' "$teacher/original-native-clock/summary.json" "$v6/final-floor-qualification/results/summary.json"
jq -c '[.case.id,.first_speaker_after_speech_s,.error]' "$run"/stock-reference-bounded-prefill-no-prefix-content-hash/*/summary.json "$v6"/final-response-qualification/private-evidence/*/summary.json "$run"/prism-native-accelerated-retry/*/summary.json
```

The selected trainable checkpoint is `$v6/fit/best/bridge.safetensors`. Its digest, exported projector and source pins are in `$v6/final-response-qualification/provenance.json`. Use `$v6/final-floor-qualification/worker.json` for the exact CANDOR dataset, VAD and upstream paths. The original scripts `$v6/qualify.sh` and `$run/prism-native-accelerated-retry/run.sh` document the prior launches. Use fresh receipt directories for new runs.

## December 25 qualification plan

1. **Freeze the independent test.** The original DuplexJev-4B-Para model supplied the language-head input at the answer position of the four-way turn question. The selected PCA128 classifier collapsed to one affine readout with a fixed causal schedule. It used 2,118 training and 362 calibration examples. Calibration released 23/90 handoffs, 15 by 1,300 ms, with 0/68 pauses and 0/130 backchannels. Preserve the weights and thresholds. Verify the model config and shard-index hashes against `selection.json` and keep the source meetings disjoint. The earlier recomputation matched only 1,319/2,480 archived teacher probabilities exactly. Preserve the differences and verify the actual representation path.
2. **Score the 1,038 frozen ICSI cases.** Reuse the exact 538 pause/handoff windows and 500 backchannels from the two test receipts. Match each meeting and channel to the pinned inventory, read the recorded sample bounds and verify headset and PCM hashes. Capture the semantic vector with [distribution](collect_duplexjev_turn_teacher.py) using `semantic_capture`. The [training collector](collect_native_floor_semantics.py) filters to train and validation. Its saved features and the older acoustic test features cannot score this head on held-out inputs. Add a separate evaluation path. Apply the exported affine weights, bias, sigmoid and frozen schedule as in [the fit](fit_native_floor_semantics.py). Use the registered 200 ms fixed-prefix convention for this panel. Record all 269 handoffs, 269 pauses and 500 backchannels, including misses. Apply the 2.5% false-release limit separately to pauses and backchannels.
3. **Measure the independent CANDOR clock.** Use [the replay](replay_learned_duplex_candor.py) and the verified 335-case cohort. Add a dedicated scorer for the frozen semantic head. The existing native teacher policy uses stock probabilities and thresholds. Measure real inference completion against the capture clock, retaining missed deadlines, early commits, clean handoffs, p50 and p95. Keep this test independent of calibration. If the gates fail, retain the evidence and make the next change using training and calibration data only.
4. **Qualify overlap and capabilities.** If the detector passes, integrate it with the new Thinker and trace incoming voiced frames, native request start, recognition readiness, commit, first generated and held PCM, first monitored output and playback drain. Inspect [the checkpoint qualification](qualify_native_acoustic_checkpoint.py) and the harness `sophon_harness/ornith.py` private evidence path. Prove actual preparation before speech ends, with tools and public audio fenced until commit. Check interruption and stale-output cancellation. Recheck the sealed component panel, autonomous tool effects and the four paced replays. Keep the model responsible for choosing and executing its own actions.
5. **Qualify Prism separately.** Profile prefill and decode on the tool follow-up with [the native Prism replay](replay_prism_native_overlap.py). Preserve exact conversational prefix reuse and verify the next turn after tool use. Report the full denominator and every timeout. Require the actual public harness path and physical microphone-to-speaker tests on both bundles before release. Record the exact revisions and verify automatic component downloads only after the gates pass.
