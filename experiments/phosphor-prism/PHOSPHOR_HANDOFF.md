# Phosphor and Phosphor-Prism handoff

**December 25, 2026. Both releases are on hold.** The operator wants the original Sophon timing and overlapping response preparation with the newer comprehension and reasoning weights. Publish a replacement only after it passes the [duplex grafting SOP](DUPLEX_GRAFT_SOP.md). The [V6 release decision](DUPLEX_GRAFT_SOP.md#december-22-2026--v6-release-decision) records the full comparison.

**Resume with the frozen original 4B semantic turn detector.** Its calibration is complete. Independent ICSI and CANDOR results are missing. Preserve the existing response checkpoints and the original Sophon Talker with its pinned voice. The turn detector decides when to yield the floor. The response model still needs to begin preparing privately while speech is arriving.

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

At handoff the tray and Prism portal were active on this workstation. The voice service and Prism backend had stopped successfully. There was no Phosphor GPU lease, active fit or evaluation. The observatory shows the V6 fit as done and qualification as failed under `phosphor-harness-capabilities`. Older listening reviews are waiting for people. The 35-minute Egg plan belongs to a separate stage. There is no measured convergence ETA.

For new work, add a distinct stage and link the actual workers and receipts in the observatory. Preserve the failed V6 records. Use GPU1 only for Phosphor voice work. Check broker warnings and leases, post the proposed budget and release time to the GPU chat, and size the request with `python3 -m training_suite.observatory fit --want 11000 --floor 11000 --gpus 1 --shell` for the original 4B collection profile. Recheck the budget for other workloads. Reserve the exact UUID with an owner, report readiness and release, and let peers use GPU0 and GPU2. The old scripts contain historical allocations and output paths.

## What was tested

- **Public baseline.** The installed Phosphor projector matched [Phosphor 855bddee](https://huggingface.co/cudabenchmarktest/Phosphor/tree/855bddee8638207b4e7805592d2f6742f54a8790). [Phosphor-Prism cb9f26d6](https://huggingface.co/cudabenchmarktest/Phosphor-Prism/tree/cb9f26d60cfe78211d2ca7c6b467f52a2d50c781) was the public Prism revision. Recheck the Hub and installed digests before comparing or publishing. The installed harness was npm 0.4.126, source `30b1192`, suite pin `9662225`.
- **V6 Phosphor.** The acoustic projector fit finished 120/120 updates on December 22. Step 120 won calibration. On the sealed 120-case component panel, media word error fell from 15.39% to 10.53% and exact readings rose from 1/40 to 15/40. Correct reply routes fell from 82/83 to 77/83. Only 2/5 tasks routed correctly and 0/5 first calls matched exactly. Step 30 also failed retention. V5 step 180 had better task routing but missed conversational and timing gates.
- **Turn timing.** V6 committed during 4/277 annotated pauses on CANDOR, inside the 2.5% limit. All 119 clean turns committed. Three were early. The other 116 had a median delay of 2.000 s and p95 of 2.118 s. Stock 4B had 37/277 premature commits and 1.380 s median, 2.040 s p95 on 105 on-time turns. Keep the stricter safety limit while closing the timing gap.
- **Response timing.** The private harness completed all four paced production replays with audible, complete PCM, zero refills and zero precommit tool calls. The device turn recovered from an inventory failure and verified 48 logical processors with a shell call. Every response request began after commit and the final voiced frame. Median last voiced frame to first monitored speaker PCM was 4.430 s against 0.681 s for the stock four-case reference. The recordings passed through production capture and a private speaker monitor on the A100 workstation. Physical microphone-to-speaker qualification is outstanding.
- **Prism.** The separate BF16 Qwen4 path completed two of four turns. First audio took 107.100 and 142.059 s. The third produced audio at 59.463 s but missed a required milestone. The fourth was skipped after timeout. The next conversational turn reused 5,504 tokens after a tool round. The tool follow-up itself rebuilt 6,516 tokens and took 81.995 s in prefill. The cache fix alone cannot close that gap.
- **Separate Talker work.** The last waveform fit improved texture at three strengths but failed word retention at all three and paired voice identity at full strength. The independent 280-case panel remains sealed. See [voice curriculum](../../training_suite/observatory/curricula/phosphor-voice.json) for the planned lexical error analysis. The duplex projector fit did not train a new voice.

## Reopen the evidence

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

## Next qualification

1. **Freeze the independent test.** The original DuplexJev-4B-Para model supplied the language-head input at the answer position of the four-way turn question. The selected PCA128 classifier collapsed to one affine readout with a fixed causal schedule. It used 2,118 training and 362 calibration examples. Calibration released 23/90 handoffs, 15 by 1,300 ms, with 0/68 pauses and 0/130 backchannels. Preserve the weights and thresholds. Verify the model config and shard-index hashes against `selection.json` and keep the source meetings disjoint. The earlier recomputation matched only 1,319/2,480 archived teacher probabilities exactly. Preserve the differences and verify the actual representation path.
2. **Score the 1,038 frozen ICSI cases.** Reuse the exact 538 pause/handoff windows and 500 backchannels from the two test receipts. Match each meeting and channel to the pinned inventory, read the recorded sample bounds and verify headset and PCM hashes. Capture the semantic vector with [distribution](collect_duplexjev_turn_teacher.py) using `semantic_capture`. The [training collector](collect_native_floor_semantics.py) filters to train and validation. Its saved features and the older acoustic test features cannot score this head on held-out inputs. Add a separate evaluation path. Apply the exported affine weights, bias, sigmoid and frozen schedule as in [the fit](fit_native_floor_semantics.py). Use the registered 200 ms fixed-prefix convention for this panel. Record all 269 handoffs, 269 pauses and 500 backchannels, including misses. Apply the 2.5% false-release limit separately to pauses and backchannels.
3. **Measure the independent CANDOR clock.** Use [the replay](replay_learned_duplex_candor.py) and the verified 335-case cohort. Add a dedicated scorer for the frozen semantic head. The existing native teacher policy uses stock probabilities and thresholds. Measure real inference completion against the capture clock, retaining missed deadlines, early commits, clean handoffs, p50 and p95. Keep this test independent of calibration. If the gates fail, retain the evidence and make the next change using training and calibration data only.
4. **Qualify overlap and capabilities.** If the detector passes, integrate it with the new Thinker and trace incoming voiced frames, native request start, recognition readiness, commit, first generated and held PCM, first monitored output and playback drain. Inspect [the checkpoint qualification](qualify_native_acoustic_checkpoint.py) and the harness `sophon_harness/ornith.py` private evidence path. Prove actual preparation before speech ends, with tools and public audio fenced until commit. Check interruption and stale-output cancellation. Recheck the sealed component panel, autonomous tool effects and the four paced replays. Keep the model responsible for choosing and executing its own actions.
5. **Qualify Prism separately.** Profile prefill and decode on the tool follow-up with [the native Prism replay](replay_prism_native_overlap.py). Preserve exact conversational prefix reuse and verify the next turn after tool use. Report the full denominator and every timeout. Require the actual public harness path and physical microphone-to-speaker tests on both bundles before release. Record the exact revisions and verify automatic component downloads only after the gates pass.
