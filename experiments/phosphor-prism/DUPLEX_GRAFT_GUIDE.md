# Phosphor duplex grafts

This guide covers the December 27, 2026 experimental 9B and 35B builds. Use the [lock](DUPLEX_GRAFT_LOCK.json) for component hashes, upstream revisions, training and evaluation pins, and the [verification command](reproduce_duplex.py) for a clean checkout. The [six-arm timing report](DUPLEX_REFERENCE_RESULTS.md) records individual failures and the [work orders](DUPLEX_WORK_ORDERS.md) define the remaining gates.

## What the graft does

The target Thinker receives a sequence of acoustic embeddings. The Qwen3-Omni speech tower supplies the features. A trainable projection translates those features to the target hidden width. The target's own decoder answers the turn question, generates the response and chooses native tools. The original Sophon Talker, E2 acoustic checkpoint, HiFT and selected conditioning voice synthesize speech. The standalone Phosphor Voice repository contains the E2 checkpoint and its config. Obtain the rest of the speech stack from a complete bundle. A 4B teacher supplied archived training probabilities. Inference needs one Thinker.

The capture loop retains the original waveform and the recent delivered reply. The 20 ms adaptive energy clock can start a private draft after 300 ms of speech and 50 ms of silence. The original four-way question distinguishes finished, continuing, backchannel and waiting. Decode one token, normalize the four option logits and map the shuffled choices back to semantic labels. At silence checkpoints of 200, 350, 500, 800, 1,300 and 2,000 ms the release thresholds are 0.95, 0.85, 0.70, 0.50, 0.35 and 0.25. The model decision and measured inference time both matter.

Phosphor uses two inference slots on one 9B server. Prism sends the causal span to the same native 35B server over an authenticated acoustic socket with a separate request cache. A private candidate may begin streaming content and preparing PCM while the floor question runs. Resumed input invalidates stale work. Only the accepted generation can publish speech or dispatch validated tools. Preserve cancellation, delivery history, user voice activity and independent tool receipts. An auxiliary transcript can provide evidence for recovery. The primary question and reply consume native audio.

## Measured behavior and limitations

The A100 workstation replay used 18 registered 16 kHz inputs per arm, six with follow-ups. It timed the last voiced input frame to first non-silent PCM at the virtual speaker monitor. The medians use valid traces. The three-second counts include all registrations, including failed and premature turns. The controls and candidates differ in runtime and placement as well as weights.

| Path | Valid | Under 3 s of 18 | Median to monitor | Commit to monitor |
| --- | ---: | ---: | ---: | ---: |
| Stock Sophon 4B | 16 | 15 | 637 ms | 72 ms |
| Stock Sophon 32B | 15 | 14 | 688 ms | 272 ms |
| Phosphor parent | 15 | 0 | 10,275 ms | 9,736 ms |
| Phosphor 9B graft | 17 | 15 | 2,232 ms | 156 ms |
| Prism parent | 13 | 0 | 52,445 ms | 51,932 ms |
| Prism 35B graft | 17 | 8 | 3,716 ms | 1,892 ms |

The 9B accepted content preceded commit in 16 of 16 observable trials. Thirteen of 17 valid turns linked the private PCM to the played block. The final accepted request started after the caller stopped in all 17. One case spoke early, one took 14.042 s and another took 40.159 s with a Talker keepalive timeout. One acknowledgment interrupted the previous reply. The separate CANDOR floor replay released 23 of 277 pauses early, above the 2.5% ceiling.

The 35B decoder produced its first token before commit in all 17 valid trials. Only two public text events preceded commit. One registered acknowledgment lost the microphone route. Keep that miss when reporting the diagnostic retry. Neither graft showed linked, accepted PCM ready by the last voiced frame. These results establish faster replies on a particular replay. Continuous hearing with useful output already prepared at the end of speech, physical device performance and full capability retention remain open.

## Verify from a fresh checkout

Use Python 3.11 or newer for verification. The lock records the exact parent bundle revisions and the harness used for the timing runs. Use immutable Hub revisions, check licenses and obtain the original restricted data through its authorized source. Keep the three model directories separate. Use `hf download REPO --revision REVISION --local-dir DIRECTORY` with the commit from each Hub release. Verify the checksum list in each directory before loading any executable model code.

```bash
git clone https://github.com/robit-man/fine_tuning_suite.git
cd fine_tuning_suite
P=experiments/phosphor-prism
python "$P/reproduce_duplex.py" --phosphor "$NINE" --prism "$PRISM" --voice "$VOICE"
python "$P/reproduce_duplex.py" --panel "$PANEL" --paired "$PAIRED" --manifest "$MANIFEST"
```

The first command reads the actual bytes, including all three large Prism shards. The second checks the original panel, each constituent clip, the paired receipt and the screened training manifest. Each verification input is optional. The panel and its sibling `pcm/` directory, paired receipt, training corpus and original initializer are controlled inputs. The public weights support independent loading and inspection. Repeating the historical fit requires those additional inputs. A new panel or training set needs its own registration and fresh denominators.

For a byte-for-byte 9B export, install the suite's GGUF, safetensors, NumPy and ml-dtypes dependencies. Obtain the target vision projector and the original Omni comprehension GGUF whose hashes are in the lock. The included `training/duplex/` checkpoint is the selected two-layer projector. Use a new output path.

```bash
PYTHONPATH="$PWD" python "$P/reproduce_duplex.py" --phosphor "$NINE" \
  --vision "$VISION_GGUF" --donor "$AUDIO_GGUF" --rebuild "$OUT/mmproj.gguf"
```

The exporter copies target vision tensors and Omni audio tensors, replaces the learned input and output projections, updates the audio projection width and checks every learned tensor shape on readback. The output must match `backplane/mmproj-bf16.gguf`. Keep the 9B Q4_K_M model alongside it. The separate `training/duplex` files are for reconstruction.

## Prepare a different Thinker

1. Freeze the exact model revision, tokenizer, chat template, visual processor, context size, modality positions, quantizer and supported tool protocol. Record all tensor hashes. Confirm that the backend can insert a variable-length embedding sequence at the acoustic marker, mask the right positions, score four single-token choices and stream typed output. Inspect the actual embedding width. A matching width alone cannot establish compatibility.
2. Freeze the donor tower and speech stack. Check native waveform rate, feature normalization, downsampling, frame count and dtype. Match the target template on the training and serving paths. Preserve the model's native vision processor and image positions. Test audio-only, text-only and multimodal paths separately. Reinitialize the projection for a new hidden width. Avoid importing an adapter from a different target or quantizer.
3. For a compatible GGUF target, map the 1,280-wide audio path to the target width with the learned input and output MLP. For a supported native Transformers target, bind the connector at the embedding boundary and enumerate the target's attention output modules. Confirm gradient flow, frozen base parameters, rank, scaling and adapter keys. A model with an unsupported modality interface or attention architecture requires a new backend implementation and its own supervised fit.
4. Register disjoint training, calibration and held-out speakers, sessions and derivatives before fitting. Retain the full waveform hash, 20 ms frame indices, prior delivered speech, available tools, native call arguments, effect receipts and cancellation boundaries. Give a prefix only the audio and context available at its cutoff. Independently label whether a meaningful continuation is supported, what changes its intent and when the caller yields. Reserve paired continuations, interruptions, background speech and full tool episodes. Keep incomplete or unreviewed examples out of supervised early-response training.
5. Fit and select by predeclared validation objectives. Check the exact model's task, pause, backchannel, media and reply groups. Preserve the initial checkpoint for rollback. Measure the frozen export on the real runtime, then qualify the deployment on each hardware class. Avoid training against the replay panel, prompt-specific fast paths or synthetic filler to move the first-PCM clock.

## Training recipe

Both fits used a screened manifest with 3,423 training, 471 validation and 120 held-out items. The schedule interleaves native turn decisions, task and reply examples, teacher-only decisions, media perception and other-speaker examples. The [episode builder](prepare_duplex_episodes.py) and [prefix review builder](prepare_duplex_prefix_review.py) preserve causal cutoffs. The 522 pending review clips are separate from the completed fit. Use the locked cycle and original input hashes for a historical rerun. For a new corpus derive a fresh reviewed plan and version the manifest guard in the Prism trainer.

For the 9B projector start with the original corrective checkpoint and standard Ornith weights. Use the [audio bridge trainer](../../training_suite/training/audio_bridge_training.py) inside a negotiated CUDA scope. Set `CYCLE` to the comma-joined `training.cycle` in the lock. Pass the pinned Omni source and exported donor. The historical command used the prefix-cache check, which failed numerical agreement and disabled caching. The selected run used full forwards.

```bash
python -m training_suite.training.audio_bridge_training \
  --target-source "$ORNITH" --omni-projector "$AUDIO_GGUF" --omni-source "$OMNI" \
  --initial-checkpoint "$INITIAL" --dataset-manifest "$MANIFEST" --out "$FIT9" \
  --ready-file "$READY" --cuda-memory-limit-mib 28000 --native-live-prompt \
  --native-prefix-cache --balanced-validation --train-input-projection --sample-cycle "$CYCLE" \
  --max-steps 120 --check-interval 30 --validation-batches 180 --gradient-accumulation-steps 4 \
  --learning-rate 3e-6 --input-projection-lr-scale 0.5 --floor-release-weight 0.5 \
  --floor-teacher-weight 0.15 --paired-text-weight 0.15 --seed 42
```

The two-layer 1,280 to 4,096 projection trained 6,886,656 parameters. Step 90 of 120 minimized the mean of per-group validation loss ratios at 0.817472. The later joint 9B attention fit and first-token trial are separate experiments. Use the selected projector alone.

For Prism, start with the parent connector and length-normalized DPO adapter, the pinned Qwen4 native model and the exact Omni tower. Use the original native model environment with the compatible recurrent and convolution kernels. The [Prism trainer](fit_prism_native_duplex.py) runs the frozen BF16 decoder and maps the large lookup table from its 128 source shards. Set `PLAN` to a JSON object with `sample_cycle` equal to the locked cycle. Prepare a local profile with the original source paths and adapter hash. The original Prism training checkout had uncommitted changes. The recorded commit identifies its base, so a fresh retrain cannot be certified bit-identical.

```bash
PYTHONPATH="$PWD:$P" python "$P/fit_prism_native_duplex.py" \
  --profile "$INITIAL_PROFILE" --manifest "$MANIFEST" --plan "$PLAN" \
  --out "$FIT35" --cuda-memory-limit-mib 75000 --steps 120
```

The 1,280 to 2,048 final projection trained 2,623,488 parameters. Four native attention output projections added 393,216 trainable parameters. AdamW used 3e-6 and 1e-6 respectively, gradient clipping at 1 and validation every 40 steps on 90 items. Floor supervision combines native cross-entropy, teacher KL at 0.15 and a release-margin loss at 0.5. Teacher-only rows use the KL term. The native spoken response and structured action path uses paired text supervision. Step 120 had the best grouped ratio of 0.951740. Task and backchannel loss still rose. Publish the connector and attention adapter as a pair. Preserve the base model and vision processor pins.

## Deploy and measure

Use [the deployment record](DUPLEX_RELEASE.md) for immutable download revisions, the 0.4.131 client fix and the device checks. The historical 0.4.129 parent is needed only for the comparison runner.

Install the compatible [Phosphor Harness](https://github.com/robit-man/phosphor-harness) on the target Linux desktop. The managed updater resolves immutable Hub commits, verifies files, stages replacements and retains previous bytes. The active 9B weights live under `weights/backplane/`. The Prism components live under `weights/voice-components/Phosphor-Prism/`. Managed Prism also needs the native 35B trunk, Omni donor, local speech worker, Portal and an authenticated backend profile. The published profile is portable. Supply local paths for those services and keep local credentials outside model repositories. A 32 GB Jetson can cache the Prism graft and run 9B. The measured 35B profile requires the workstation.

The measured Prism replay used a 75,000 MiB scope with 66,000 MiB for the decoder and 9,000 MiB for speech and headroom. The resident estimate was 59,496.7 MiB, plus a 6,500 MiB decoder reserve. Expert banks 29 through 39 used group-128 INT8. Other banks stayed in BF16. The host lookup used 39,063.4 MiB. Replan before changing budgets. A host-offloaded configuration has a different latency distribution.

Recreate the frozen 0.4.129 parent runtime separately from a live installation. Check out the exact evaluation harness and suite pins in the lock. Use the [stock runner](run_stock_duplex_reference.py) for both Sophon sizes, with the pinned source, environments, weights and voice. Use the [matched runner](run_matched_phosphor_reference.py) for the four native arms. Supply a fresh output directory for every run and a registered Observatory stage and workflow. Use `--check` first. The historical runner pins the original local profile bytes. For a relocated Prism bundle resolve the profile through the portable verification path.

```bash
python "$P/run_matched_phosphor_reference.py" --arm private-9b --check \
  --stage "$STAGE" --workflow "$WORKFLOW" --runtime "$PARENT_RUNTIME" \
  --panel "$PANEL" --out "$OUT/private-9b" --harness "$HARNESS" \
  --checkpoint "$NINE/backplane/mmproj-bf16.gguf"
python "$P/run_stock_duplex_reference.py" --size 4b --stage "$STAGE" --workflow "$STOCK_JOB" \
  --source "$SOPHON" --speech "$SPEECH_ROOT" --voice "$PRISM/speech/voices" \
  --panel "$PANEL" --out "$OUT/stock-4b"
python "$P/score_duplex_reference_clock.py" --panel "$PANEL" --root "$OUT/private-9b" \
  --arm private-9b --out "$OUT/private-9b-clock.json"
```

The scoped runners negotiate GPU1 here. Run one arm at a time. Remove `--check` only after reviewing the launch command. Register fresh workflow identifiers for each arm. For Prism use `--arm private-35b --portable --checkpoint "$PRISM/profile.json"` and add the decoder dependency directories with repeated `--decoder-kernel-path`. The scoped Prism worker also needs the managed runtime environment, original Sophon source and Talker Python installation. The historical worker uses workstation-specific paths for these inputs. Keep failed sessions and any resumed runs. Use `--continuation` for a registered restart and `--compare` for the six ordered clock receipts. Record source and speaker PCM hashes, accepted generation, token, commit, prepared PCM, played PCM, tool effects and all failures.

For release qualification follow the [grafting SOP](DUPLEX_GRAFT_SOP.md). Test the actual microphone, selected voice and physical speaker at the system's current level. Check continuity, interruptions, independent floor safety, media and tool retention, cold and warm timing and device memory. Keep the replay clock separate from physical latency. To roll back, restore the complete pinned parent revision and its compatible harness and profile together, then verify the active hashes and endpoints. Avoid mixed connector and adapter generations.
