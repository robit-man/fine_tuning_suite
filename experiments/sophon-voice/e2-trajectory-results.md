# E2 speech attack experiments · 15 December 2026

**Decision** — Hold the experimental corrections. Carrying four frames of history reduced the repeated high-frequency peak while preserving more speech level. New peaks and individual transcription misses remain. A small synthetic training corpus changed the balance between these metrics without establishing an advantage over the history model.

## Synthetic training data

The Eleven v4 plan registers 28 prompt variants across two voices. The account had 14 characters available after collection. The shortest outstanding request requires 24. The archive contains all 23 successful takes out of 56 planned, including the three with a transcript disagreement. It contains 53.76 seconds of 24 kHz mono PCM16, 18 script families, two voices and 15 requested delivery styles. The design remains incomplete and unbalanced. Perceived affect is unreviewed.

Both CPU recognizers matched 20 complete texts. They supported intervals for 118 of the 130 reference words and 71 of the 73 registered word starts. Null alignments remain in the training JSONL. The package includes both transcripts, speaker and script family, requested cue, intensity, pitch, energy, harmonicity, speech rate and selected attack measurements. The three disputed takes include two kettle prompts and one gallery prompt. Keep the entire dataset separate from independent provider comparisons.

The experimental waveform objective used 63 supported word starts from the 20 fully matched recordings. It used 32 from one voice and 31 from the other. Each speaker contributed equally to the estimated upper range of high-frequency contrast. The training loss penalizes isolated peaks throughout the waveform, allowing an aligned release already present in the native full-context teacher. The synthetic recordings supply an aggregate acoustic statistic. The Talker and speaker conditioning remain unchanged.

## Paired training archive

The 23 provider recordings have 18 distinct texts. The original Talker supplied one plain take per text. Its pinned flow head initializes its random term at temperature zero. All 36 repetitions at that setting matched their first takes in waveform hash, latent hash and both transcripts. They remain in the audit and contribute no training weight.

A second run used the same 36 seeds at flow temperature 0.15 within an isolated capture process. Both 18-take panels generated distinct waveforms. The original panel and the two additional panels respectively gave 8, 10 and 6 exact readings on both recognizers over 18 prompts. CTC and Whisper counted 12/6, 11/5 and 18/14 edits over 111 words per panel. Only five scripts passed both recognizers on all three native renditions. Keep the production sampler unchanged.

The combined training archive contains 54 native takes totaling 125.84 seconds and the original 23 provider takes. All 77 WAVs are distinct. They form 69 pairs, 21 with perfect prompt recognition on both sides. Both voices had supported intervals for 312 of 390 word comparisons. The 119 eligible lexical comparisons cover 54 distinct script and word positions. The 64 eligible attacks cover 30 positions out of 219 comparisons at registered targets. Both distributions cover ten texts, two provider voices and nine requested styles. The repeated native takes do not add independent provider data. The weight index is for subsequent fits. The acoustic fits below used the aggregate 63-start statistic where specified.

### Direct PCM review and timing

The reviewed material includes original-level archived WAVs. This is an engineering listening pass. It cannot qualify a physical speaker or establish blinded preference.

- A brief voiced pickup preceded several opening words. Across 153 different-text native pairs at zero temperature, the first 40 ms had median sample correlation 0.407 and median level −28.18 dBFS. An equal window starting 400 ms later gave −0.003 correlation. At 0.15, 612 different-text comparisons gave 0.415 and 0.007. The measurements share recordings and do not isolate a causal component.
- With a 250 ms guard after both clocks' final word, at least 200 ms of activity remained on 4/12 measurable native originals, 4/18 measurable varied takes and 0/21 measurable provider clips. The remaining 24 native and two provider takes lacked a supported first or last word. Deliberate breaths and vocal delivery can contribute to residual activity.
- All four native captures with a 20-frame hold had audible noise after the spoken request. The two longest aligned tails were “Wait. You're safe.” with 4.38 active seconds and “Was that the back door?” with 2.84. The third renditions of “Come a little closer.” and “You stayed. I thought you'd left.” had crackling tails and missing endpoint support. The first example held both the final word and punctuation. A punctuation-only intervention cannot address the entire pattern.
- In the previous 68-case punctuation comparison, 27 cases had an intentional closing cue. Of the 41 others, 26 had supported endpoints and four of those retained at least 200 ms of activity. In “The bus pulled away just as I reached the corner,” the original and punctuation candidate have identical Talker frames and WAVs. The cursor stayed at the final period for 20 emitted steps. A flutter and a loud extra syllable survived the whole solve and the new waveform refinement. CTC detected the extra syllable around 5.22 s. Whisper stopped at “corner” for the new refinement. A better transcript score can miss an audible failure.

## Development comparison

The frozen path started at the original default-voice Talker frames and ended at 24 kHz PCM16 after E2 and one HiFT pass on an NVIDIA A100 80 GB PCIe. The same 12 training scripts at 16 and 20 frames per block provided 24 pairs for 288 spectral updates and 96 waveform updates. The synthetic experiment reused the history spectral initializer. The eight separate development scripts were each repeated at both widths. The 154 reference words and 175 internal boundaries include these repetitions.

| Version | Clock alerts at original level | At matched RMS | New at matched RMS | Narrow peaks before / after / all | Median RMS change | CTC / Whisper edits |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Original | 36 | 36 | 0 | 25 / 1 / 37 | 0 dB | 15 / 4 |
| History | 6 | 7 | 1 | 2 / 4 / 14 | −0.84 dB | 9 / 4 |
| History with synthetic statistics | 6 | 6 | 1 | 2 / 5 / 16 | −0.89 dB | 12 / 4 |
| History with synthetic statistics and frozen W2V-BERT | 8 | 9 | 3 | 5 / 2 / 19 | −0.81 dB | 9 / 5 |
| Median of three schedules with synthetic statistics | 11 | 12 | 2 | 5 / 1 / 14 | −0.65 dB | 12 / 2 |
| Offline whole utterance | 3 | 4 | 1 | 0 / 0 / 12 | −5.85 dB | 14 / 2 |

All trained versions added errors on individual recordings. On the history model one recording got worse per recognizer. With the synthetic training term two recordings got worse on CTC and one on Whisper. The offline model sees future speech. Its result serves as a diagnostic reference.

In “Leave the door open so we can hear the rain. [sigh]”, the synthetic fit's CTC timestamps end “hear” at 1.88 s and start “the” at 1.96 s. The window around 1.906 s sits 14 ms before the 1.920 s cut. Its 4–10 kHz peak fell from −26.13 to −31.70 dB while the difference from the local background grew from 9.89 to 12.32 dB. The additional threshold crossing therefore accompanies a quieter absolute peak. Preserve the original audio for listening.

Frozen W2V-BERT used layers 8 and 16 at weight 0.6. The differentiable frontend matched all 24 training comparisons within 0.000002. Three CTC cases and one Whisper case worsened. The median target used the two level-adjusted streamed solves and one whole solve in training. The 16-frame bus reading worsened on CTC. Neither new matched alert grew louder in absolute terms. Near “side” at 1.906 s and “pulled” at 0.626 s, the peaks fell by 2.65 and 1.14 dB while local contrast increased. Both gates remain failed. The two 64-WAV development reports passed browser duration and hash verification.

## Replay on cached native schedules

Each replay reconstructed the same 112 archived recordings with the native KV cache and scheduled HiFT. Each stock WAV matched the archive bit for bit. These 12 long English readings, 75 English cue takes and 25 Mandarin cue takes are a previously opened diagnostic set. There were 1,772 internal cuts at 320 ms intervals. Counts include potential natural consonant releases. The matched-RMS analysis adjusts the detector thresholds without changing the saved audio.

| Version | Original-level alerts | Matched RMS | New at matched RMS | Narrow peaks before / after / all | Median RMS change |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original | 426 | 426 | 0 | 274 / 11 / 412 | 0 dB |
| Block-local waveform fit | 79 | 128 | 23 | 90 / 75 / 292 | −6.37 dB |
| History | 94 | 98 | 10 | 72 / 52 / 250 | −0.89 dB |
| History with synthetic statistics | 95 | 102 | 9 | 74 / 47 / 244 | −0.95 dB |
| History with synthetic statistics and frozen W2V-BERT | 130 | 137 | 16 | 91 / 34 / 248 | −0.79 dB |
| Median of three schedules with synthetic statistics | 166 | 169 | 15 | 111 / 33 / 260 | −0.51 dB |

A clock alert requires a peak at least 12 dB above the local background with a −38 dB floor. The independent narrow-peak scan covers the entire waveform. Before and after count narrow peaks in the 24 ms on either side of an internal cut. The two measurements have different definitions.

Relative to stock, history reduced matched alerts on 106 of 112 takes and increased them on one. The synthetic variant improved 105 and worsened one. Compared directly with history, the synthetic variant improved nine takes and worsened 14. The change in matched alert rate was +0.23 percentage points with a 95% bootstrap interval of −0.45 to +0.80 points. The 10,000 paired resamples kept variants of each of 32 script families together. These diagnostics cannot establish listener preference.

The same saved recordings were scored on both CPU word recognizers for English and on Whisper for Mandarin. English counts are CTC / Whisper word edits. Mandarin counts are character edits.

| Version | Readings · 218 words | Cues · 885 words | Mandarin · 360 characters |
| --- | ---: | ---: | ---: |
| Original | 24 / 25 | 28 / 17 | 40 |
| History | 23 / 21 | 36 / 18 | 41 |
| History with synthetic statistics | 24 / 21 | 36 / 19 | 33 |
| With frozen W2V-BERT | 22 / 23 | 35 / 20 | 29 |
| Median of three schedules | 25 / 22 | 30 / 19 | 40 |

Relative to synthetic statistics alone, W2V-BERT raised the matched alert rate by 1.98 percentage points with a 95% interval of 1.21 to 2.72. The median target raised it by 3.78 points with an interval of 2.88 to 4.71. The median fit improved seven recordings and worsened 49 on that metric. Relative to stock it worsened English cue words in four recordings on CTC and two on Whisper. Two Mandarin recordings worsened despite an unchanged total. These checks used previously reviewed cases.

## Reproduction and receipts

Follow the [presentation and training procedure](presentation/README.md#audit-a-streaming-e2-correction) for the waveform and transcript checks. Use the original Sophon Talker with `adventists-ai/Sophon-Realtime-32B-E2E` revision `6360c8210770748da8bb0eedde594357005d2733`, engine `2eddefbdee84fe32e4b27b8c1b67b5e3af0e68b6` and conditioning SHA-256 `dca0af81d8862fe22b42f110341666bd029079446cbf3a1b76e0bdc9b3d40de1`.

The local evidence root is `/eval/fine-tuning-suite/sophon-voice/receipts/`.

| Directory | Evidence |
| --- | --- |
| `eleven-synthetic-texture-extended.hvsGbu` | `eleven-v4-training-23.tar.gz`, SHA-256 `ecb216bdd94538f558869c5e862aaea59ff1cd1e0450f012d95d3c3c4d00c5a5` |
| `e2-overlap-context.s7lymV` | Bounded lookahead probes and misses |
| `e2-trajectory-distill.A2kmiM`, `e2-native-trajectory.CzGqih` | First block-local fit and cached replay |
| `e2-history-trajectory.BNcLsD`, `e2-history-native.QNGVks` | Four-frame history fit, reports and scheduled word checks |
| `e2-synthetic-attack.USCd9q` | `prior.json`, `report/index.html`, `series/playlist.json`, `hear-the-full.png`, `replay-out/quality.json`, `synthetic-waveform.json` |
| `e2-content-retention.nZx5Jz` | Frozen encoder, gradient check, development report, acoustic and lexical comparisons |
| `e2-native-synthetic-pairs.z2NB1l`, `e2-paired-repeats.lePC2f` | Initial paired training and deterministic duplicate audit |
| `e2-active-sampling.CVY6ND` | `eleven-phosphor-final.tar.gz`, SHA-256 `ec39b60cf1e81ff5209c150ea2b4420be52f43b2bc1ca193ef222c212228d2d6` |
| `e2-median-teacher.sJIiAs` | `report/index.html`, `series/continuous.wav`, 336 native replays and all word comparisons |
| `punctuation-advance.g7oIl2` | Prior stock and candidate timing, archived token traces and full 68-take comparison |

The provider archive and combined 86-entry checksum manifest reproduced byte for byte. Refit acoustic completion using independently timed speech and late-token evidence. Preserve intentional closing sounds and protect complete final words. Evaluate the opening separately from internal pulse suppression. Keep enrolled voice, held text, blinded ratings and physical microphone-to-speaker checks separate from archived-frame replay.
