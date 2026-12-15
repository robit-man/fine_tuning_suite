# E2 speech attack experiments · 15 December 2026

**Decision** — Hold all three corrections. Carrying four frames of history reduced the repeated high-frequency peak while preserving more speech level. New peaks and individual transcription misses remain. A small synthetic training corpus changed the balance between these metrics without establishing an advantage over the history model.

## Synthetic training data

The Eleven v4 plan registers 28 prompt variants across two voices. The account had 14 characters available after collection. The shortest outstanding request requires 24. The archive contains all 23 successful takes out of 56 planned, including the three with a transcript disagreement. It contains 53.76 seconds of 24 kHz mono PCM16, 18 script families, two voices and 15 requested delivery styles. The design remains incomplete and unbalanced. Perceived affect is unreviewed.

Both CPU recognizers matched 20 complete texts. They supported intervals for 118 of the 130 reference words and 71 of the 73 registered word starts. Null alignments remain in the training JSONL. The package includes both transcripts, speaker and script family, requested cue, intensity, pitch, energy, harmonicity, speech rate and selected attack measurements. The three disputed takes include two kettle prompts and one gallery prompt. Keep the entire dataset separate from independent provider comparisons.

The experimental waveform objective used 63 supported word starts from the 20 fully matched recordings. It used 32 from one voice and 31 from the other. Each speaker contributed equally to the estimated upper range of high-frequency contrast. The training loss penalizes isolated peaks throughout the waveform, allowing an aligned release already present in the native full-context teacher. The synthetic recordings supply an aggregate acoustic statistic. The Talker and speaker conditioning remain unchanged.

## Development comparison

The frozen path started at the original default-voice Talker frames and ended at 24 kHz PCM16 after E2 and one HiFT pass on an NVIDIA A100 80 GB PCIe. The same 12 training scripts at 16 and 20 frames per block provided 24 pairs for 288 spectral updates and 96 waveform updates. The synthetic experiment reused the history spectral initializer. The eight separate development scripts were each repeated at both widths. The 154 reference words and 175 internal boundaries include these repetitions.

| Version | Clock alerts at original level | At matched RMS | New at matched RMS | Narrow peaks before / after / all | Median RMS change | CTC / Whisper edits |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Original | 36 | 36 | 0 | 25 / 1 / 37 | 0 dB | 15 / 4 |
| History | 6 | 7 | 1 | 2 / 4 / 14 | −0.84 dB | 9 / 4 |
| History with synthetic statistics | 6 | 6 | 1 | 2 / 5 / 16 | −0.89 dB | 12 / 4 |
| Offline whole utterance | 3 | 4 | 1 | 0 / 0 / 12 | −5.85 dB | 14 / 2 |

Both trained versions added errors on individual recordings. On the history model one recording got worse per recognizer. With the synthetic training term two recordings got worse on CTC and one on Whisper. The offline model sees future speech. Its result serves as a diagnostic reference.

In “Leave the door open so we can hear the rain. [sigh]”, the synthetic fit's CTC timestamps end “hear” at 1.88 s and start “the” at 1.96 s. The window around 1.906 s sits 14 ms before the 1.920 s cut. Its 4–10 kHz peak fell from −26.13 to −31.70 dB while the difference from the local background grew from 9.89 to 12.32 dB. The additional threshold crossing therefore accompanies a quieter absolute peak. Preserve the original audio for listening.

## Replay on cached native schedules

Each replay reconstructed the same 112 archived recordings with the native KV cache and scheduled HiFT. Each stock WAV matched the archive bit for bit. These 12 long English readings, 75 English cue takes and 25 Mandarin cue takes are a previously opened diagnostic set. There were 1,772 internal cuts at 320 ms intervals. Counts include potential natural consonant releases. The matched-RMS analysis adjusts the detector thresholds without changing the saved audio.

| Version | Original-level alerts | Matched RMS | New at matched RMS | Narrow peaks before / after / all | Median RMS change |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original | 426 | 426 | 0 | 274 / 11 / 412 | 0 dB |
| Block-local waveform fit | 79 | 128 | 23 | 90 / 75 / 292 | −6.37 dB |
| History | 94 | 98 | 10 | 72 / 52 / 250 | −0.89 dB |
| History with synthetic statistics | 95 | 102 | 9 | 74 / 47 / 244 | −0.95 dB |

A clock alert requires a peak at least 12 dB above the local background with a −38 dB floor. The independent narrow-peak scan covers the entire waveform. Before and after count narrow peaks in the 24 ms on either side of an internal cut. The two measurements have different definitions.

Relative to stock, history reduced matched alerts on 106 of 112 takes and increased them on one. The synthetic variant improved 105 and worsened one. Compared directly with history, the synthetic variant improved nine takes and worsened 14. The change in matched alert rate was +0.23 percentage points with a 95% bootstrap interval of −0.45 to +0.80 points. The 10,000 paired resamples kept variants of each of 32 script families together. These diagnostics cannot establish listener preference.

The history fit improved longer English readings from 24 to 23 CTC edits and 25 to 21 Whisper edits over 218 reference words. On English cues the counts rose from 28 to 36 and 17 to 18 over 885 words. Eight and two cue recordings worsened respectively. Mandarin Whisper rose from 40 to 41 edits over 360 reference characters, with three worse recordings. The synthetic variant already missed its development gates. Its cached replay measured acoustics only. Neither live-device performance nor independent voice parity has been established.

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

The archive and its training statistic reproduced byte for byte. The next experiment needs an explicit spoken-content preservation term and independent lexical evaluation. Keep enrolled voice, held text, blinded ratings and physical microphone-to-speaker checks separate from archived-frame replay.
