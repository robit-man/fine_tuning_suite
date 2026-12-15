# E2 speech attack experiments · 15 December 2026

**Decision** — Hold the experimental corrections. Carrying four frames of history reduced the repeated high-frequency peak while preserving more speech level. New peaks and individual transcription misses remain. A small synthetic training corpus changed the balance between these metrics without establishing an advantage over the history model.

## Synthetic training data

The Eleven v4 plan registers 28 prompt variants across two voices. The account had 14 characters available after collection. The shortest outstanding request requires 24. The archive contains all 23 successful takes out of 56 planned, including the three with a transcript disagreement. It contains 53.76 seconds of 24 kHz mono PCM16, 18 script families, two voices and 15 requested delivery styles. The design remains incomplete and unbalanced. The model listening notes are weak labels. Human ratings remain open.

Both CPU recognizers matched 20 complete texts. They supported intervals for 118 of the 130 reference words and 71 of the 73 registered word starts. Null alignments remain in the training JSONL. The package includes both transcripts, speaker and script family, requested cue, intensity, pitch, energy, harmonicity, speech rate and selected attack measurements. The three disputed takes include two kettle prompts and one gallery prompt. Keep the entire dataset separate from independent provider comparisons.

The experimental waveform objective used 63 supported word starts from the 20 fully matched recordings. It used 32 from one voice and 31 from the other. Each speaker contributed equally to the estimated upper range of high-frequency contrast. The training loss penalizes isolated peaks throughout the waveform, allowing an aligned release already present in the native full-context teacher. The synthetic recordings supply an aggregate acoustic statistic. The Talker and speaker conditioning remain unchanged.

## Word-level release of the synthetic training corpus

The standalone archive has 12 George and 11 Jessica originals, with generation controls, independent transcripts, model listening notes, pitch and energy contours, speech tokens and all 130 words. It adds acoustic measurements for 47 words outside the 73 originally targeted. Of 118 measured boundaries, 102 qualify for supervised training across 16 equally weighted script families. Sixteen measured words belong to takes with transcript disagreements. Twelve words lack timing support. Every excluded word remains in the archive with zero weight and explicit reasons. Two independent builds matched byte for byte.

The provider returned 14 characters remaining at 05:10 PST on 15 December. The 33 pending requests need an estimated 1,593 characters in total, with a minimum of 24 for one request. Reassurance and breath-to-speech have no captured examples. Most other styles have one or two. This corpus supports targeted experiments, with more data needed for conclusions about a broad range of voices.

On the 69 training pairs, 16 first-word comparisons from eight families and 103 internal comparisons from ten families had accurate transcripts and supported timing on both sides. Each recording used its own CTC onset. For each pair, subtract the provider measurement from the native value, take the median within each script family, then take the median across families. These comparisons include repeated variants of the same words.

| Training observation | First words | Internal words |
| --- | ---: | ---: |
| Peak 4–10 kHz excess over nearby speech, paired difference | −1.55 dB | +2.01 dB |
| Families with greater native high-band excess | 3/8 | 7/10 |
| Change in RMS from 40 ms before to 40 ms after, paired difference | −0.95 dB | +2.87 dB |
| Maximum sample step divided by local p99, paired difference | −0.13 | −0.13 |

The internal-word result motivates a separate comparison of attack envelopes. There is substantial family variation. A high-frequency peak can belong to a natural consonant. Measure preservation of consonants, timing and voice before accepting any general suppression.

### Training-only prediction of internal attacks

After inspecting the aggregate differences, we registered a CPU regression experiment to predict the provider's local high-band prominence from four native features. They were local prominence, log burst width, log ratio of the largest sample step to the local 99th percentile, and the 40 ms RMS rise. Each of ten folds withheld a complete script family including variants. Family weights were equal, then divided across positions and variants. Each fold used its own training means, scales, ridge penalty of 0.1 and weighted 75th percentile of reference prominence to identify strong examples.

| Mean absolute error | Original native value | Training mean | Prediction |
| --- | ---: | ---: | ---: |
| All 103 internal comparisons | 5.74 dB | 4.98 dB | 4.72 dB |
| 24 strong attacks | 7.97 dB | 8.96 dB | 8.33 dB |

The family-balanced correlation was 0.254. Three of five checks passed. The strong subset regressed against the unchanged value, as did four families individually. The estimate stays out of the speech loss. This small training screen measures a target prediction, with no synthesized candidate and no independent evaluation. More context about voiced transitions and consonant class may help explain the difference.

### Acoustic context and training transfer

The transition archive adds 40 ms windows on both sides of each of the 102 supervised CTC starts, 18 initial and 84 internal. The dictionary gives 39 stops, 29 fricatives, 15 approximants, 14 vowels and four nasals. One ambiguous pronunciation remains unknown. Periodicity, energy share in the 250–1200 Hz band and spectral tilt describe the signal. Neither the dictionary nor those measurements establish a phonetic boundary. Both builds reproduced the same 32 member hashes including the 28 original members.

Of 582 human training takes, 62 lacked a Whisper result, 386 lacked a fully matched native transcript and 23 more lacked a fully matched human transcript. The 111 remaining readings yielded 639 matched internal positions across 22 scripts, representing 133 distinct word positions and seven styles including default delivery. The provider comparisons cover 103 readings of 46 positions from ten families. The learner used only original native features and sound classes as predictors. Weights were split equally between sources for the mixed arm, then by family, position and variant. Each test omitted the complete provider family. The human-only fit used no provider targets. All rows remain training diagnostics.

| Provider prediction | All 103 MAE | Strong 24 MAE | Regressing families |
| --- | ---: | ---: | ---: |
| Unchanged native | 5.74 dB | 7.97 dB | — |
| Context from both sources | 4.41 dB | 8.80 dB | 4/10 |
| Context from humans | 4.12 dB | 8.13 dB | 3/10 |
| Human interval | 4.12 dB | 8.23 dB | 3/10 |

Both context models passed 3/5. Human deliveries at the same word position varied by a median range of 7.19 dB. The human point predictor reduced the family-weighted spread of provider prominence from 6.06 to 3.14 dB and estimated the strongest subset at 10.32 dB against 18.07 dB measured. We then estimated the central half of held-script human residuals, −3.86 to +2.07 dB relative to the point prediction. The interval left 44/103 provider observations unchanged. Inner human folds fitted the range without the outer test script. On 639 outer test observations the error improved from 6.37 to 5.18 dB, including 9.67 to 8.73 dB on the 163 strongest. It still missed three human families and the 5.07 dB constant baseline. The registered interval screen passed 6/8. Strong provider examples and three provider families regressed. None of the targets were added to synthesis.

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

## What the individual recordings sound like

One model listening pass covered the 23 unique ElevenLabs originals in shuffled order. The reviewer had seen the inventory and previewed a breathy take. The archive includes the observations separately from generation intent and acoustic measurements. No human or independent preference ratings were collected in this pass.

Eight takes had distinct breaths, seven had breathy phonation, three sounded whispered, two had tight or pressed delivery, one had a voiced hesitation and one had a chuckle. Features can overlap. "Wait. You're safe" has a conspicuous intake between the phrases. "Please don't wake them" has air and consonants throughout. The two "Put it back on the table" takes illustrate a lower, tightly voiced request and a substantially more projected one. A model listener can flag these contrasts for review. It cannot establish that the intended strength was achieved.

Both builds of the extended archive reproduced the same SHA-256. All 88 content checks passed. All 77 original WAVs and eight source data files matched the preceding release byte for byte. All 57 word comparisons involving the three disputed provider takes retained zero pronunciation and attack weights.

## Repeated opening sound

Several plain native takes have a quick, vowel-like sound before the first word. It occurs before "Someone", "Wait", "Was" and "The bus". With the duration candidate, "Wait" still ends in several separated hiss-like bursts. The spoken "corner" is followed by a short buzz. The intentional laugh before "The puppy" has a much harsher rasp immediately before speech begins. These are observations from original-level generated files.

The CPU analysis used 122 native captures, including two identical controls retained by ID and counted once per waveform. The 120 distinct native recordings comprised 46 plain, 34 marked, four explicit opening events and 36 plain at flow temperature 0.15. The two reference voices contributed 11 and 12 recordings. Pairs below have different first words. Recordings recur across pairs, so pair counts are descriptive.

| Group | Pairs | First Talker cosine | Second Talker cosine | PCM at 0 ms | PCM at 160 ms | PCM at first energy crossing |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Plain | 950 | 0.908 | 0.395 | 0.471 | −0.002 | 0.412 |
| Marked | 449 | 0.888 | 0.410 | 0.532 | −0.001 | 0.530 |
| Opening event | 3 | 0.906 | 0.751 | 0.160 | 0.009 | 0.160 |
| Plain at 0.15 | 608 | 0.886 | 0.444 | 0.417 | −0.002 | 0.238 |
| Jessica | 53 | — | — | 0.077 | 0.010 | 0.010 |
| George | 63 | — | — | 0.036 | 0.003 | −0.006 |

Values are medians. PCM columns give 40 ms sample correlations. The first reference windows were very quiet at −84.80 and −83.22 dBFS versus −28.78 dBFS on native plain. The median first energy crossings were 105, 102.5 and 0 ms respectively. All 46 plain native cases still pointed to token zero on the second frame. The shared pattern weakens while the text position is unchanged. A shared start vector, the acoustic decoder and its conditioning remain possible contributors. Check them with controlled replay before changing training or removing signal. This observation concerns utterance starts. It cannot explain every internal consonant or chunk boundary.

## Final-word timing experiments

Both models used 93 native and human training pairs from 12 speakers and 15 validation pairs from three separate speakers. The base archive excluded 58 cases without final-word timing support. The target time is the native word end plus the remaining duration in the corresponding human recording. The binary classifier predicts readiness. The ridge fit predicts signed time past that target in average Talker steps. Each recording has equal total weight. The threshold exceeds every early score from the training folds and full fit. Both models read only completed frames, token age and cursor state, and leave intentional closing cues untouched. They can change advance probabilities on the final lexical token and punctuation. They have no audio trimming step.

The diagnostic replay used the isolated original Talker, an A100 80 GB PCIe on GPU 2, the pinned voice and full text through scheduled 24 kHz mono PCM16. It used 68 previously opened cue cases and 18 texts from the synthetic training archive. All 86 were excluded from both timing fits. Each comparison rendered 258 waveforms at stock, zero and full strength, with 92 unique waveforms for CTC and Whisper. This is a component test. No deployed microphone, speaker or blinded preference claim follows.

The binary model fired on 7/93 speaker-fold examples and 1/15 validation examples with no premature activation. Its sole validation activation was 1.92 seconds late. The duration fit reached 10/93 and 2/15 and fired 40 and 360 ms late on the two validation examples. Neither activated before the reference deadline.

| Check | Stock | Binary readiness | Signed duration |
| --- | ---: | ---: | ---: |
| CTC word edits out of 814 | 82 | 80 | 78 |
| Whisper word edits out of 814 | 35 | 31 | 31 |
| Supported unmarked endpoints out of 59 | 39 | 38 | 38 |
| Active seconds on the 38 jointly supported endings | 17.20 | 11.10 | 5.64 |
| More than 0.50 active seconds on supported endings | 6 | 5 | 1 |
| Unmarked holds of 20 or more steps | 7 | 1 | 0 |
| Diagnostic checks passed | — | 8/11 | 9/11 |

The two models changed eight recordings apiece. All 86 zero controls, 86 archived stock waveforms and 27 intentional closing cues matched exactly in each comparison. Neither recognizer found an individual word regression. After a 250 ms guard, 0.84 active seconds remained on "Wait. You're safe" for signed duration. Its 67.2% reduction in aggregate paired activity includes other recordings where shorter noise is still audible.

Both candidates lost timing support on "I folded a paper crane" despite two exact transcripts and a supported final word. The CTC span of the initial "I" went from 120–160 ms to 140–160 ms. The second span falls below the frozen 40 ms minimum. Keep that miss visible. A lost alignment alone cannot establish word loss. Neither candidate qualifies for deployment.

## Learning the first speech code

The CPU tokenizer extracted full 25 Hz speech-code sequences for all 23 synthetic recordings. This step used no provider speaker embeddings. All 21 supported first words had a Whisper left boundary of zero, so requiring both independent left edges to exceed the first 40 ms admitted zero examples. The revised training rule uses the existing intersection of CTC and Whisper, requires both transcripts to match and checks that every 5 ms bin in the first 40 ms is at or below −50 dBFS. Sixteen recordings qualified, seven from George and nine from Jessica. The target distribution gives equal weight to both speakers, then to each family and then to each variant. The evaluation thresholds remained fixed.

The model learned a 5,120-element offset to the first Talker vector at the frozen E2 speech adapter. Training used 80 Adam steps on 40 text-matched native references from one group of the cadence archive. We tested the frozen result on a second group of 32 different texts. Neither group shared text with the prior 86-case diagnostic panel. The 18 texts used in the provider training data stayed out of the new 68-case comparison.

On the 32 validation scripts, 31 initial codes were in the quiet reference set after training, compared with none before. However, 57 of the next 224 hard code choices changed. The loss on later codes and continuous residuals did not fully protect those outputs. We therefore tested the full offset alongside the preregistered primary arm that uses only its first two 20 ms conditioning columns. The remaining columns in the primary arm come from the original adapter. The decoder can propagate the change into later speech.

Rendering used the same A100 80 GB PCIe, original voice, saved text-conditioned Talker frames, native adapter windows, two-step cached E2 flow and scheduled HiFT through 24 kHz mono PCM16. No sample trimming, gain change or replacement samples were applied. An explicit nonverbal event at the start bypassed the offset. Its unchanged audio checks the bypass only.

On 28 distinct plain texts, the original median opening was −29.36 dBFS. The full offset reached −31.23 and the localized version −30.59, both short of a 6 dB reduction. Median 40 ms sample correlation on 318 pairs with different first words rose from 0.491 to 0.622 and 0.581 respectively. The registered target was at most half the original correlation. I could still hear a short vowel-like pickup before the initial consonants in "The canvas" and "Small crates" on all three versions.

Both experimental arms passed five of nine checks. All 68 archived waveforms and all 68 zero-strength controls were identical. All four explicitly marked openings remained unchanged. Chromium 151 verified 204 WAV durations and hashes in the full comparison. The registration rejected both candidates.

| Metric | Stock | Full vector | First 40 ms |
| --- | ---: | ---: | ---: |
| CTC edits over 703 words | 70 | 68 | 67 |
| Whisper edits over 703 words | 29 | 24 | 25 |
| First words with timing support out of 68 | 47 | 44 | 44 |
| First and last words supported out of 68 | 40 | 39 | 38 |
| New first-word timing misses | — | 4 | 4 |
| Individual CTC regressions | — | 5 | 3 |
| Individual Whisper regressions | — | 3 | 4 |

Both interventions gained one first-word anchor and lost four others. On 36 paired endpoint measurements for the full vector and 37 for the localized arm, none added 200 ms or more of trailing activity. Four previously measurable endpoint pairs lost support for the full vector, and three lost support for the localized arm. The first scoring command rejected both new arm names before transcription. Scoring resumed after verifying arm membership against the pinned manifest. The audio and metric thresholds stayed fixed.

The updated training package includes all 1,344 speech tokens and the acceptance or exclusion of each opening in `codec/codes.json`. The 91 files passed SHA-256 verification. An independent second build produced an identical archive. The previous 77 original recordings and 10 source data files remained unchanged.

## Separating first-block flow noise

We repeated all 28 distinct plain texts at four shared positions in the native noise table. Each alternate run copied one block of 16 noise columns into the initial decoder position only. Later noise positions, coefficients, voice prompt, projected speech conditioning, waveform schedule and seed stayed fixed. The zero offset reproduced every original waveform. All 112 renders retained their original duration. The nonzero offsets reuse noise that can recur later in the recording, so the comparison concerns the initial sound only.

| Noise offset in mel frames | Opening dBFS | PCM correlation | First pitch estimate above 10 Hz | Median first pitch estimate |
| ---: | ---: | ---: | ---: | ---: |
| 0 | −29.36 | 0.491 | 27/28 | 167 Hz |
| 16 | −28.51 | 0.415 | 28/28 | 271 Hz |
| 32 | −28.85 | 0.482 | 28/28 | 428 Hz |
| 48 | −29.78 | 0.333 | 27/28 | 223 Hz |

These estimates come from the frozen vocoder pitch predictor before waveform synthesis. They do not establish a listener's perceived pitch. All four settings had a median energy crossing at zero and an audible pickup in "Small crates". Flow initialization affects pitch and phase. Varying it alone left the recurring opening intact. Continue with direct acoustic supervision through the decoder and check first-word support, quiet consonants and explicit opening sounds. No provider identity, noise position or experimental offset has been deployed.

## Direct training through streaming HiFT

Two small models learned to adjust only the first two 20 ms mel frames, using the start of the first block already available to the renderer. The level target was the loudest 40 ms opening among the 16 admitted quiet provider takes, −59.44 dBFS. Both losses also guarded waveform energy and spectrum from 60 ms onward. The registered joint model added a penalty on early predicted pitch and protected later pitch. The excitation followed the native forward calculation with its gradient stopped. The mel decoder and direct pitch loss carried gradients. The Talker, decoder and vocoder weights stayed frozen.

On a shared NVIDIA A100 80 GB PCIe, the differentiable first-window path reproduced all 72 original windows exactly before optimization. Both models used the same batches, with 100 updates of eight examples each from 40 distinct scripts. On the 32 separate validation scripts the first 40 ms median fell from −27.75 to −63.95 dBFS for level alone and −61.44 for joint. In the rest of the first block after 60 ms the average absolute shift in predicted pitch was 44.39 Hz for level and 18.22 Hz for joint. Unchanged later mel inputs do not guarantee identical later audio.

The registered replay started from stored default-voice Talker frames and ended at original 24 kHz mono PCM16 after scheduled E2 and HiFT. It covered 68 previously opened English readings. Stock and zero controls matched 68/68 and all four explicit nonverbal openings stayed byte-identical. The level and correlation measurements used 28 distinct plain readings and 318 different-first-word pairs. The recognition counts include all 68 readings and 703 reference words.

| Measure | Original | Level only | Level and pitch |
| --- | ---: | ---: | ---: |
| Median opening level at 0–40 ms | −29.36 dBFS | −64.43 dBFS | −60.39 dBFS |
| Median level at 40–80 ms | −35.42 dBFS | −38.66 dBFS | −36.76 dBFS |
| Median normalized correlation at 0–40 ms | 0.491 | 0.700 | 0.567 |
| Supported first words | 47 | 42 | 43 |
| Supported start and end | 40 | 36 | 37 |
| CTC edits | 70 | 68 | 71 |
| Whisper edits | 29 | 18 | 17 |
| Readings with more edits on either clock | — | 8 | 9 |
| Passed checks | — | 6/9 | 5/9 |

**Hold both models.** The primary joint model reduced the opening level by 31.03 dB, while normalized correlation exceeded the 0.245 ceiling. Even a very quiet signal can remain correlated. The first-word timing losses included three readings of “I” that both recognizers still identified, with CTC support shortened from 40 to 20 ms. The other lost the CTC anchor for “the.” No new 200 ms tail occurred among the 36 comparable joint readings or the 35 level-only readings. This check cannot exclude damage in the unpaired readings.

Model listening covered original and joint audio for all 28 distinct plain openings, with condition names visible. The recurring vowel before “Small crates” and “Someone moved” became much fainter. Some onsets retained a tick. Both versions contained a repeating rasp after “again,” a thump after “work” and an extra chuckle after “meeting.” Chromium verified 204 WAV hashes and durations. Human ratings, live devices and independent scripts remain open. No weights were deployed.

## Preserving the original excitation

**Keep the pitch path isolated in future opening experiments. Hold both current models.** A 40 ms mel correction altered the predicted fundamental frequency and its accumulated phase. On both prior fits the median last differing sample was at 3.646 seconds and the median share of changed samples after 500 ms was 94.24% across the 64 unmarked openings. Sample differences can result from phase alone and do not establish the duration of an audible defect.

In a second scheduled replay, the pitch predictor read the original first two mel frames in each window containing them. The decoder received the same learned mels as before. All four arms retained the same Talker frames, voice, timestamps, weights, noise source and decoder schedule on GPU 2, an NVIDIA A100 80 GB PCIe. We compared the complete pitch and excitation fingerprints and the original 24 kHz PCM16 WAV samples from 500 ms onward. Both controls matched for every reading. The joint correction's last sample difference was between 450.0 and 462.8 ms, median 458.0 ms, across the 64 unmarked openings.

| Measure | Stock | Level | Joint |
| --- | ---: | ---: | ---: |
| Original and zero strength, exact control counts | 68/68 | — | — |
| Identical pitch and excitation | 68/68 | 68/68 | 68/68 |
| Identical PCM from 500 ms | 68/68 | 68/68 | 68/68 |
| Distinct plain readings, median opening level | −29.36 dBFS | −64.72 dBFS | −61.20 dBFS |
| Opening correlation over 318 pairs | 0.491 | 0.730 | 0.609 |
| First-word timing support | 47/68 | 42/68 | 43/68 |
| Supported first and last words | 40/68 | 36/68 | 37/68 |
| CTC edits over 703 reference words | 70 | 72 | 73 |
| Whisper edits over 703 reference words | 29 | 17 | 16 |
| Individual readings with more edits | — | 6 | 5 |
| Original checks passed | — | 5/9 | 5/9 |
| Including the two new waveform checks | — | 7/11 | 7/11 |

The primary joint arm lost five timing anchors and gained one. Three “I” intervals narrowed to 20 ms. For “The handle” the CTC posterior went from 0.726 to 0.662, below the 0.70 requirement. For “The drawer” CTC omitted the article and Whisper kept it. Model listening still found the initial word audible in the reviewed “I,” “The handle” and “The drawer” examples. Treat recognition changes as evidence to investigate, including mismatches such as “lane” becoming “line.” No new 200 ms tail appeared on the 35 jointly comparable cases. The unchanged later samples preserve the late noise that was already present. The first scoring supervisor terminated with signal 15 at 9/68 per Whisper arm. After confirming the workers had stopped, the two-worker-per-arm retry completed from scratch. Chromium 151 verified all 204 comparison WAVs.

In a descriptive check of the 28 distinct plain readings, 21 had original first-word support and 19 had a supported start at or beyond 100 ms. For those 19, every learned first 40 ms stayed at or below −50 dBFS in every 5 ms bin. All 19 exceeded that level in the following 40 ms. The joint median climbed from −51.2 dBFS at 40–45 ms to −33.3 dBFS at 55–60 ms. Model listening of those labeled pairs found a faint leading sound before “Our” and “I,” with intact consonant attacks in “Small” and “Put.” The CTC start can lag an actual consonant. These observations do not justify muting the whole interval.

### Source attribution

On the same 28 plain recordings, isolate the inputs to the vocoder's learned source projection. The 224 diagnostic first-window calls included 56 exact original controls. Removing both inputs leaves the projection bias and the mel-conditioned decoder active. The table gives the median level and normalized correlation over the first 40 ms.

| Inputs to the projection | Original level | Original correlation | Joint level | Joint correlation |
| --- | ---: | ---: | ---: | ---: |
| Both | −29.36 dBFS | 0.491 | −61.20 dBFS | 0.609 |
| Harmonics only | −29.35 dBFS | 0.496 | −61.22 dBFS | 0.605 |
| Noise only | −29.29 dBFS | 0.610 | −61.46 dBFS | 0.556 |
| Neither | −29.29 dBFS | 0.610 | −61.46 dBFS | 0.546 |

The repeated signal survives removal of both components. The next comparison should separate shared initial mel structure from a response intrinsic to decoder startup, then examine the 40–80 ms rise against the independently timed human consonants. Keep the original pitch route, exact later-waveform requirement and all word checks. No source removal is proposed for playback.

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
| `eleven-delivery-labels.gt6qLj` | `eleven-phosphor-reviewed.tar.gz`, SHA-256 `31e8be8e9c60fb72ac48ddad962e2a49cad8f36750713497d871414515ae3cfe` |
| `e2-opening-frames.leSeVT` | `frames-aligned.json`, SHA-256 `e717f51c63ac51514607b4b6fbe6f875b192b6de81a8fc463dcd8d5585a77b69` |
| `e2-opening-intervention.EJvYki` | `eleven-phosphor-codes.tar.gz`, SHA-256 `e3433922ff17984a126e887253af795b9efa9e37d0757800d362fb3a72922f6e` |
| `e2-opening-intervention.EJvYki` | `plan.json`, `metrics.txt`, `fit/fit.json`, `decision.json`, `report/index.html`. Decision SHA-256 `be87615dcb2d3787ec480fb3aa0c1ddb0e779a290bdeeb15209e6ca9448551fe` |
| `e2-opening-acoustics.5pum3Z` | `eleven-v4-boundaries.tar.gz`, SHA-256 `e5ea6093bfd241a63f5a066bd5751204fb2c27431e3ea15c4e811ec26c40e4d4` |
| `e2-opening-acoustics.5pum3Z` | `pair-boundaries.json`, SHA-256 `48f3e62ca40571d10fda99e247567c218c2898aa5c12d0d3b2063db164bb6aa3` |
| `e2-opening-acoustics.5pum3Z` | `target-plan.json`, `target-repro.json`, SHA-256 of the replayed target fit `66b45a3b70fcf73da8497358e6312e019e9767c8e59e0796371e65ab7ea57e2e` |
| `e2-opening-acoustics.5pum3Z` | `plan.json`, SHA-256 `3f34a618c4c6edf212fad47ce2d049502eb5540e1c95a4d8e1ef1420593ab191` |
| `e2-opening-acoustics.5pum3Z` | `registration.sha256`, `fit/fit.json`, `diagnostic.json`, `listening.json`, `report/index.html` and `decision.json`, decision SHA-256 `72af96d206fee8bfd66a575c5a6fa4e0e5c4e3e0eea4bb1587aa9f013243bc6e` |
| `e2-transition-context.z6vXhz` | `eleven-v4-transitions.tar.gz`, SHA-256 `fec5421e5befe284f59a9200558b7d43e00efeb81d795009d276d6176ddf46e9` |
| `e2-transition-context.z6vXhz` | `inputs.json`, `plan.json`, `labels.json`, `fit.json`, `interval-plan.json`, `interval.json`. Interval SHA-256 `f6cd274afc2721d697b4a0df43b4b33fc1013032c561f38dcf325fcac018d762` |
| `e2-transition-context.z6vXhz/carry` | `source-plan.json`, `probe/windows.npz`, `probe/summary.json`, summary SHA-256 `04f6cecb44768a71db72d93ebdc6f9e576b745d1937222abc2d2e6ddfc9dc558` |
| `e2-transition-context.z6vXhz/carry` | `excitation-plan.json`, `replay/renders.json`, `early.json`, `listening.json`, `report/index.html` and `decision.json`, decision SHA-256 `d966ab47d38d3b289388af34da25b223532f0220b8db65b51cec911c42fcc875` |
| `e2-opening-flow.9EsojF` | `flow/renders.json`, SHA-256 `bc9811969992247242b84390877cb7f7bdacb3544655e45656e76162171ec88a` |
| `terminal-readiness.ZAi7PG` | Binary fit, `pinned/`, `score/endings.json`, `confirmed/report/index.html` |
| `terminal-duration.DbAf87` | Signed duration fit, `pinned/`, `score/endings.json`, `confirmed/report/index.html` |
| `punctuation-advance.g7oIl2` | Prior stock and candidate timing, archived token traces and full 68-take comparison |

The provider archive and combined 86-entry checksum manifest reproduced byte for byte. Both completion decisions reproduced byte for byte. Chromium 151 checked 172 WAV hashes and durations per confirmed report. Resolve the remaining noise against independently timed speech and late-token evidence. Preserve intentional closing sounds and protect complete final words. Evaluate the opening separately from internal pulse suppression. Keep enrolled voice, held text, blinded ratings and physical microphone-to-speaker checks separate from archived-frame replay.
