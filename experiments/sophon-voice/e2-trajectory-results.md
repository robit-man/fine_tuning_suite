# E2 speech attack experiments · 15 December 2026

**Decision** — Hold the experimental corrections. Carrying four frames of history reduced the repeated high-frequency peak while preserving more speech level. New peaks and individual transcription misses remain. A small synthetic training corpus changed the balance between these metrics without establishing an advantage over the history model.

The latest [first-sound model](#training-through-the-first-vowel) and [ending model](#measuring-decoder-lead) each passed 9/11 full-speech checks. The [synthetic word endings](#synthetic-word-endings) archive includes all earlier annotations, with a separate CSV index in the receipt directory.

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

The repeated signal survives removal of both components. Keep the original pitch route, exact later-waveform requirement and all word checks. No source removal is proposed for playback.

## First-word transitions and residual sound

**Hold all candidates.** The new portable archive is `e2-learned-rise.JJu0dk/eleven-v4-rise.tar.gz`. It contains 23 original ElevenLabs training WAVs totaling 53.76 seconds, two speakers, 18 script families and 15 requested styles. The delivery observations remain separate from the requested controls. Human ratings are absent. There are 130 word records, including 102 eligible for supervised transition training. The provider balance at 05:56 PST was 14 characters. The shortest of the 33 pending requests required 24.

The archive adds 16 consecutive 5 ms measurements per recording. Each contains linear energy, six spectral powers and explicit exclusion reasons. The first-word guard starts 20 ms before the first supported word. Sixteen recordings contributed 221 of the 368 possible bins. All 16 contributed through 40 ms and 11 through 80 ms. All seven excluded recordings and all earlier annotations remain available. Both archive builds produced the same bytes and all targets matched the training receipt.

### Decoder startup

The diagnostic used the pinned original voice, scheduled Talker frames, E2 and streaming HiFT on a shared NVIDIA A100 80 GB PCIe. It measured the first emitted 24 kHz PCM16 window. Each of 28 distinct plain readings had six feature conditions and three histories, for 504 windows. All 56 original and previously trained controls matched exactly. Every comparison retained the same excitation from sample zero. The extra history existed only inside this diagnostic.

| Incoming features | Preceding history | 0–40 ms median dBFS | 40–80 ms median dBFS |
| --- | --- | ---: | ---: |
| Original | None | −29.36 | −35.42 |
| Original | 800 ms of silence features | −33.08 | −36.26 |
| Previous two-frame fit | None | −61.20 | −36.95 |
| Measured quiet median for two frames | None | −110.59 | −40.34 |
| Measured quiet median for three frames | None | −97.88 | −84.27 |

Prior history alone left a strong pickup. Changing the initial features had a larger effect. The two-frame quiet control had zero supported first-window correlation pairs. The three-frame control had 271 of 318. Neither qualifies as a correction. Silence features throughout the block gave no measurable first-window signal. The earliest aligned native training word began at 60 ms. Human speech can also have meaningful energy before its alignment.

### Learned energy and spectral targets

Two three-frame models trained for 160 updates with 40 native scripts and 16 verified quiet targets. Validation used 32 other scripts with a different human reference speaker. All 72 original first windows reproduced exactly. Only the acoustic decoder received changed mels. The original pitch path and source were preserved. The full diagnostic used the same A100, stored default-voice Talker frames and scheduled decoding through complete original-level PCM16 WAVs. No live latency or microphone measurements were made.

| Measure | Original | Energy only | Energy and spectrum |
| --- | ---: | ---: | ---: |
| Median 0–40 ms level in dBFS | −29.36 | −65.06 | −67.44 |
| Median 40–80 ms level in dBFS | −35.42 | −62.06 | −63.48 |
| Median normalized 0–40 ms correlation, 318 pairs | 0.491 | 0.843 | 0.580 |
| Largest 5 ms rise at 80 ms among 28 plain readings | 3 | 15 | 22 |
| Median largest rise between 35 and 110 ms in dB | 7.83 | 20.53 | 19.71 |
| Supported first words out of 68 | 47 | 43 | 45 |
| Supported starts and ends out of 68 | 40 | 37 | 39 |
| CTC edits out of 703 words | 70 | 68 | 68 |
| Whisper edits out of 703 words | 29 | 15 | 15 |
| Cases with more edits on either recognizer | — | 4 | 5 |
| Gates passed | — | 8/11 | 8/11 |

All 68 stock and zero controls, four explicit opening events, pitch and excitation traces and every sample from 500 ms onward matched the original. Chromium verified the durations and digests of all 204 report tracks. The primary model missed the correlation ceiling of 0.245, lost first-word support on the medial sigh and paper-crane terminal laugh, and increased individual edits. One CTC output lost “The” before “drawer”. The other changes included “bus” becoming “buss” and “drawer” becoming “draw”. Automatic edits and alignment losses need separate listening review.

Model listening covered the 28 complete plain primary recordings at original level with conditions visible. The repeated extra vowel before “Small crates” and “Someone” was much less prominent. The consonant could still enter abruptly. A low buzz was audible in several pauses. Separate raspy pulses followed “again”, flutter and a partial syllable followed “corner”, and chuckling sounds followed “meeting”. These later portions are byte-identical to stock. Keep pause noise and unfinished utterances separate from the opening loss.

### Why a quieter start still needs validation

The first 40 ms were mean-centered and decomposed with a rectangular DFT at 25 Hz resolution. Band contributions sum to the **mean** pair correlation. The registered decision still uses the median. Of the original mean of 0.483, the 250–1000 Hz band contributed 0.382. For the primary fit the band contributed 0.281 of 0.581. The largest positive bin moved from 425 to 900 Hz. Mean shared power across all bands fell from 0.0006062 to 0.000000116 in full-scale squared units. Normalization can give a large correlation for a very quiet waveform. It cannot establish audibility on its own.

The 16 synthetic quiet references had mean correlation 0.043 over 117 pairs. Matched human training openings had mean 0.99999 across 769 pairs, almost entirely below 250 Hz. The human validation group had mean 0.157 across 484 pairs. Keep the human recordings for timing around aligned speech. Treat their opening backgrounds as potentially shared across takes.

### Matched motion and spectral follow-ups

The first motion attempt stopped before optimization because the interpolation omitted one interior point. A CPU regression reproduced it. The retry covered all nine allowed guard lengths. Both experiments completed 200 updates each on the same A100. The second started from the first experiment's primary model. Both used the same train and validation split, source and first-window reconstruction checks. Measurements below cover the batched validation decoder, with opening correlation on PCM16 and levels on the gain-adjusted float output. No full replay was admitted.

| Validation on 32 recordings | 0–40 ms dBFS | Median correlation, 484 pairs | Most common rise time, count | Median rise dB | Protected energy MAE dB | Checks |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Original | −27.75 | 0.426 | 6 | 7.08 | 0.00 | — |
| Matched energy | −65.24 | 0.609 | 9 | 7.99 | 1.54 | 4/5 |
| Matched energy and motion | −67.56 | 0.780 | 6 | 6.81 | 1.56 | 4/5 |
| Motion plus log-averaged provider levels | −80.88 | 0.723 | 10 | 9.66 | 1.62 | 4/5 |
| Motion plus levels and 48 spectral bands | −83.00 | 0.715 | 10 | 10.84 | 1.64 | 3/5 |

The motion objective distributed the rises over time. All four candidates missed the 0.213 correlation ceiling. The final spectral model also missed the 10.08 dB rise limit. Preserve the controls when testing how much independent variation reaches the first decoder frames and the gaps between words.

## Native pauses and short low-frequency sounds

**Hold the correction.** The primary model improved 20 of 56 eligible pause sites across two groups. It left most targets untouched, and two additional Whisper edits on the final scripts failed the word checks. These recordings were used in older experiments. The final 32 were reserved for this comparison only. They cannot qualify independent performance or a live device.

The original scheduled Talker, E2 and HiFT reproduced all 128 archived English training and diagnostic recordings exactly. On the 64 fitting scripts, the median 25–125 Hz level at 538 supported gap centers was −41.32 dBFS. On the 32 validation scripts it was −41.11 dBFS. Across 520 separate human reference recordings, 143 contributed 2,188 centers from 164 pauses, with a median of −60.14 dBFS. These groups have different texts and speakers. The value is a training reference, and the difference alone cannot identify an audible defect.

The first two detectors missed the 25% coverage requirement. With acoustic and conditioning features the causal network reached 7/31 sites, and three extra mel frames reached 4/31. A 96-tree classifier using acoustic history, text position, movement and nearby punctuation reached 22/64 sites in training cross-validation and 11/31 on validation. Its acoustic comparison reached 3/31 on validation. Every replay checked the detector inputs against the available acoustic prefix at each call.

Two residual models trained for 120 updates on 85 native windows with 366 selected training targets. The loss used the human low-band reference and protected speech and upper frequencies through the frozen decoder. Training used the original pitch path and excitation. It changed the lowest three mel channels for the primary comparison and eight for the secondary one. All original and zero-strength WAVs matched. Native timing, pitch and excitation were checked on all four arms. The WAVs have no postprocessing.

| Primary measurement | Validation | Final |
| --- | ---: | ---: |
| Scripts with no correction | 19/32 | 21/32 |
| Selected speech frames | 4/10,013 | 2/10,256 |
| Selected frames outside gaps | 11/10,972 | 19/11,506 |
| Eligible centers selected | 30/227 | 23/151 |
| Sites with a selected center at least 3 dB quieter | 11/31 | 9/25 |
| Median 25–125 Hz reduction on selected targets | 19.38 dB | 25.16 dB |
| Median reduction on all targets | 0 dB | 0 dB |
| Interior frames at least 3 dB louder | 1/334 | 1/216 |
| 99th percentile absolute change in speech band | 0.036 dB | 0.012 dB |
| Largest active speech loss | 4.38 dB | 5.63 dB |
| CPU Whisper edits, original to primary | 10 → 10 / 707 | 35 → 37 / 704 |
| CPU CTC edits, original to primary | 38 → 38 / 707 | 59 → 59 / 704 |

Active speech means a marked speech frame measuring at least −50 dBFS in 150–4,000 Hz before correction. Both widths passed the seven acoustic checks on both groups. The additional aggregate and individual content checks passed on validation and failed on the final scripts. Whisper changed the initial words on list 01 and its reading of “envelopes” on list 03 for both models. The eight-band model also increased CTC errors to 60 on list 04. Across 256 recognizer comparisons, 15 transcripts changed, covering 17 differing spans. **Every differing span had identical PCM**, including the preceding and following 100 ms where available. Whole-utterance recognition varied with surrounding audio. Preserve the failures and the exact waveform evidence together.

In a targeted nonblind model listening pass on five original-level pairs, the low sound after “focus” diminished. The pulse after “blanket” remained, with identical samples from 4.30 to 4.74 s and a 75 Hz peak at 4.47 s. After “wall” the highest low-band frame in the reviewed interval fell from −31.29 to −36.36 dBFS. Short initial voiced fragments remain audible. These are model impressions without a physical speaker check or human preference ratings. Improving the pause detector alone leaves the initial and internal word attacks open.

### Increasing coverage within the streaming schedule

The next detector screen required at least half the eligible sites and one quarter of target frames on both out-of-fold training predictions and validation. It preserved the 0.1% speech and 0.5% non-gap limits. This is a new screen for the next experiment. The original scores above are unchanged.

`fit_pause_window.py` bounds each spectral observation by the first mel prefix that reaches the vocoder for that frame. It verified every prefix, including repeated finalization calls. On the 64 fitting scripts, 1,411 of 23,266 positions had no additional frame available. Neither variant met the new requirements.

| Detector | Training sites | Training frames | Validation sites | Validation frames | Validation speech flags |
| --- | ---: | ---: | ---: | ---: | ---: |
| Earlier text and acoustic history | 22/64 | 47/366 | 11/31 | 30/227 | 4/10,013 |
| Trailing spectrum | 27/64 | 75/366 | 18/31 | 50/227 | 15/10,013 |
| Available spectrum | 23/64 | 63/366 | 16/31 | 44/227 | 9/10,013 |

`fit_pause_support.py` also learned a detector for all supported gaps. Its primary score was the geometric mean of the target and gap probabilities. Across four training folds it reached 25/64 sites and 68/366 frames. The gap-only comparison reached 29/64 sites and 85/366 frames. Both flagged 10/20,715 speech frames. Neither qualified to open validation. Neither follow-up used the final scripts or produced a release candidate.

An initial reproducibility check stopped before validation. With identical exported trees, applying a cutoff of 0.8399549824086724 to predictions summed in tree order selected 91 frames versus the earlier 90. The same calibration procedure in fixed order produced 0.8399549824086725 and restored all prior counts. Both trainers now sum in tree order. The support comparison requires exact reproduction of the calibrated threshold, weights and out-of-fold counts. Preserve the failed attempt in `support-first/` and the comparison in `support/calibration.json`. Use `window-plan.json` and `ordered/fit.json` for the fixed-order parent. Pass the latter as `--parent-fit` with `support-ordered-plan.json`.

### Synthetic pause labels and collection coverage

The new archive preserves all 23 ElevenLabs training WAVs and earlier annotations. Its two recognizer clocks describe all 107 adjacent word pairs. The 2,688 complete 20 ms frames include 2,039 protected speech frames, 175 interiors, 16 margins and 458 ungraded frames. Seven of eight interior sites have exact transcripts, leaving 167 frames for weak timing supervision. Preserve intentional breaths, laughter and other vocal events. The native pause model above used the separate human reference and native fitting audio.

At 06:38 PST on December 15 the provider reported 14 characters available. The 33 outstanding requests need an estimated 1,593 characters. A separate registration contains 160 additional requests across 16 new English scripts and two training voices. Each of the 16 directions appears at two strengths, initially in one script and internally in another. The 32 plain readings provide matched references. Each position uses a different text, so position and text effects cannot be separated within a single direction. These are design labels. No new recordings from that registration are included. Its estimated character count is 9,242.

### Training against real pause selections

The earlier gap and target detector located 25/64 training sites but captured the loudest eligible frame at only 10. It marked 68/366 targets, including 7/88 after sentences, 22/98 after clauses, 39/179 in lists and 0/1 in continuous speech. All ten speech flags were inside Whisper timing alone. An auxiliary phone recognizer had a nonblank peak of at least 0.5 within 40 ms of 3/10 flags and 48/366 targets. Either original word recognizer still protects speech.

The new detector uses text movement relative to punctuation and the spectrum available when each frame first reaches the decoder. Each of four folds excluded whole scripts. Training placed less weight on positive gap frames near speech. The primary detected 33/64 sites and 96/366 target frames in these unseen folds. It flagged 10/20,715 speech frames and 46/22,575 outside the gaps. The correction trained on the 181 predictions, including detector mistakes.

On 32 validation scripts, the frozen primary marked 147 frames, including 67/227 targets at 20/31 sites, 9/10,013 speech frames and 40/10,972 outside gaps. These categories can overlap. The uniform comparison found 19 sites and 63 targets but exceeded the speech limit with 12 flags. The earlier detector found 11 sites and 30 targets. The new minimums are half of sites and one quarter of target frames. At least half the sites must also have a selected target fall by 3 dB or more.

All three experiments trained the lowest three mel channels as primary and eight as a comparison, with 120 updates per arm. They used the same original Sophon Talker, voice, decoder inputs and 55 training windows. All 96 original training and validation sources reproduced exactly before scoring. GPU replay used an A100 80 GB PCIe. The independent recognizers ran on CPU. Original and zero-correction controls matched, including pitch and excitation. Fourteen of 32 validation recordings were untouched.

| Validation method | Channels | Quieter site peaks | Median selected drop | Summed target power drop | Speech change p99 | Worst active loss | CTC edits | Checks |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Isolated 320 ms | 3 | 9/31 | 14.94 dB | 0.79 dB | 0.31 dB | 6.23 dB | 37 | 9/10 |
| Isolated 320 ms | 8 | 11/31 | 16.36 dB | 1.20 dB | 0.44 dB | 10.37 dB | 39 | 7/10 |
| Adjacent outputs | 3 | 10/31 | 16.31 dB | 0.79 dB | 0.28 dB | 6.12 dB | 37 | 9/10 |
| Adjacent outputs | 8 | 10/31 | 16.07 dB | 0.94 dB | 0.27 dB | 4.92 dB | 38 | 10/10 |
| Relative waveform error | 3 | 10/31 | 13.18 dB | 0.61 dB | 0.18 dB | 3.15 dB | 38 | 10/10 |
| Relative waveform error | 8 | 10/31 | 15.11 dB | 0.83 dB | 0.26 dB | 5.66 dB | 37 | 10/10 |

Each arm improved at least one selected frame at 20/31 sites. A quieter site peak requires the maximum across all eligible frames at that site to fall by at least 3 dB. No site peak rose by that amount. Stock had 38 CTC edits. Whisper had 10 edits in every arm including stock, with 707 reference tokens for each recognizer. On list 04, some CTC readings changed from “sweet” to the reference “sweep.” The failed primary remained the decision arm even when the comparison passed.

The worst primary loss on clause 07 was outside the selection, 2.39 seconds into the recording. Reflected edges estimated 5.97 dB versus 6.23 dB on continuous audio. Training through three consecutive outputs reduced this to 6.12 dB. Of the lost 150–4,000 Hz power, 99.86% came from bins centered at 150–225 Hz. Total level there fell only 0.60 dB. The frequency breakdown reproduces the exact 40 ms guard across 8,892 active speech frames per arm. Spectral overlap prevents attributing those bins to a specific sound.

The third fit penalized the worst ratio of speech-band residual power to original speech-band power across protected frames, with a −55 dBFS denominator floor. This measures phase changes as well as level. It retained the 6 dB limit. The primary passed all validation checks at the cost of less total attenuation. Median reduction over **all** 227 targets was only 0.09 dB. Two of 334 gap interiors grew at least 3 dB louder.

Direct, nonblind model listening on clause 07 and list 04 still found a thud between “shoulder” and “patch,” an uneven rise on “morning” and an abrupt “crew.” The pause before “sweep” sounded softer. These observations cover four original-level files. Human listening and a live microphone-to-speaker test remain separate. Each of the first two primary fits changed 40 of 639 supported onset windows across 704 reference words on the fixed stock clock. The largest absolute 4–10 kHz peak change for the three-channel adjacent fit was 0.20 dB. A pause correction alone leaves the sharp starts unresolved.

### Transfer to the previously examined group

Of the three designated primary models, only the one with relative waveform error passed all ten validation checks. The prior final group has been used in earlier experiments. Treat its results as transfer evidence only. Both arms passed the eight acoustic checks on 32 more recordings. Seventeen recordings were unchanged. The detector flagged 6/10,256 speech frames and 40/11,506 outside gaps. It reached 47/151 eligible frames at 18/25 sites. The primary improved those 18 sites and lowered 8/25 site peaks by at least 3 dB. Summed target power fell 2.72 dB, the selected median fell 15.60 dB and the all-target median fell 0.35 dB. One of 216 gap interiors grew at least 3 dB louder. The worst active loss was 4.33 dB over 9,087 active frames. The comparison improved 10 peaks with a 3.91 dB worst active loss. Neither raised any eligible site peak by 3 dB.

**Both arms missed the two word checks and finished at 8/10.** On 704 tokens, primary Whisper edits rose from 35 to 36 and CTC stayed at 59. The eight-channel comparison changed Whisper from 35 to 37 and CTC from 59 to 60. The additional wide-arm misses were on list 01 and list 04, where the PCM within 100 ms of the changed transcript spans was identical. Chromium verified all 96 WAV hashes and durations.

For the three-channel model the one new error was Whisper reading “bread” as “bred” on list 06. In that span 4,470 samples differed. The local English dictionary gives both words the same phoneme sequence, B R EH D. In direct nonblind model listening I heard no clear difference in pronunciation. A low thud followed “tea,” and noise remained after “milk.” A transcript change alone cannot establish an audible substitution. Keep the original gate result and hold the weights. No release or live-device qualification follows from these checks.

### Millisecond burst annotations and matched controls

The burst archive preserves the 23 ElevenLabs originals and every previous label. It adds a 31-point high-frequency power profile centered at the strongest 4–10 kHz window around each supported start. The 1 ms grid uses overlapping 4 ms Hann windows. The 118 measured words include 102 supervised words in 16 families and 16 excluded by disputed transcripts. Twelve other words lack a supported clock. These measurements describe local concentration and isolation. A speech sound can legitimately score high on either.

Among 69 matched training pairs, 16 first-word observations from eight families and 103 internal observations at 46 positions from ten families met both transcript and clock requirements. Each side used its own CTC times. The values below are native minus provider, computed within each pair and summarized by median within family and then across families. Neither side was gain-adjusted.

| Measure | First words | Internal words |
| --- | ---: | ---: |
| High-band peak level | −5.68 dB | +2.83 dB |
| Peak minus louder flank maximum 5–15 ms away | −1.07 dB | −1.27 dB |
| Fraction of profile power in the central 5 ms | −4.29 points | −3.51 points |
| Peak relative to surrounding 250–4,000 Hz power | −6.41 dB | −1.03 dB |
| Profile power relative to surrounding speech | −6.73 dB | −1.65 dB |

The positive absolute peak difference reversed after accounting for local speech level. Internal vowel-initial words were an exception. Relative peaks were higher by 5.96 dB in the paired median, with the same direction in five of five families. Against 106 internal vowel observations at 23 positions in human training data, native relative peaks were higher by 13.13 dB, with both peak and profile higher in all 18 families. Source acoustics and microphone differences can contribute to the result.

To control for recording differences, we subtracted the median consonant difference from the median vowel difference within each pair. Both peak and profile remained higher in 5/5 synthetic and 14/18 human families. Thirteen of 21 synthetic pairs with internal positions had both classes, contributing 23 vowel and 56 consonant observations. The human comparison used 82/111 recordings with both classes, contributing 106 vowel and 384 consonant observations. Unknown dictionary initials remain excluded.

The registered follow-up **missed**. In the 20–40 ms interval after the CTC start, only 2/5 synthetic families and 10/18 human families showed greater vowel contrast against both surrounding speech and simultaneous speech. In the preceding 20 ms before the start, the corresponding figures were 5/5 and 15/18. During the first 20 ms they were 4/5 and 14/18. These earlier intervals are exploratory. CTC starts and dictionary initials are imperfect phonetic anchors. Test the transition with independently established timing before changing a speech loss. The data do not support attenuating all high-frequency peaks or sustained vowels.

### Independent phone timing

The English phone model received original training audio resampled from 24 to 16 kHz. It used OpenPronounce Wav2Vec2 base revision `2e12ec2f203c8bf6019647add921482fa593da21` on CPU with float32 inference. Full-transcript CTC alignment used the first dictionary pronunciation and no word timestamps. The center of the strongest emission of the first phone supplies each timing observation. The 20 ms stride and pronunciation assumptions limit precision. This second model does not establish a physical boundary or a perceived defect.

The 225 records include 23 ElevenLabs recordings, 69 paired native entries, 111 human readings and 22 native readings of their scripts. There were 210 distinct WAV hashes. The dictionary lacked “kettle’s,” leaving two provider and six native entries unmapped. For the 23 original ElevenLabs recordings the new archive has 368 phone observations across 122/130 words. Ninety-six first phones across 16 families retain positive training weight. Exclusions overlap, with 19 transcript disputes, 12 unsupported word times, eight unmapped words and eight first-phone probabilities below 0.5. The two packages reproduced byte for byte.

The primary 20 ms window was centered on the first phone peak. Both sides needed probability of at least 0.5 and a complete 200 ms context. Within each pair, subtract reference from native, then subtract the median consonant difference from the median vowel difference. Take medians within families and then across families. The following differences describe how the two sound classes compare. They are unsuitable as fixed attenuation amounts.

| Training reference | Supported pairs of word positions | Recordings with both classes | Vowel and consonant observations in those recordings | Families higher on both measures | Relative to 200 ms speech | Relative to 20 ms speech |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| ElevenLabs | 93/119 | 11 | 15 and 44 | 4/4 retained of 5 | +14.94 dB | +10.02 dB |
| Human | 562/639 | 54 | 54 and 244 | 9/12 retained of 18 | +15.48 dB | +14.75 dB |

Both sources met the preregistered requirement of retaining at least half the original mixed families with a majority positive on both measures. At +40 ms, only 2/4 synthetic and 5/12 human families supported both. The earlier word-clock miss remains. This evidence motivates studying the transition. It does not identify which part of the decoder produced the sound.

### Training an onset detector

Replaying the original 54 synthetic-paired and 22 human-paired native inputs on the A100 reproduced all 76 waveforms exactly. The 9,418 mel frames retain the original first available prefix. Across 208 distinct internal positions, 27 were supported vowel starts and 181 were consonants. Taking medians across all reference readings of each native position, 22 vowel starts in 15 families exceeded both local reference levels by at least 3 dB. The other five stayed out of the positive set. These are acoustic training targets, with human review still open.

Each of five folds held out whole script families for scoring, used the next fold for calibration and fitted on the remaining three. The full training panel contains 40 families. Thresholds come from the larger of the highest protected calibration score and the 99.5th percentile outside the one-frame target neighborhood. Only strictly higher scores count. A hit within 20 ms counts toward coverage. The training screen requires at least 11/22 reached, at least six exact hits, at least 25% of selections near a target, no paired consonant hits and at most 0.1% hits in each protected group. All counts below are on excluded training folds.

| Method | Reached | Exact | Selections near a target | Frication / 739 | Uncertain / 306 | Matched consonant / 181 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Acoustic trees | 2 | 0 | 2/26 | 0 | 1 | 0 |
| Acoustic and text position trees | 3 | 2 | 4/24 | 0 | 3 | 0 |
| Additional vowel examples, trees | 4 | 3 | 5/36 | 0 | 6 | 0 |
| Additional vowel examples, neural | 8 | 7 | 9/52 | 2 | 5 | 1 |
| Temporal neural, without protection score | 7 | 6 | 14/59 | 2 | 4 | 2 |
| Temporal neural, with protection score | 7 | 6 | 16/64 | 2 | 4 | 1 |

Every attempt avoided all 1,701 quiet frames. The initial run stopped before fitting when the older human-paired archive lacked fractional text progress. A compatible trace matched 97/97 archive entries including waveforms, latent hashes, text alignment and decoder schedules. The retry used that trace with the original splits and checks.

The additional corpus supplied 164 guarded vowel starts on 53 scripts across 19,196 frames. One of 64 scripts contained a complete comparison prompt and ten lacked a full dictionary mapping. Their exclusions remain explicit. Of the 52 neural selections, 19 were near unpaired vowel starts, 15 had no supported start nearby, seven touched protected frames, nine were on or adjacent to targets, one was near a consonant and one was near another paired vowel. Even using test labels to compute an optimistic per-fold ranking bound, avoiding frication, uncertain frames and paired consonants limited coverage to 9/22. That diagnostic cannot be used for calibration.

The temporal fit used four preceding states within the same recording and the current available prefix. It learned separate timing and protection probabilities plus a regression to the smaller of the two paired differences. Auxiliary examples never supplied regression targets. Mean absolute error was 6.16 dB on 27 vowels and 9.37 dB on 181 consonants. Predicting zero change yielded 10.14 and 11.20 dB respectively. Protection passed the local precision check at exactly 25% but missed coverage and three protection checks. **No detector qualified for synthesis.** No deployed voice, release weights or prior speech gates changed.

### Frequency and duration at different positions in a word

The [phone analysis procedure](presentation/README.md#compare-vowels-inside-and-between-words) uses original training waveforms. All positions retain their source and native identities. Of 119 ElevenLabs comparisons, 16 began an utterance and 14 had unsupported first phones. The other 89 words contributed 237/286 usable phone observations. The human comparisons yielded 562/639 words and 1,814/2,019 usable phones. Repeated readings of the same sentence enter the family summary together.

The new archive supplies 368 measurements from the same 23 synthetic recordings. Duration training retains 181 measurements over 84 words in 16 families. These include 66 vowels, 60 stops, 21 fricatives, 19 approximants and 15 nasals. In 136 observations the peak extended to the edge of the analysis interval. Their widths are lower bounds. Additional exclusions overlap. Preserve these cases when calculating how often a measurement is available.

Within a recording pair, subtract the median native minus reference difference for later vowels from the corresponding difference at each vowel-initial word. Then take medians within pairs and within families. The two measures use 4–10 kHz power relative to the 250–4000 Hz speech band over 200 and 20 ms. The test required a 3 dB margin on both.

| Control | ElevenLabs families meeting both | Human families meeting both |
| --- | ---: | ---: |
| Later vowel in the same recording pair | 3/4 | 7/12 |
| Same number of available future mel frames | 1/2 | 0/1 |
| Same vowel symbol | 1/2 | 1/3 |
| Same symbol and available frames | 0/0 | 0/1 |
| Adjacent consonant | 4/4 | 9/12 |

The decoder-matched comparison missed. Later vowels themselves had at least 3 dB excess on both measures in 4/10 synthetic and 20/22 human families. A general correction for all vowel starts would need better matched evidence.

At an initial vowel, the strongest high-frequency peak within 10 ms of its emission had the following median differences. The width hypothesis required at least 1 ms shorter, 5 percentage points more concentrated in the central 5 ms and 2 dB more isolated from the strongest flank. Neither source supported that combination.

| Reference | Uncensored positions | Width | Central energy share | Isolation | Families meeting all three |
| --- | ---: | ---: | ---: | ---: | ---: |
| ElevenLabs | 15/15 | 0 ms | −1.92 points | −0.90 dB | 0/4 |
| Human | 34/54 | −0.50 ms | −2.45 points | −0.12 dB | 0/9 |

The 20 ms spectrum at the emission showed a different pattern. Each column below gives median native minus reference power relative to 250–4000 Hz in the same frame. The frequency bands exclude the upper edge.

| Initial vowel reference | 4–6 kHz | 6–8 kHz | 8–10 kHz |
| --- | ---: | ---: | ---: |
| ElevenLabs | +10.33 dB | −11.03 dB | −19.70 dB |
| Human | +19.92 dB | −13.66 dB | −16.00 dB |

Only 1/4 and 3/12 families had at least 3 dB more power in both the lower quartile and the total of each of the first two bands. No single 200 Hz interval accounted for half of native peaks with a 25 percentage point advantage over references across both groups. Neither a general high-frequency cut nor a fixed narrow rejection band follows from these results.

### A separate check of the 4.0–4.5 kHz region

Inspection of the training histograms suggested a wider region. We registered a second test on 53 other native training sentences, selected from 64 after excluding an embedded script and ten unmapped texts. For each phone, find the strongest 50 Hz bin from 3 kHz up to 7 kHz. Count a hit at 4 kHz up to, but excluding, 4.5 kHz. Average fractions within each script, then across scripts. For both vowel groups require at least 30 contributing scripts, a mean of at least 60% and a majority of scripts with at least half of peaks in the region.

| Internal word position | Positions | Scripts reaching half | PCM peak fraction | Incoming mel fraction | Mel measured from PCM |
| --- | ---: | ---: | ---: | ---: | ---: |
| Initial vowel | 165 | 43/51 | 70.02% | 85.93% | 84.59% |
| Later vowel | 984 | 49/53 | 65.67% | 79.64% | 77.78% |
| Consonant | 2,225 | 3/53 | 36.80% | 51.25% | 50.07% |

The concentration repeated in both vowel groups. The separate mel analysis uses the original 80-bin filterbank and 80 ms windows, with region centers at 4,050, 4,237.5 and 4,425 Hz. The incoming features already favor this region. A frequency preference can reflect timbre, phonetics or recording bandwidth. These measurements do not establish an audible defect, isolate its cause or justify changing the speaker. Compare the full paired mel profiles before attempting a correction. Neither this diagnostic nor the label export modifies synthesis.

### Paired mel correction

**Decision.** Keep both strengths out of the release. Both passed all eight validation checks. Both missed the aggregate and individual word checks on the second group. No clear improvement emerged from a short listening comparison. The opening fragment and the low sounds in pauses remain.

#### Synthetic labels and paired evidence

The updated training archive retains all 23 original Eleven v4 WAVs, the earlier annotations and all 130 words. It adds 2,688 frames of 80 log mel amplitudes per view. One view uses the original PCM. The other uses the same recording converted from 24 to 16 and back to 24 kHz. There are 368 mapped phones and 270 eligible phones across 96 words in 16 families. George and Jessica each contribute 48 eligible words. Fourteen of the 15 captured requested styles have eligible words. A requested style is distinct from a perceived style. The account still had 14 characters left at 08:23 PST. Collection remains at 23/56 with the separate 160-take expansion waiting.

Each eligible phone receives an equal share of its word's onset weight. Keep the previous exclusions and require posterior probability of at least 0.5. The two builds matched byte for byte. All 130 words preserved their total weights. Both spectra matched the 237 paired training observations exactly. Repeated pairings represent ten distinct provider recordings here.

We compared 237 synthetic and 1,814 human reference positions with the original incoming features and features measured from the resulting speech. Use the three filters centered at 4,050, 4,237.5 and 4,425 Hz relative to the mean of the three adjacent filters on each side. Aggregate medians within a pair, across pairs within each script family, then across families. The last three columns count families exceeding the reference by at least 3 dB on both native paths against both reference bandwidths.

| Reference | Incoming excess at initial vowels | Incoming excess at later vowels | Initial vowels | Later vowels | Fricatives |
| --- | ---: | ---: | ---: | ---: | ---: |
| George and Jessica | 13.29 dB | 11.20 dB | 3/4 | 9/10 | 5/10 |
| Expresso ex01 and ex02 | 7.04 dB | 7.31 dB | 11/12 | 18/22 | 6/22 |

The two excess columns use the original reference bandwidth. The louder half of the 216 English conditioning frames had median contrast 1.96 dB. The prompt lacks aligned phones. None of these reference comparisons alone identifies an audible defect.

#### Training and transfer

Each CPU fit used five folds holding out complete families and one full model, with 160 updates each. The inputs were current and preceding mel features from 76 distinct native recordings, 40 families and 9,418 frames. Inference requires no text or reference audio. Training targeted 19 channels between 3 and 7 kHz. The desired change required directional agreement across native paths and reference bandwidths, with a 1 dB margin. The signed version can lower peaks and raise valleys.

Require at least 11/22 targeted starts to improve by 0.5 dB and mean absolute contrast error to decrease by at least 0.5 dB in each vowel group. On each protected group, require the 99th percentile of maximum absolute channel change at most 1 dB and the maximum at most 2 dB. Quiet frames have a tighter maximum of 0.30 dB. The groups include 408 matched consonants, 739 frication frames, 306 uncertain frames and 1,701 quiet frames. Masks can overlap.

| Omitted-family predictions | Targeted starts improved | Initial gain, 27 positions | Later gain, 186 positions | Decision |
| --- | ---: | ---: | ---: | --- |
| Original 4 dB limit | 16/22 | 0.998 dB | 1.123 dB | All five protections missed |
| Decrease only, 1 dB limit | 12/22 | 0.448 dB | 0.481 dB | Both gain checks missed |
| Signed, 1 dB limit | 17/22 | 0.780 dB | 0.819 dB | Worst quiet frame 0.316 dB |
| Signed, 0.9 dB limit and wider quiet margin | 14/22 | 0.594 dB | 0.691 dB | All eight passed, worst quiet frame 0.053 dB |

The last fit increased error by at least 0.5 dB on 1/27 initial and 13/186 later positions. Its full model also passed eight checks. Repeating all four fits with the final trainer reproduced all 24 weight files and four prediction archives. Across 53 additional scripts the median decreases were 0.922 dB on 165 initial vowels and 1.026 dB on 984 later vowels. Contrast dropped by at least 0.5 dB on 664/2,225 consonants. The largest quiet change was 0.220 dB. All 1,164 prefix comparisons passed and disabling the model restored the original features exactly. These scripts have no paired target.

#### Original Talker replay and word checks

On A100 GPU 2 we replayed archived default-voice Talker inputs through scheduled E2 and HiFT into 24 kHz mono PCM16. Stock and zero-strength waveforms matched the registered originals. All four arms preserved sample clocks, synthesis pitch and excitation across 256 renders. The reports omit the identical zero-strength controls. Chromium 151 verified all 192 displayed WAV hashes and durations. These two previously studied script sets are diagnostic. Live microphone turns, independent listeners and fresh qualification texts remain open.

| Panel | Arm | Median initial drop | Median later drop | Median absolute consonant change | CTC edits | Whisper edits | Checks |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Validation, 707 words | Original | — | — | — | 38 | 10 | — |
| Validation | Half | 0.493 dB | 0.473 dB | 0.057 dB | 38 | 7 | 8/8 |
| Validation | Full | 0.974 dB | 0.945 dB | 0.112 dB | 37 | 7 | 8/8 |
| Second group, 704 words | Original | — | — | — | 59 | 35 | — |
| Second group | Half | 0.370 dB | 0.483 dB | 0.045 dB | 59 | 38 | 6/8 |
| Second group | Full | 0.727 dB | 0.957 dB | 0.082 dB | 60 | 36 | 6/8 |

Stock phone alignment covered 30/32 and 31/32 scripts. The corresponding initial, later and consonant counts were 88/567/1,249 and 92/556/1,303. Both CPU recognizers and the speech-level checks covered every script. The full-strength 99th percentile speech-band change was 0.167 dB across 10,013 validation frames and 0.175 dB across 10,256 second-group frames. Worst losses were 1.543 dB across 8,892 active frames and 0.898 dB across 9,087. Median CAM++ similarity to stock was 0.99948 and 0.99947. Median change in similarity to enrollment was −0.00228 and −0.00200.

No validation script regressed on either recognizer. On the second panel Whisper worsened on lists 01 and 03 at both strengths and sentence 04 at full strength. Two other full-strength transcripts improved. CTC changed “worked” to “warked” on clause 08 at full strength near 1.04–1.30 seconds. A recognition error warrants a failed check even when the audible wording is uncertain.

#### Listening and next experiment

A model listening pass used randomized original and full-strength pairs selected at the median and largest initial vowel reductions and largest active speech loss. Both versions had a short voiced fragment before the first word. A low scratch followed “apart”, a rough swishing sound followed “envelope” and faint fuzzy bursts occurred around “bills” and “letters”. There was no reliable preference. These three comparisons carry no independent human rating.

Across all 64 recordings the full model changed the first 40 ms by at most 0.082 dB. None of 56 eligible 25–125 Hz pause peaks fell by 3 dB. The greatest absolute change in a site maximum was 0.093 dB. The earlier separate pause model reduced 18/56 but missed a word check. Combining the approaches requires independent content checks first.

An absolute contrast change of at least 0.5 dB affected 43/65 nasals and 50/69 approximants in omitted training families. Full-strength PCM measurements found 134/178 and 116/173 affected nasals across the two panels, versus 56/398 and 70/408 fricatives. This pattern motivates an articulation-aware training loss. A causal link to the transcript errors remains unproven. Use training alignments only and retain the existing word gates.

### Protecting consonants during paired training

The previous correction changed the local contrast of 141/408 consonants by at least 0.5 dB on omitted training families. Before training we required a reduction by at least half. Counts and 90th percentile absolute changes had to stay at or below the baseline within every consonant class. Retain all eight prior checks in both the omitted-family and full-model evaluations. Select the smallest passing penalty before replay.

The penalty averages the squared change in local contrast within each of the five consonant classes, then averages those five means. Only training positions contribute to the loss. Inference still uses current and preceding acoustic features. We repeated the original training on the same 40 families and compared each weight file and both prediction sets with the earlier signed model. The baseline matched exactly. All four runs reproduced byte for byte on a second attempt.

| Penalty | Consonants changed by at least 0.5 dB | Initial gain | Later gain | Improved starts | Decision |
| --- | ---: | ---: | ---: | ---: | --- |
| 0 | 141/408 | 0.594 dB | 0.691 dB | 14/22 | Original control |
| 0.2 | 70/408 | 0.548 dB | 0.608 dB | 14/22 | Advance to auxiliary speech |
| 0.6 | 50/408 | 0.397 dB | 0.511 dB | 10/22 | Initial gain and coverage missed |
| 1.8 | 27/408 | 0.454 dB | 0.528 dB | 13/22 | Initial gain missed, full fit missed both gains |

With the selected penalty, changes fell from 43 to 9 on 65 nasals, 50 to 36 on 69 approximants, 29 to 13 on 142 stops and 19 to 12 on 122 fricatives. None of ten affricates crossed the threshold in either model. The 90th percentile fell in every class. On 53 additional training scripts, 188/2,225 consonants crossed the threshold in either direction, down from 667. Median reductions were 0.592 dB on 165 initial vowels and 0.788 dB on 984 later vowels. All six transfer checks passed. The largest quiet change was 0.220 dB and all 1,164 prefix checks passed.

#### Native validation with consonant protection

We replayed the same 32 validation recordings on A100 GPU 2 with the original conditioning and recognition models. Across all 128 renders, the source lengths and synthesis pitch and excitation digests matched. Original and disabled audio matched the prior stock WAVs byte for byte. The same 30/32 recordings yielded aligned phones. Both strengths passed the six acoustic checks. Every recording entered the two CPU word checks.

| Validation measurement | Half | Full |
| --- | ---: | ---: |
| Median decrease on 88 initial vowels | 0.321 dB | 0.632 dB |
| Median decrease on 567 later vowels | 0.331 dB | 0.656 dB |
| Consonants changed by at least 0.5 dB | 23/1,249 | 122/1,249 |
| Speech-band p99 change | 0.088 dB | 0.174 dB |
| Worst active speech loss | 0.514 dB | 1.038 dB |
| Median CAM++ similarity to stock | 0.99987 | 0.99952 |

The full-strength count fell from 399 to 122 on the identical consonant positions. Of the 122 changes, 105 were decreases and 17 were increases. The earlier model had only three increases. The number of vowels decreasing by at least 1 dB fell from 291 to 157 of 655.

The model listening pass repeated the same three validation pairs with freshly randomized track order. The short voiced fragment before the first word and the rough sounds in the pauses remained in both versions. No reliable preference emerged. For a separate comparison selected after inspecting a CTC error, both tracks sounded like “dry before noon”. The full model changed the local contrast at the D and R positions by 0.006 and 0.091 dB. It changed the AY position by 1.447 dB, the largest absolute change among 29 AY observations. This is an exploratory observation on a selected error. It does not establish the cause or justify a word-specific rule. Future training should measure large changes across all vowel types with training-only supervision.


**Decision.** Both strengths passed 6/8 checks and missed both word gates. Over 707 reference words CTC edits rose from 38 to 39 on each arm, with “dry” decoded as “dri” at 0.88–1.16 seconds on sentence 06. Whisper edits went from 10 to 11 at half strength and 9 at full strength. Both improved sentence 01. Half regressed on list 04 and continuous 01. Full had no Whisper regressions. Chromium 151 verified all 96 report tracks. The separate 32-script group remained closed for this model. No candidate was promoted.

## Preserving vowels as well as consonants

We continued the 0.2 consonant fit on 40 script families. The training inputs contained 9,418 frames from 76 takes and 213 labeled vowels across 13 classes. There were 27 initial and 186 later positions. Every setting started from the corresponding model in each of five family folds and the fit on all training data. CPU AdamW used 80 updates per fit at 0.0006. The first launcher supplied an incorrect registration digest and stopped before training. The corrected runs completed 4,320 updates. A second run reproduced all 54 sets of weights and all nine prediction files byte for byte. The earlier trainer revisions have different source digests.

The new loss limits absolute changes above 0.8 dB in local 4–4.5 kHz contrast and movement of each vowel class relative to the others across 19 filters. For the screening decision, compute the RMS difference between each pair of classes' mean changes and take its maximum. Both omitted-family and full predictions must reduce the number of changes of at least 1 dB by half, lower the 90th percentile change and avoid increasing the maximum class difference. All previous acoustic and consonant checks remain in force. Among passes choose the lowest maximum class difference on omitted families.

| Objective and weight | Changes ≥1 dB out of 213 | Initial gain in dB | Later gain in dB | Outcome on omitted families |
| --- | ---: | ---: | ---: | --- |
| Vowel preservation at 0.5 / 1.5 / 4.5 | 55 / 47 / 14 | 0.550 / 0.531 / 0.489 | 0.585 / 0.573 / 0.536 | First two missed both count and relative movement. Last missed initial gain. |
| Add balanced squared error at 0.5 / 1 / 2 | 14 / 14 / 14 | 0.487 / 0.472 / 0.463 | 0.537 / 0.532 / 0.529 | All below the required initial gain of 0.5 dB |
| Add balanced smooth L1 at 0.5 / 1 / 2 | 28 / 36 / 49 | 0.507 / 0.527 / 0.576 | 0.564 / 0.585 / 0.615 | Only 0.5 passed. The others also exceeded the consonant limit. |

Both balanced objectives retain the 4.5 preservation penalty and give initial and later positions equal weight. Squared error used a target clipped to ±0.8 dB. Smooth L1 used the signed training target bounded at ±4 dB. We inspected the quiet guard after the squared loss missed. A replacement based on speech-band energy raised the largest quiet activation and was discarded.

The selected fit improved 14/22 targeted starts. Large vowel changes fell from 65 to 28 on omitted families and 70 to 34 on full predictions. Maximum class displacement fell from 0.627 to 0.556 dB and 0.634 to 0.514 dB respectively. Of 408 consonants, 69 changed by at least 0.5 dB. All six transfer checks on 53 additional training scripts passed. Median contrast fell by 0.540 dB at 165 first vowels and 0.635 dB at 984 later vowels. Of 2,225 consonants, 175 crossed the 0.5 dB threshold. The maximum quiet change was 0.220 dB and all 1,164 prefix checks passed.

### Vowel validation

We replayed 32 cached Talker schedules through E2 and HiFT to 24 kHz PCM16 on A100 PCIe GPU 2. All 128 tracks retained pitch and excitation. The original and disabled controls matched the archived audio exactly. Speech sound measurements covered 30/32 scripts. Both CPU recognizers scored all 32 at both strengths and on the original.

| Measurement | Half strength | Full strength |
| --- | ---: | ---: |
| Median reduction on 88 initial vowels | 0.301 dB | 0.598 dB |
| Median reduction on 567 later vowels | 0.288 dB | 0.582 dB |
| Consonants changed by at least 0.5 dB | 13/1,249 | 116/1,249 |
| Speech band p99 change | 0.086 dB | 0.172 dB |
| Largest active speech loss | 0.514 dB | 1.056 dB |
| Median CAM++ similarity to original | 0.99987 | 0.99951 |

Full-strength decreases of at least 1 dB fell from 157 to 89 of 655 vowels compared with the consonant fit. **Both strengths passed 6/8 checks.** Over 707 words, Whisper edits fell from 10 to 9 without an individual regression. CTC edits rose from 38 to 39 on each strength. Sentence 06 changed from “dry” to “drie”. Both word checks failed. Chromium 151 verified all 96 report tracks. The additional 32 scripts remained closed for this checkpoint.

## Learning variation before speech

The revised training archive keeps all 23 original ElevenLabs takes, both speakers, 18 families, 15 requested delivery styles and the previous labels. At 08:58 PST on December 15 the account had 14 characters available, below the smallest pending request of 24. The initial collection remains at 23/56 and the separate 160 examples remain planned. The new labels cover six adjacent 20 ms intervals around the initial phone emission of each word, with missing intervals recorded explicitly. Each includes broadband energy and five frequency bands. Both speakers supplied 48 supported word starts each, giving 96/130 in total. These comprise 39 stops, 30 fricatives, 14 approximants, 10 vowels and three nasals. Of the 17 at the beginning of recordings, 11 are stops, four approximants, one fricative and one vowel. This limits conclusions about soft starts.

The separate quiet target uses the 16 eligible recordings. Each speaker receives half the weight, split equally across that speaker's families and then their takes. Compute cosine similarity between mean-centered first 40 ms waveforms, excluding self-comparisons. Normalize the products of take weights over distinct pairs. The 120 exported pairs reproduce the training mean 0.038689 and second raw moment 0.020595 to within 1e-12. The pairs share source recordings. Two archive builds matched exactly and all 444 member checks across the checksum manifests passed.

Two arms started from the same earlier motion model. Each used 200 Adam updates at 0.0008 with identical batches of eight from 40 ex02 scripts. The timing control retained the human rise, quiet levels and speech protection beginning 20 ms before aligned speech or at 80 ms, whichever came first. The primary arm added three times the sum of squared errors in the two moments on each batch. The renderer uses eight available mel frames to adjust only the first three. The original excitation drives both arms. No reference waveform is inserted. All 72 original decoder windows matched before the comparison.

| 32 ex01 validation recordings | Original | Timing control | With variation |
| --- | ---: | ---: | ---: |
| Median level of first 40 ms, dBFS | −27.75 | −66.83 | −66.42 |
| Median correlation across 484 different-first-word pairs | 0.426 | 0.818 | 0.120 |
| Most frequent 5 ms rise bin, recordings | 6 | 8 | 7 |
| Median largest rise, dB | 7.08 | 6.55 | 6.58 |
| Protected mean absolute error, dB | 0 | 1.564 | 1.568 |
| Checks passed | Reference | 4/5 | 5/5 |

### Full replay of the opening

The separate 68-case comparison generated 272 complete recordings from the pinned Talker schedules on A100 PCIe GPU 2. Original and disabled controls matched. All arms retained the same pitch and excitation, all four marked opening sounds and every PCM sample from 500 ms onward. The acoustic comparison uses 28 distinct plain readings. Both CPU recognizers scored the full 68 cases per arm.

| Measurement | Original | Timing control | With variation |
| --- | ---: | ---: | ---: |
| Median level of first 40 ms, dBFS | −29.36 | −67.02 | −67.30 |
| Median correlation across 318 different-first-word pairs | 0.491 | 0.729 | 0.145 |
| Median largest 5 ms rise, dB | 7.83 | 7.19 | 8.21 |
| First words supported by both clocks | 47/68 | 43/68 | 41/68 |
| CTC edits over 703 words | 70 | 71 | 71 |
| Whisper edits over 703 words | 29 | 15 | 17 |
| Checks passed | Reference | 7/11 | 8/11 |

**Hold both candidates.** The primary model missed first-word support, total word accuracy and individual word accuracy. Five recordings regressed on CTC and two on Whisper. Among six newly unsupported first words, CTC lost “The” and reduced “Put” to “T”. Another “The” had posterior 0.677 below 0.70. Three “I” spans were 20 ms against a 40 ms minimum. Both clocks retained the word in those four cases. CTC also changed “bus” to “buss” in three variants. All misses remain in the decision. Chromium 151 verified the 204 listening tracks.

We reviewed original-level recordings in randomized pairs. The model preferred the trained opening on four examples selected before recognition and three further texts selected for CTC errors. These are selected model observations with no independent listener votes. The original sounded like a clipped extra vowel immediately before the first word. “The” and “Put” sounded present in both versions. The first-word levels on the three error pairs differed by less than 0.15 dB over the original CTC spans. The 80–100 ms portion of “Put” dropped from −38.28 to −42.77 dBFS. This observation warrants broader training-only measurements before attributing the recognition error to attenuation. The larger median rise on full replay still leaves internal word glitches unresolved.

## Late sounds outside the original endpoint coverage

Both versions produced sputtering after “spare bolts again”, low pulses after “handle” and low flutter followed by a sharp burst after “corner”. We audited the earlier signed duration experiment separately. Its original activity comparison required support at both ends. Using only final-word support admits 54/59 unmarked endings on both arms, up from 38. Five remain unsupported and 27 deliberate terminal cues are separate. Keep all 86 pairs and the original decisions.

Count complete 20 ms frames above −50 dBFS starting 250 ms after the later recognized final word end. Among 54 paired endings the original contained 29.20 active seconds and the earlier duration candidate contained 9.32. Eight originals and three candidates exceeded 0.50 active seconds. The remaining three were the spare bolts, back door and safe cases.

The original spare bolts WAV is identical in the opening and duration studies. The last supported word ended at 1.88 s on CTC and 1.86 s on Whisper. Neither arm had support at the first word. From 2.13 s onward the duration candidate reduced activity from 3.06 to 0.64 seconds, peak frame level from −13.22 to −20.60 dBFS and longest token dwell from 20 to five steps. Total duration fell from 5.40 to 2.96 seconds. The remaining audible sound needs further work. The audit reproduced exactly on a second run and uses the complete untrimmed PCM.

## Preserving the first consonant

**Hold the opening and ending candidates separately.** The acoustic model reduced the extra sound before a word but weakened a soft consonant. The timing model reduced sounds after the last word but left an audible scrape. These are isolated training and native replay experiments on A100 PCIe GPU 2 using the pinned Talker and default voice below. The recognizers ran on CPU. All reported audio uses full scheduled PCM16 at 24 kHz. There are no new independent listener ratings or microphone-to-speaker results.

### Five paired fits

Each experiment started from the earlier variation checkpoint. Both branches continued for 200 Adam updates at 0.0003 with the same batches of eight from 40 ex02 scripts. Each kept the existing variation, level, rise and speech objectives. Only the primary branch gained a loss on the original speech starting at the first CTC word clock. The 32 ex01 validation scripts and 68 separate replay cases stayed out of optimization. We revisited the same validation group across fits. The controls differed slightly between runs, even with a repeated batch seed.

The first attempt stopped before optimization. A single 160 ms emission could not cover the latest start at 180 ms plus 60 ms of speech. The revised trainer uses both scheduled decoder calls. It keeps the first 160 ms once and takes only newly emitted samples through 480 ms. All 144 calls and all 72 original openings matched. The renderer still adjusts only the first three of eight available mel frames with the original excitation.

For each of 96 eligible ElevenLabs training words, measure the deficit of the first 20 ms against the loudest of three 20 ms windows starting at its initial phone emission. The weighted 90th percentile was 10.64 dB. In the native objective, each window's weight rises linearly from 1 to 4 as its deficit reaches this amount. There were 24/120 fully weighted training windows and 17/96 in validation. The provider supplies a scale. The target waveform and spectrum come from the same native utterance.

| Validation on 32 native recordings | Weak level MAE, dB | 90th percentile absolute error, dB | Mean relative spectral error | Checks |
| --- | ---: | ---: | ---: | ---: |
| Variation parent | 0.414 | 0.482 | 0.1684 | Reference |
| Level, spectrum and waveform | 0.477 | 0.483 | 0.1614 | 6/8 |
| Added penalty on the third mel frame | 0.531 | 0.388 | 0.1244 | 6/8 |
| Direct level and spectrum | 0.457 | 0.459 | 0.1648 | 7/8 |
| Direct objective with 240 trainable biases | 0.442 | 0.482 | 0.1701 | 6/8 |
| Direct objective at weight 0.05 | 0.406 | 0.464 | 0.1674 | 8/8 |
| Continued training control for that fit | 0.392 | 0.443 | 0.1671 | 5/5 original checks |

The third-frame penalty lowered the spectral error, but the median peak rise reached 10.36 dB against a 10.09 dB limit. The direct objective lowered training error on weak intervals from 0.399 to 0.125 dB. Restricting the update to 240 of 19,488 parameters yielded 0.225 dB on training. Both lost accuracy on weak intervals in validation. Only the smaller penalty cleared the eight checks. Its continued-training control did better on all three speech measurements, so the new loss has no demonstrated advantage here.

### Checking whole words

All 68 stock and 68 disabled recordings matched, all four protected initial events were unchanged, and the source excitation and PCM after 500 ms matched for both trained models. The level and similarity figures use 28 distinct plain texts and 318 pairs with different first words. The word measures include all variants.

| Measure | Stock | Continued control | Primary |
| --- | ---: | ---: | ---: |
| Median first 40 ms level, dBFS | −29.36 | −67.64 | −67.58 |
| Median opening correlation | 0.491 | 0.160 | 0.151 |
| First words supported by both clocks | 47/68 | 42/68 | 42/68 |
| CTC edits over 703 words | 70 | 69 | 71 |
| Whisper edits over 703 words | 29 | 15 | 15 |
| Checks | Reference | 9/11 | 8/11 |

Both trained branches lost the same five first-word anchors. The primary had five individual CTC regressions and one Whisper regression. The control had four and one. Neither added 200 ms or more of trailing activity on the 35 measurable pairs. Chromium 151 verified the hashes and durations of 204 original-level tracks. The first report build expected the preceding study's quiet-reference field. The corrected report reads the training and validation membership from this fit and uses the same decision receipt.

In four preselected randomized comparisons and four additional comparisons selected for recognition differences, the model reviewer preferred the primary opening each time. A clipped extra vowel was much less apparent. “The” and “Put” were audible in both versions and Whisper transcribed both sentences correctly. “I” could still start abruptly. Repeats and previously reviewed scripts make these observations unsuitable for estimating listener preference.

The independent phone encoder initially failed to load because the CPU environment mixed incompatible Torch and torchvision packages. The original offline encoder environment completed all 204 files. Three of 68 prompts per branch were unmapped and four were protected, leaving 61 comparisons. The initial phone retained the same peak on 58, and none shifted more than 20 ms. Support at posterior 0.5 fell from 59 to 57 in each trained branch. Both losses were the same initial P in two versions of one sentence. Its posterior fell from 0.851 to 0.275 in the plain reading and 0.792 to 0.459 in the tagged reading. In the plain reading the original 60–180 ms span changed by only +0.04 dB, but the 80–100 ms interval fell from −38.28 to −42.49 dBFS. The initial sound of “The” in the drawer sentence stayed above 0.97. These posterior values depend on the supplied transcript.

### Consonant and vowel labels

The [packaging procedure](presentation/README.md#preserving-the-first-consonant) retains all 23 original ElevenLabs recordings and earlier labels. The new archive adds a 5 ms level curve from 10 ms before the first consonant emission to 10 ms beyond the first vowel emission. It includes the intervening phones, confidence values and the difference between two centered 20 ms levels. The acoustic clock has 20 ms resolution. Smaller measurement intervals do not make the phone timing more precise.

Of 130 word records, 69 have eligible paths in 16 script families and 14 requested delivery styles. George supplied 38 and Jessica 31. Thirteen start a recording. There are 32 stops, including six P sounds. The unweighted median vowel level relative to the first sound was +7.52 dB across 69 and +10.22 dB for stops. The six P measurements ranged from −2.49 to +20.39 dB. A uniform attenuation rule would disregard this variation. The archive retains disputed, missing, low-confidence and vowel-initial examples with zero weight for this particular objective. Both builds matched byte for byte. All 533 member checks across the manifests passed. At 09:39 PST on December 15 the account still had 14 characters, with 24 needed for the smallest request. The 33 initial and 160 expansion requests remain pending.

The native training split had 37/40 supported initial sounds, of which nine peaked before the CTC word start. Only **2 of 31** eligible consonant-to-vowel paths fit completely inside the 60 ms training objective. Validation had 24/32 supported sounds, six earlier peaks and **3 of 17** complete paths. No supported initial P appeared in native training. Four eligible ElevenLabs recordings begin with P. Expand the training inventory across sound classes and protect the complete transition on the native phone clock. Keep the diagnostic sentences out of fitting.

## Calibrating when speech ends

The [paired audit](presentation/README.md#checking-terminal-timing-against-human-speech) compared 216 original native and human recordings on two independent word clocks. Each recording used its own later final-word end plus 250 ms. Count complete 20 ms frames above −50 dBFS. In 82/93 paired training cases, the native recordings contained 27.76 active seconds and the human recordings 0.12. Seven paired native endings exceeded 0.50 s, plus one without paired human timing. In the seven paired long endings, 140 of 155 late decoder steps started on punctuation. Only 9 of 182 did in the other 75. All 15 validation pairs had supported final words, with 4.78 active seconds on the native recordings and zero on the human recordings.

We reproduced the earlier signed-duration fit exactly. Each new fit calibrated the last spoken token and punctuation separately against premature predictions in four held-speaker folds and on the full training set. The difference folds into the punctuation weight and intercept, leaving the existing runtime interface unchanged. Each recording carries equal weight. Three additional fits weighted steps closer to the deadline more heavily. Only the original weighting with separate thresholds reduced total overdue time in the folds and held or improved the full fit without triggering early. Waiting cases contributed the entire remaining duration.

| Sum of positive delay across 93 training pairs, seconds | Speaker folds | Full fit |
| --- | ---: | ---: |
| Prior signed duration | 17.765 | 18.085 |
| Separate thresholds | 17.605 | 17.765 |
| Extra focus within four average steps | 18.085 | 18.085 |
| Two steps | 18.565 | 18.245 |
| One step | 19.485 | 19.205 |

Both the prior and selected fits had 3.680 s total delay on validation. The selected fit triggered on 2/15 with no premature triggers. An independent repeat after source formatting reproduced the coefficients, cutoffs and all predictions, with only the source digest changing.

### Complete native endings

The original, disabled and calibrated branches completed all 258 renders on the same 86 diagnostic prompts. All 86 stock controls and disabled controls matched. All 27 deliberate terminal cues were unchanged. Eight candidate recordings differed from stock and three from the earlier timing candidate. Both CPU recognizers scored the 92 unique recordings. Chromium 151 verified the hashes and durations of all 172 comparison WAVs.

| Complete recordings | Stock | Prior signed duration | Separate thresholds |
| --- | ---: | ---: | ---: |
| CTC edits over 814 words | 82 | 78 | 79 |
| Whisper edits over 814 words | 35 | 31 | 31 |
| Active seconds within 25 dB of speech on 38 paired unmarked cases | 17.20 | 5.64 | 5.08 |
| Long unmarked tails on that measure | 6 | 1 | 0 |
| Active seconds above −50 dBFS on 54 paired final words | 29.20 | 9.32 | 8.30 |
| Long tails on the final-word measure | 8 | 3 | 1 |
| Registered checks | Reference | 9/11 | 9/11 |

The original check requires support at both ends and left 21/59 unmarked cases outside the paired count. The final-word audit left five unsupported. The earlier model failed the long-tail and lost-endpoint checks. The new model failed the lost-endpoint and individual word checks. In the paper crane recording, the first “I” fell from two CTC frames to one even though the first 92,807 PCM samples matched. Both transcripts were exact. In the spare bolts recording, CTC changed “moved” to “move” despite 44,164 matching samples from the start. The first difference came about 40 ms before the later estimated end of “again”. The other seven changed files first differed after the final-word clocks. Retain both misses and account for possible decoder changes before the intended deadline in future training.

In randomized full-recording comparisons with the prior timing model, the model reviewer preferred all three changed endings. Activity above −50 dBFS fell from 0.64 to 0.20 s after “again”, 0.60 to 0.40 s after “door” and 0.94 to 0.56 s after “safe”. The short raspy pop after “again” was much less apparent. A faint pulse followed “door”. The last case still had a low rattle and a distinct scrape. The full-scale and relative measurements answer different questions. Keep the remaining noise visible even when the relative check passes.

## Training through the first vowel

The [training procedure](presentation/README.md#training-through-the-first-vowel) uses two distinct synthetic sources. The 23 ElevenLabs recordings supply reference statistics. The original Sophon Talker supplies the native audio and the decoder inputs used in optimization. All comparisons here used the pinned conditioning, scheduled emissions and original-level 24 kHz PCM. These are offline experiments on A100 80 GB PCIe GPUs with CPU recognition.

### Native collection

We registered five new English sentences with different first words in each of 30 pronunciation classes, 22 consonants and eight vowels. We excluded 300 earlier texts and reserved the fifth sentence of each class before synthesis. At seed 20261215, all 150 originals replayed exactly. A transcript-guided phone encoder supplied the path. A separate CTC recognizer and Whisper had to support the first word. The first phone peak had to be within 100 ms of the CTC start.

| Native subset | Original takes | Supported phone path | Also passed word checks | Vowel starts | Weak path | Missing shared first word |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Training | 120 | 67 | 57 | 32 | 21 | 28 |
| Reserved | 30 | 18 | 12 | 8 | 4 | 9 |

Exclusion counts overlap. The 57 new examples include three initial P sounds and cover 21 consonant classes. No new Z passed. The 30 reserved originals have labels only. They contributed no optimization or model selection evidence. Adding 31 eligible earlier training examples gave 88 paths covering 359 windows. The original 32 validation recordings supplied 17 paths and 57 windows, none starting with P.

### Paired acoustic training

Each of three runs started both models from the same variation checkpoint. The first two scheduled decoder calls reproduced the original 480 ms in all 129 cases, covering the earlier 40 training and 32 validation recordings and the 57 new training examples. The network changes the first three mel frames. Each Adam update uses eight original training examples and a second draw of eight paths with replacement, giving each starting sound equal total probability. Both arms receive the same draws.

The control protects 60 ms from the CTC word start. Its weighting scale is 10.638 dB from the 96 eligible ElevenLabs word starts. The primary comparison protects continuous 20 ms intervals from 10 ms before the initial phone peak through 10 ms after the first vowel peak. It weights quieter intervals up to fourfold using the median consonant-to-vowel level difference of 7.524 dB across the 69 supported ElevenLabs paths. The penalty combines smooth absolute level error, relative magnitude spectrum error and half the smoothed error in the vowel-to-consonant level difference. Each path has equal weight within a draw. The original native waveform supplies the speech target.

| Validation after 200 updates | Weak speech MAE, dB | Speech p90, dB | First consonant MAE, dB | Contrast MAE, dB | Relative path spectrum error | Checks |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Frozen parent | 0.4143 | 0.4823 | 0.4128 | 0.4642 | 0.1715 | Reference |
| Weight 0.35, learning rate 0.0003 | 0.4850 | 0.5426 | 0.3768 | 0.4296 | 0.1669 | 9/11 |
| Weight 0.035, learning rate 0.0003 | 0.4519 | 0.4836 | 0.4189 | 0.4712 | 0.1708 | 7/11 |
| Weight 0.35, learning rate 0.0001, last 100 states averaged | 0.4131 | 0.4454 | 0.4060 | 0.4555 | 0.1700 | 11/11 |
| Matched 60 ms control with averaging | 0.4022 | 0.4568 | 0.4255 | 0.4840 | 0.1717 | 5/5 original acoustic checks |

The averaged model changed both the learning rate and the way we selected parameters. The repeated validation panel cannot isolate those effects. The improvement in weak speech over the parent is just 0.0013 dB. The matched control did better on that measure.

### Full recording checks

The initial CPU transcription supervisors received three termination signals. We retained the incomplete evidence and all 204 completed CTC results. For Whisper, we verified the 68 original WAV hashes and identical catalog entries against the pinned earlier recording scores. We reused only those original results. Four supervised CPU workers decoded the 136 trained outputs in groups of at most nine with the same temperature-zero settings. Each group had to match the waveform hashes and recording IDs before merging. The earlier partial transcripts contributed no scores.

The 68 diagnostic prompts produced 272 recordings across original, disabled, fixed-window and full-path conditions. The originals matched the archive, and disabled controls reproduced them. Both trained arms preserved all four deliberate opening events, the original pitch and excitation, and every sample from 500 ms onward. Chromium 151 verified 204 comparison tracks.

| Complete recording comparison | Original | Fixed 60 ms | Through first vowel |
| --- | ---: | ---: | ---: |
| Median opening level on 28 distinct unmarked clips, dBFS | −29.36 | −67.40 | −66.89 |
| Median first 40 ms waveform correlation | 0.491 | 0.168 | 0.155 |
| CTC edits over 703 words | 70 | 71 | 70 |
| Whisper edits over 703 words | 29 | 15 | 16 |
| Supported first words out of 68 | 47 | 41 | 41 |
| Both endpoints supported out of 68 | 40 | 35 | 35 |
| Registered full-speech checks | Reference | 8/11 | 9/11 |

Both models lost first-word support on six recordings, including two versions of the paper crane sentence. The other four were the drawer with a medial sigh, the plain towel sentence, the combined stress and sigh example and the turned map. The full-path model also increased CTC errors on the drawer, towel and two bus recordings. Whisper errors rose on the frozen drawer with a terminal laugh. No paired recording exceeded the added late-activity threshold, with 34 measurable pairs. Retain the first-word and individual transcript failures despite the lower overall Whisper error count.

The phone encoder aligned 65/68 per arm. Excluding protected cues left 61 comparisons. The original had 59 supported initial phones, the fixed window 57 and the full path 58. No peak moved more than 20 ms. On the two readings of “Put”, the initial P posterior went from 0.851 and 0.792 to 0.239 and 0.289 with the control and 0.406 and 0.548 with the full path. The plain reading still lost support at the 0.5 cutoff. Its 80–100 ms level was −38.28 dBFS originally and −42.01 dBFS after full-path training. Whisper recovered the complete corrected sentence, while CTC omitted “Put”.

In four preselected randomized pairs the model reviewer preferred the full-path recording four times. Two pairs used versions of the same sentence. The originals had a short vowel-like pickup before “Put” and “The”, and a doubled attack on “I”. One corrected “Put” began abruptly. Both versions of the drawer sentence had a coarse breath after “sticks” and repeated low thumps and a short rasp after “handle”. These are model impressions. No human ratings were collected.

## Measuring decoder lead

The earlier calibrated model predicted an advance in 10/93 training recordings. We registered all ten for three-arm replay, including two where the advance left the waveform unchanged. All disabled controls matched their originals. Nine of ten originals matched their archives throughout. In `delivery-reference-0028` the last scheduled decoder block used two frames instead of three. The first 97,925 samples matched, well beyond the final word estimate of 37,440 samples.

For the eight changed outputs we subtracted the number of identical initial samples from the decision time in samples. The lead ranged from 4,789 to 14,395 samples (199.54–599.79 ms). In the “volunteers” example the change began 953 samples, or 39.71 ms, before the later estimate of speech completion. A decision timestamp alone cannot guarantee an intact last word.

We [rounded the training maximum](presentation/README.md#measuring-decoder-lead-before-changing-an-ending) up to the next 20 ms boundary and added another frame. The new deadline is the later of the previous human-aligned deadline and the latest supported native word end plus 620 ms. We refit the signed-duration model with equal recording weights and separate thresholds for spoken tokens and punctuation. The model triggered on 8/93 training and 1/15 validation recordings with no early predictions against those deadlines. Validation cases supplied no offsets or fit targets.

### Complete recordings with a 620 ms margin

All 258 scheduled renders matched their replays on 86 diagnostic prompts. The disabled arm reproduced the originals and all 27 intentional closing events stayed unchanged. Both recognizers measured 92 distinct waveforms. The first Whisper launch exceeded its four-worker limit and stopped before transcription. We retained the complete CTC result and repeated Whisper with four workers on the same pinned input list. Chromium 151 verified all 172 comparison WAVs.

The model passed **9/11**. Eight outputs changed, all at least 4,326 samples (180.25 ms) beyond the later final-word estimate. There were no new per-recording word errors. CTC edits fell from 82 to 78 and Whisper edits from 35 to 31 over 814 words. On the 38 paired unmarked recordings with both endpoints, active time within 25 dB of speech fell from 17.20 to 5.64 seconds. All seven long token holds disappeared. Two checks failed.

- After “safe”, 0.84 s still exceeded the relative activity threshold. In a model listening pass on identified audio, the end of the word gave way to flutter and several sharp static-like sounds. The absolute measure counted 0.94 s above −50 dBFS, including a final stretch from 1.75 to 2.43 s.
- In the paper crane sentence, CTC shortened the first “I” from 40 to 20 ms. Both transcripts remained exact and the first 92,807 samples were identical. This is a first-word timing miss even though the waveform did not change there.

The independent final-word measure paired 54/59 unmarked recordings. Activity above −50 dBFS fell from 29.20 to 9.32 s and the count exceeding half a second from eight to three. In the drawer example the late thumps after “handle” were much less apparent and activity fell from 2.08 to 0.38 s. A short tick was still audible.

All **86 candidate WAVs matched the earlier signed-duration model byte for byte**. The guarded fit changed three recordings compared with the separate-threshold model. They had longer tails after “again”, “door” and “safe”. The margin preserved speech on this panel but reproduced an existing result. Keep the component separate until the full checks pass.

### Synthetic word endings

The new training archive retains the same 23 original ElevenLabs WAVs and all prior labels. Of 130 words, 70 have eligible final-vowel paths across 16 script families and 14 requested delivery styles. George supplied 38 and Jessica 32. Fifty end with consonants. Nine eligible paths are at the end of recordings. All 23 final words have timing from both recognizers, including cases excluded from path training. Only 20 recordings contain a complete 20 ms observation at least 250 ms after both final-word estimates. Of 146 such frames, two exceed −50 dBFS, one each after “safe” and “open”. There is too little trailing coverage to infer a universal silence target. The package built identically twice and passed all 626 checks across its manifests.

## Preserving weak speech and learning the first safe ending

### Which sounds change

We [replayed the training recordings](presentation/README.md#check-what-changes-around-the-first-and-last-phones) on a single A100 80 GB PCIe with the pinned default Sophon Talker and the averaged first-vowel model. All 40 earlier and 120 added training scripts reproduced their original audio. Pitch, excitation and PCM from 500 ms onward matched on all 160. Of these, 88 had full consonant paths in training. Keeping the other 72 in the audit let us check what happened outside this subset.

The independent phone clock aligned 157 pairs. The original and candidate each had 145 initial phones above the 0.5 support threshold. They agreed on 141 of them. Four gained support, four lost it (F, V, CH and JH) and 14 peaks moved. Only F lost support among the 88 trained paths. These are model confidence changes. Listening and transcript evidence are still needed to establish whether a sound was dropped.

In the 20 ms before the original phone peak, the median change in the 4–10 kHz band was −4.80 dB for 27 stops and −1.11 dB for 45 fricatives. The median original stop level in that band was just −73.54 dBFS. Of 145 supported originals only 59 were above −50 dBFS in the high band, while 119 were above it in the 200 Hz to 4 kHz band. We therefore added a smooth power floor of 0.00001 before taking logarithms. Training measured both bands on Hann windows centered on the original peak and its immediate neighbors.

### Two speech band fits

Both arms used the existing full-path objective, 200 updates per arm and the average over the last 100. They shared the sampled recordings and initialization within each experiment. We repeated all 258 scheduled decoder checks per experiment. Validation covered 32 recordings with 17 complete paths and 51 band windows. Compare the two band errors against the matched full-path control within the same run. The previous weak-speech limit remained 0.41434 dB.

| Additional weight | Speech band error in dB, control → candidate | High band error in dB, control → candidate | Weak speech error in dB | Result |
|---|---|---|---:|---|
| 0.20 | 0.57165 → 0.56861 | 0.41946 → 0.41090 | 0.41639 | 10/13. Missed weak speech, first level and contrast |
| 0.05 | 0.57178 → 0.57086 | 0.41973 → 0.41580 | 0.41533 | 12/13. Missed weak speech |

Neither advanced to complete spoken replay. The changes are small enough that these measurements alone cannot establish an audible improvement.

### Delay after the last word

Of 93 training pairs, 88 native and 84 recorded readings had estimated last words, including 82 supported pairs. Only 81 of those native and 43 recorded readings had a complete 20 ms frame at least 250 ms later. The two sides had 1,388 and six frames above −50 dBFS respectively. Unequal recording lengths limit this comparison. The final phone peak followed the estimated word end in 56/78 native cases with both measurements, with a median offset across all 78 of +32.46 ms. We kept the previous 620 ms margin.

Eight native recordings had more than half a second of late activity. All eight already triggered the protected timing fit. On 986 of their 1,119 active frames, power in the three bins at 50, 100 and 150 Hz exceeded power from 200 to 3,950 Hz. In 212 frames the 4–10 kHz band exceeded −50 dBFS. These categories overlap. This identifies useful regions for listening without assigning every late frame to noise.

The protected clock permitted as little as 0.54 seconds of total positive wait across the 93 recordings. The fit used 1.34 seconds. Five decisions each waited an extra 160 ms. We used excess active seconds in the native recording over the recorded speaker to weight the earliest safe step. An unpaired endpoint adds no weight. The first four reweighted duration fits changed no full-training decisions. We retained the failed comparison.

Adding a squared penalty with a half-step margin on early decisions and the first safe step changed two decisions at strengths 10 and 100. We selected 10 on weighted delay across four training speaker folds (4.4700 → 3.7068). Ordinary wait fell from 1.46 to 1.18 seconds in the folds and from 1.34 to 1.02 seconds on full training. The single trigger in 15 validation recordings was unchanged with 0.10 seconds of wait and no early action. This provides limited evidence for generalization.

### What reached the speaker

On the A100 80 GB PCIe, the first safe step model reproduced 258/258 continuous renders on the same 86 previously examined prompts. Both word recognizers scored 92 unique files. Chromium 151 verified 172 report WAVs. **All 86 timing candidates were byte-identical to the preceding protected fit.** The 9/11 result still lost first-word timing on the paper crane example and retained a long tail on “safe”. The 27 requested closing cues remained unchanged. Preserving a cue says nothing about whether the original sounded natural.

The separate final-word clock again paired 54/59 unmarked endings. Of 193 active 20 ms frames on the eight changed candidate endings, 34 preceded the first altered sample, six straddled it and 153 followed it. The counts for “safe” were 17, one and 29. The timing intervention cannot explain the earlier noise. Later activity alone does not establish that the intervention caused it.

We played 12 pinned WAVs on the workstation's default Bluetooth output at unity playback gain. The system volume was 0.11 before and after. Nine files were native controls or candidates, three were ElevenLabs Jessica references. The two repeated scripts used unmarked Phosphor readings and directed ElevenLabs recordings. The opening and timing candidates ran separately. This was an identified demonstration with different voices and expression requests. The operator reported extensive cracks and pops and a broken laugh. **Listening failed.** No numerical preference scores were collected.

### Laughter and speech between cues

We [compared the original, opening and ending outputs](presentation/README.md#check-what-changes-around-the-first-and-last-phones) for 15 laughter requests and 15 plain counterparts. The timing model left 14 requested recordings unchanged and first changed the prefix example at 3.913 s, well after its initial laugh. In the “empty box” example the last opening edit was at sample 11,545 (0.481 s). The sound after “box” remained identical in all three versions.

The raw word clocks placed the gap between “box” and “I” at 1.32–2.42 s with the laugh and 1.32–1.54 s in plain speech. CTC gave “I” only 20 ms with the cue, so the longer interval has weak support and cannot supervise cue timing. In the longer interval 54/55 frames exceeded −50 dBFS. Low frequencies dominated the speech band on 34 frames. That also happened on all 11 plain frames. These measurements do not distinguish natural breathing from noise.

In identified model listening on the 30 originals, the plain gaps often had a rough low flutter. The laughter request on “paper crown” produced little audible change. After a terminal laugh in the café recording, a fragment resembling “I can meet” started again. Other endings sounded like short gasps or clipped snorts. Keep these diagnostic texts out of training. Track unwanted sounds in pauses separately from whether requested laughter is audible, completes naturally and returns to speech without a restart.

### Pauses on training speakers

We checked all 93 earlier training pairs for measurements between the same two words. The first inventory stopped because Expresso CTC logs retained filenames from the original collection. The corrected inventory follows the paired catalog, checks the script and sample count, and requires the same WAV digest in the catalog and both recognition inputs. All 186 recordings verified. Each of the 23 synthetic takes shares text with the diagnostic panel, so they remain reference only in this experiment.

Across training there were 52 native and 72 human pauses with interior frames. Requiring reliable timing on both adjacent words left 47 and 66 respectively. The intersection was 39 pauses across 32 scripts and ten speakers, with 357 native and 400 human 20 ms measurements. We used the existing 40 ms spectral window, 10 ms speech clearance and protected adjacent frames. The two inventories reproduced twice and agreed on every shared site.

For each pause we took the median power level in each band, subtracted the recording's median broadband level on protected speech frames, then compared the two readings. This uses one observation per pause. It does not rescale the audio.

| Frequency range | Higher in the native recording | Median paired difference |
|---|---:|---:|
| 25–125 Hz | 33/39 | +7.88 dB |
| 150–4,000 Hz | 28/39 | +4.67 dB |
| Above 4 kHz | 29/39 | +7.94 dB |
| Broadband | 28/39 | +5.92 dB |

These measurements support separate checks of low flutter and high-frequency energy. They cannot by themselves identify a click, a breath or a valid consonant. Do not use them to label all pause energy as unwanted.

### Paired pause targets on continuous native speech

On December 15, three 120-update fits used the same 64 native training scripts,
55 windows and 96 target frames. The 39 paired training pauses above set the
maximum reduction. Quiet targets could only stay level or become quieter. The
second fit added a penalty on total low-band power in each window. The third
retained that penalty and used the upper quartile of paired differences for the
high-energy frames selected by the detector.

Each fit reproduced the original 96 training and validation captures. The full
replay on the PCIe A100 used the pinned original Sophon Talker, continuous PCM,
original and zero controls, and primary and wider corrections. CPU Whisper and
CTC checked all 32 validation scripts (707 words) in each scored arm. These are
repeated diagnostic panels. Browser verification covered 96 WAVs per panel.

| Primary training target | Median reduction on selected targets | Summed power reduction across targets | Sites with peak at least 3 dB quieter | Validation |
| --- | ---: | ---: | ---: | --- |
| Median, 7.88 dB | 3.17 dB | 0.33 dB | 2/31 | 9/10, below 6 dB |
| Median with power penalty | 5.56 dB | 0.51 dB | 7/31 | 9/10, below 6 dB |
| Upper quartile, 12.60 dB | 9.28 dB | 0.82 dB | 9/31 | 10/10 |

The third primary fit kept Whisper edits at 10 and changed CTC from 38 to
37. Median change over the entire gap core was only 0.02 dB. Direct nonblind
model listening to both versions of clause 07 and list 04 found residual thumps
and flutter. The 75 Hz peak 80 ms past the selected frames before “patch” was
inside a protected speech interval. Extending edits there risks changing speech.

On the 32 previously used transfer scripts (704 words), the primary fit passed
8/10 checks. Selected reduction was 8.50 dB, summed reduction 1.82 dB, median
core reduction 0.06 dB and 6/25 peaks improved by at least 3 dB. CTC stayed at
59 edits. Whisper rose from 35 to 36 on list 01, failing both content checks.
The changed transcript region and its 100 ms margins were identical in the PCM.
The wide arm added one Whisper and one CTC edit. Neither arm advances.

Across the two panels, the detector selected the original eligible low-band
maximum at 10/31 and 10/25 pauses. Fifteen peaks came after the last selected
eligible frame, three before the first, and 18 sites had no selection. Average
per-site power coverage was 34.7% and 40.2% including misses.

### Conversational laughter and re-entry

The strict AMI search found no usable pairs. ICSI provided 72 pairs on 41
headset recordings with disjoint speakers and meetings. Each laugh has a plain
pause on the same microphone with different words. Word boundaries bracket the
event. Model review of all 46 marked training clips flagged 17 impacts, 15
distinct chuckles without a flagged impact and 14 uncertain cases. Preserve
these weak labels for timing work. Do not reconstruct their background noise.

The CPU detector receives the preceding word end. Every 20 ms it predicts
speech from past audio. It needs a first detection within 160 ms in at least
half of each class with at most 5% early. The first model hit 18/46 laughs and
23/46 plain pauses across ten training speaker folds. With a preceding speech
reference and 80 ms of accumulated evidence, hits rose to 26/46 and 29/46.
Two validation speakers yielded 0/6 after laughter (three early) and 4/6 plain.
Two recordings ended only 90 and 180 ms after the annotated return.

An additional run used 27 supported synthetic laughs with 16 distinct controls
from the first 144 recordings. The ten folds still gave 26/46 and 29/46.
Validation gave 0/6 after laughter (two early) and 3/6 plain. The final 20
human pairs from five other speakers remain unscored. This experiment trained
a timing detector only. The synthesis model has no new laughter qualification.

### Matched ElevenLabs expression corpus

The three new Eleven v4 batches used 10,000 requested characters. All 252 requests
returned distinct original 24 kHz mono PCM16 WAVs totaling 716.48 seconds. The
subscription counter dropped during collection. The last snapshot showed
1,476 used and 8,524 available. We stopped at the planned character budget. The
provider counter alone cannot establish a billing total across that change.

Jessica and George each read 42 scripts with a plain control and two directions.
The 168 comparisons include 112 requested laughs, 12 breaths, eight sighs, eight
intimate or whispered readings, eight smiles, and four each for anger, fear,
relief, sadness and teasing. Each take received a shuffled model listening
review with the requested cue hidden. Of 112 requested laughs, 94 had distinct
laughter, 16 were ambiguous and two had none. None of 84 plain readings had a
distinct laugh. One was ambiguous. Five other expressive takes contained a
laugh, including three requested smiles. These observations are model judgments.
No human strength ratings were collected.

The two CPU clocks agreed exactly with the intended words in 206/252 takes.
After two interrupted extraction jobs, a later interruption and a restart from
four saved records, all inputs had both clocks. The archive preserves all
misses, original timings, strength requests, hearing notes, pitch, harmonicity,
spectral contours and word attacks. Its three separately balanced tasks are

| Task | Eligible | Script families |
| --- | ---: | ---: |
| Word onsets with both timings and exact transcripts | 1,272/1,656 | 42 |
| Same-word changes in pitch and harmonicity | 615/1,104 | 37 |
| Internal laughter followed by supported speech | 31/168 comparisons | 13 |

The return set covers 18 George and 13 Jessica comparisons. Its denominator
includes other delivery directions, opening and ending cues, ambiguous events
and failed timings. All 261 archive entries were accounted for, all original
audio matched byte for byte and each task's weights sum to one with equal
mass per eligible family. A rebuild from the pinned inputs reproduced the archive byte for byte. See the [reproduction instructions](presentation/README.md#build-matched-laughter-return-and-expression-training-data).

An earlier single George recording used 13 characters on the prior allowance.
It contains a chuckle and “Wow!” but the two transcripts disagree. Keep it
separate with zero timing weight. It is outside the 252 recordings above.

### Past-audio word evidence and peak coverage

Two CPU fits added letter probabilities from the pinned English CTC model.
Each decision used up to 640 ms of prior audio at 20 ms intervals. Both fits
kept the same ten training speaker folds, two validation speakers,
160 ms timing tolerance and 5% early-trigger limit. The second reset the CTC
history at the supplied preceding word end.

| Return model | Training laugh / plain hits | Validation laugh / plain hits | Early validation laughs |
| --- | ---: | ---: | ---: |
| Preceding-speech acoustics | 26/46, 29/46 | 0/6, 4/6 | 3 |
| Acoustics and CTC history | 23/46, 28/46 | 0/6, 3/6 | 2 |
| Acoustics and CTC from the preceding word end | 29/46, 32/46 | 1/6, 5/6 | 4 |

A diagnostic CTC and Whisper alignment on the same 12 validation clips
supported 0/6 intended laugh return words and 3/6 plain return words.
Keep the original results and labels. The contemporary comparison needs
longer, unambiguous post-event speech. The final 20 human pairs stayed sealed.

Three four-fold CPU pause fits compared energy-weighted gap labels, direct
low-dominant target labels, and gap labels with audio from the first decode.
They reached 16/64, 7/64 and 15/64 eligible peaks respectively. All three kept
speech actions at 10/20,715 frames. None passed the 32/64 training peak coverage
gate, so no validation replay or new acoustic checkpoint was produced.

### Same-script native laughter baseline

The already reserved evaluation Talker captured 56 original-level WAVs across
28 training families. Each script had one plain and one point-laughter reading
in the default clone. CTC edits increased from 8 to 17 over 189 words with
the cue. Whisper edits dropped from 10 to 9. Both recognizers were exact on
18/28 plain and 15/28 cued takes. Twelve pairs had exact words and supported
brackets in both versions. On those 12, the cued interval was a median
830 ms longer. A longer interval may include silence, breath or laughter.
The recordings provide a matched starting point for synthesis training.
Five families also have a supported internal laugh return in the first
synthetic archive. The coarse audio-event screen marked 25/28 cued recordings
and 8/28 plain controls. The cross-domain false-positive rate makes it unsuitable
as a native release gate.

### Follow-up collection for speech through laughter and longer returns

The next approved collection found 8,524 credits available after the previous
collection. It registered 126 requests totaling 8,426 characters across
21 fresh script families. These cover speech through laughter, longer laughter
and breath recoveries, fear, anger, restraint, breathy or whispered delivery,
and cadence. The provider reported 1,152 credits left after all requests.

Scribe supplied event proposals on 12 recordings and rejected subsequent
requests with HTTP 401. The local YAMNet screen measured all 126 originals.
The cutoff from the earlier 84 plain controls yielded 4/84 positive and
73/94 positive among earlier laugh takes with positive model impressions.
At that cutoff, 45/60 new laugh-directed takes and 5/42 new plain takes
were positive. Five of six Scribe laugh tags overlapped a positive YAMNet
window. These names and times are automated evidence. Manual listening
judgments on the follow-up recordings are pending.

Both CPU word clocks measured all 126 takes and returned the exact intended
words in 94. The archive contains 925 usable word onsets and 443 paired pitch
and harmonicity measurements. It also includes word-duration deltas and the
raw event windows. None of the six Scribe laugh tags overlapped a word supported
by both clocks, so the new material contributes no supervised speech-through-
laughter labels. The two archives contain 378 distinct takes totaling
1,228.88 seconds.

### Human speech-laugh anchors and native tag behavior

The ICSI publisher distinguishes standalone vocal sounds from comments on
speech delivered while laughing. The comments do not supply event timings.
We linked them to publisher segments and kept explicit word counts separate
from comments about a whole segment. The contributed NXT archive includes
speech quality and other annotation tiers. Its published files did not supply
word-level laugh boundaries for these clips. [ICSI downloads](https://groups.inf.ed.ac.uk/ami/icsi/download/) · [Laughter annotation study](https://www.cs.cmu.edu/~kornel/pubs/laskowskiINTERSPEECH2007_B.pdf)

The existing channels yielded 22 training pairs across five speakers and one
calibration pair. Each pair uses laughter-marked and unmarked speech on the
same headset with nonoverlapping clips. Unmarked speech may contain a laugh.
The annotation scan found 63 additional segment candidates across 15 speakers
outside the reserved meetings and speakers. Three had explicit lexical scopes.
All three new SPHERE file decodes match the publisher's sample counts and PCM
checksums. Combining them with the two earlier explicit clips yielded seven
marked words. CTC and Whisper jointly support three of the publisher word
intervals. Four are retained with publisher support only. The final test
speakers were excluded from extraction.

The CPU audio-embedding rankers learned on matched clips and left one
conversational speaker out per fold. The human-only and mixed human plus
Expresso arms each ranked 18/22 conversational pairs in the intended direction.
The existing audio-event screen ranked 16/22. On 26 read pairs from two held-out
Expresso actors, the screen ranked 24, the human-only ranker ranked 22, and
the mixed ranker ranked 21. The single calibration pair failed all three.
There was no change to the cue timing detector or the deployed voice.

The original Talker rendered 104 takes comparing plain, point laughter and
two spans starting at the same requested word. The short span covers up to
three words. The longer span covers the remainder of the text. All 56 repeated
plain and point controls reproduced their prior WAVs byte for byte.

| Reading on the same 24 training scripts | Exact on both clocks | CTC edits | Whisper edits | Median added duration |
| --- | ---: | ---: | ---: | ---: |
| Plain | 15/24 | 8 | 9 | 0 ms |
| Point laughter | 12/24 | 16 | 9 | 1,080 ms |
| Three-word span | 12/24 | 13 | 12 | 480 ms |
| Remaining-text span | 15/24 | 12 | 7 | 320 ms |

Each row contains 165 reference words. The remaining-text span worsened five
individual scripts on CTC and one on Whisper relative to plain. Ten of 24 had
exact words and support for every word inside the intended span on both clocks.
An explicit span and a shorter change in duration motivate closer cue review.
The measurements do not establish audible laughter during those words.

Sending the neutral prefix 240 ms before the span produced PCM before the
second text packet in 13/19 cases. Both clocks recovered the complete prefix
in 16/19 split runs and 15/19 whole-input runs. On 137 total words, CTC edits
rose from 8 to 32 and Whisper edits from 8 to 23. Fifteen of the 19 whole-input
renders matched the earlier lab originals exactly. The loopback worker sent
first PCM at a median 64.29 ms for whole input and 66.03 ms for split input.
These are request-to-worker PCM measurements. The split input is rejected for
voice qualification because it damaged whole-line word retention. Nine paired
lines accumulated more combined edits. Recognizer transcripts include repeated
clauses and added speech near the end of some requests.

### Word-aligned spectral fit on matched laughed readings

The registration paired plain and laughed readings of the same script from the same Expresso actor. There were 23 fitting pairs from two actors and 16 validation pairs from two other actors on different scripts. Both independent word clocks processed all 78 human waveforms and 78 original Talker waveforms. The native comparison used the pinned default clone. All 78 archived Talker recordings replayed byte for byte, including on the pass that captured the 80-bin mel sequences and HiFT window schedule. Only training pairs contributed to the fitted coefficients and activity floor.

The fit used 95 of 169 training words across 22 of 23 registered scripts. Each word needed an overlapping interval from both recognizers on all four recordings. The same requirement yielded 69 of 128 words across all 16 validation scripts. The training target is the remaining difference between human and native changes in gain-relative mel bands. The estimator weights actors and scripts equally and uses the current and preceding native frame. The residual applied before the original HiFT is bounded to 1.5 dB per mel bin at full strength. It uses no recognizer output or transcript at inference.

| Estimated mean band error | Stock | Constant correction | Half strength | Full strength |
| --- | ---: | ---: | ---: | ---: |
| 95 training words | 5.03 dB | 4.86 dB | 4.87 dB | 4.73 dB |
| 69 validation words | 5.25 dB | 5.19 dB | 5.18 dB | 5.13 dB |

All 48 held replays finished. Zero strength preserved every original waveform hash. Both positive strengths preserved the pitch, excitation and PCM length on each held script.

| Held original-level PCM | Zero | Half strength | Full strength |
| --- | ---: | ---: | ---: |
| Mean spectral error on 69 supported words | 5.254 dB | 5.233 dB | 5.225 dB |
| CTC edits over 128 words | 27 | 26 | 27 |
| Whisper edits over 128 words | 18 | 17 | 49 |
| Exact on both clocks | 6/16 | 6/16 | 6/16 |
| Scripts with more CTC edits than zero | 0/16 | 1/16 | 2/16 |

Both strengths worsened spectral matching on actor ex03 and improved it on ex04. At full strength, the measured average improvement was 0.029 dB compared with the estimated 0.122 dB. One full-strength clip caused Whisper to repeatedly transcribe the same unrelated word and contributed all 31 added net Whisper edits. CTC improved on that clip from five to three edits. The waveforms had equal 6.16-second duration. Keep the recognizer disagreement in both denominators. Neither strength qualified on word retention, and the result supplies no independent rating of audible laughter or nuance.

Reuse `word-aligned-laugh-fit.iGzNwr`. Its `plan.json`, `capture-registration.sha256`, all clock and mel evidence manifests, `fit-pins.json`, `fit-evidence.sha256` and `held-evidence.sha256` bind the run. The fit weights have SHA-256 `708cdfe6504d02bce1f11c096ec5bf38290797f6f015e576177889218f2b3d76`. The holdout score reuses archived CTC and Whisper results for the exact-zero waveforms and runs both word clocks on the 32 distinct positive-strength renders. The measured score is `held/scores.json`, SHA-256 `287b406d6eaffe307cb8a31a50c7fcaf451f80019281899d4cde9b0dfa421b20`. All outputs here are from the continuous native decoder, before the speaker. The next comparison should supervise the actual native HiFT response and keep these actors and scripts outside the fit.

### Fit against native HiFT waveforms

The follow-up recovered the original pitch-derived excitation on 39 directed recordings using the archived decoder schedules. The frozen, differentiable HiFT replay reproduced every stock PCM sample before training. A causal spectral correction with 136 fitted coefficients learned against the rendered waveform on 95 supported words across 22 scripts. The fit penalized changes to the spectrum and sample differences outside the supported word interiors. It completed 66 updates with finite gradients. The mean training objective was 0.4793, 0.4796 and 0.4714 over the three epochs.

The first held replay stopped on its prefix-equivalence check. Matrix multiplication rounded the same frame differently with different prefix sizes. The replay switched to a fixed per-frame reduction and reused the 66-update checkpoint byte for byte. The largest observed prefix difference was `2.3842e-7` in mel amplitude. All 48 held renders then completed with the original pitch, excitation, sample counts and packet locations. Zero strength reproduced all 16 stock WAVs. The second lease verified release after replay without another optimizer update.

| Held original-level PCM | Zero | Half strength | Full strength |
| --- | ---: | ---: | ---: |
| Mean spectral error on 69 supported words | 5.254 dB | 5.249 dB | 5.243 dB |
| CTC edits over 128 words | 27 | 27 | 25 |
| Whisper edits over 128 words | 18 | 18 | 17 |
| Exact on both clocks | 6/16 | 6/16 | 6/16 |
| Scripts worsened on either clock | 0/16 | 1/16 | 0/16 |
| P95 one-sample step relative to neighboring P99, 243 original packet joins | 0.745 | 0.739 | 0.734 |

The full-strength word gains came from one line, which still had errors. Both held actors improved slightly on the band metric. The modest spectral change and packet-step measurements do not establish an audible gain. On the same 69 words, median absolute disagreement between human and native neutral-to-laughed duration changes was 20 ms on CTC and 80 ms on Whisper. Keep both clocks when choosing timing targets.

Full strength passed the held lexical screen and has a 16-pair blind comparison with stock using all 32 original-level WAVs. Half strength added Whisper edits on one script and remains held. Independent listeners must judge audible laughter during speech, words, and naturalness. This comparison is between two Phosphor arms.

The receipt is `word-laugh-waveform-fit.F1DFRf`. It contains the exact first optimizer source, training log and checkpoint under `first-fit/`, their `optimizer-evidence.sha256`, the fixed replay in `held/summary.json`, the two-clock comparison in `held/scores.json` and native joins in `held/seams.json`. The unchanged checkpoint is SHA-256 `dd937444afb95a4ffaf28309617bed8a8900e8a40c453d8313cee3b5d3feebaa`. The held score is SHA-256 `0ccb24a863528abb38b8687b9c9309a986eaac292decb8aa3b578ce233c2635a`. Chromium verified all 32 WAVs and the 16-row ratings export in `blind/`. Keep the organizer key outside that directory.

### Pitch and periodicity labels for the same readings

Praat extracted 10 ms pitch and harmonicity contours from all 156 archived human and Talker takes. Each file has a source waveform digest and a feature digest. Requiring independently supported words and at least three voiced frames in each of the four readings retained 82 of 95 fitting words and 54 of 69 held words. The targets are relative to each speaker's own plain reading. On the 54 held words, median absolute pitch movement was 3.12 semitones in the human recordings and 2.07 in original Talker. The median absolute paired difference in movement was 3.64 semitones. The corresponding paired difference in harmonic-to-noise change was 5.29 dB. Use `word-dynamics/labels.json` and the archived contours in the same receipt for the next pitch and excitation fit. Preserve the voiced-word eligibility mask and the held speakers. Transient unvoiced laughter and listener-perceived expression need separate evidence.

### Calibrated native pitch and excitation

The next fit used all 82 voiced training words across 22 scripts. It measured symmetric changes to native F0 at ±1 semitone and to the noise component of the harmonic source at ±3 dB. A shared causal controller learned from the resulting two-by-two waveform response at each word. The native mel input stayed fixed for this comparison. The controller used no word text or recognizer timings when rendering.

All 64 held replays retained the original packet locations and duration. The 16 zero-strength controls matched the original WAVs byte for byte and reused their two archived word scores. Both clocks scored all 48 new waveforms. All 54 held words retained measurable voiced intervals in every arm.

| Held original-level PCM | Zero | Half | Full | Pitch only |
| --- | ---: | ---: | ---: | ---: |
| CTC edits over 128 words | 27 | 28 | 24 | 24 |
| Whisper edits over 128 words | 18 | 11 | 13 | 12 |
| Scripts with more CTC edits | 0/16 | 2/16 | 0/16 | 0/16 |
| Scripts with more Whisper edits | 0/16 | 1/16 | 1/16 | 1/16 |
| Median absolute pitch-change error, semitones | 3.641 | 3.743 | 3.753 | 3.753 |
| Median absolute harmonicity-change error, dB | 5.295 | 5.537 | 5.542 | 5.541 |
| P95 packet step relative to local P99, 243 joins per arm | 0.745 | 0.806 | 0.773 | 0.774 |

All settings missed the per-script word or acoustic checks. In fitting, the median signed diagonal response to one commanded excitation semitone was only about 0.014 measured semitones. The median harmonicity response to a commanded dB of source noise was about −0.0002 dB. The near-identical full and pitch-only acoustic results motivate testing the native mel detail and excitation jointly. These are local measured responses with the archived render schedule.

Reuse receipt `word-laugh-excitation-fit.zSUE8n`. Its `calibration/summary.json` contains the complete symmetric probes and admitted word responses. The scored holdout is `held/scores.json`, SHA-256 `7463755f59ff1bda2fe2638a9c9a413f8e9a345d5a340785cf1eaf77e339cc03`.

### Native mel and excitation pitch coupling

On eight training scripts selected by transcript hash, compare the archived excitation-only probes with symmetric ±1-semitone shifts of lower-frequency mel detail. Preserve the broader mel envelope and keep the correction bounded. The coupled arm applies both changes with the original native PCM schedule. All 32 new probes rendered and 34 words remained voiced and measurable in every comparison.

| Signed measured semitones per commanded semitone | Actor ex01, 16 words | Actor ex02, 18 words |
| --- | ---: | ---: |
| Excitation only | 0.0002 | 0.0132 |
| Mel detail only | 0.2344 | 0.4089 |
| Coupled | 0.2547 | 0.4876 |

This demonstrates stronger pitch response on the fitting speakers. The held actors and scripts did not participate. Retain the symmetric probes under `coupling/` in `word-laugh-excitation-fit.zSUE8n` and reuse them to fit and score the coupled control. The calibration does not establish word retention or perceived laughter.

### Held comparison of the coupled pitch fit

The coupled fit reused 16 joint probe WAVs and all 44 source-noise probe WAVs. It generated the missing 28 joint probes on fitting actors. The shared controller fit 81 supported words and retained the same 16 held scripts. All 64 replays had the original packet locations and durations, and all 16 zero-strength WAVs were byte-identical. The two clocks scored 48 new waveforms. The test interpreter initially selected an incompatible NumPy and Numba pair. Computing the native Slaney centers without librosa reproduced all 80 centers and all 32 half- and full-strength held mel tensors exactly.

| Held original-level PCM | Zero | Half | Full | Mel only |
| --- | ---: | ---: | ---: | ---: |
| CTC edits over 128 words | 27 | 27 | 28 | 26 |
| Whisper edits over 128 words | 18 | 9 | 9 | 11 |
| Scripts with more CTC edits | 0/16 | 1/16 | 1/16 | 2/16 |
| Scripts with more Whisper edits | 0/16 | 0/16 | 0/16 | 1/16 |
| Median absolute pitch-change error over 54 words, semitones | 3.641 | 3.666 | 3.798 | 3.689 |
| Median absolute harmonicity-change error over 54 words, dB | 5.295 | 5.801 | 5.895 | 5.371 |

No arm passed per-script word retention and acoustic transfer. Every arm retained measurement support for all 54 held words and had zero steps over three times the nearby P99 on 243 packet joins. The full-strength pitch response was a median 0.129 semitones against a median required change of 3.641. It reduced pitch error on 25 words and increased it on 29. Even on training words, the estimated mean pitch error fell only from 4.880 to 4.825 semitones. A stronger mechanical pitch response did not yield the required text- and cue-dependent trajectory in the held panel. Reuse the aligned word targets for earlier Talker conditioning and retain the same separate held actors.

The receipt is `word-laugh-coupled-fit.WMTsWb`. The held score is `held/scores.json`, SHA-256 `6d81ef2c181fead246e345513e337af6fca79346e5584a38815e72b6cf8c6c25`. The signed response is in `held/transfer-diagnostic.json`. The archived as-run source, fit plan, calibration hashes and mel equivalence receipts preserve the earlier results and the verified dependency change.

### Native Talker laughter trajectory fit

The next fit recovered the original cue-conditioned text memory from the saved tagged text and verified the original token IDs and cursor geometry. It used the existing Talker frames, HiFT pitch reference and native E2 windows. A rank-eight residual modifies only text-memory positions marked by the native laughter span compiler. Neutral text, unmarked positions and zero strength bypass the residual. Training used a frozen E2 derivative anchored to the original measured mels. The objective matched the human versus native word-pitch shifts while preserving speech codes, surrounding acoustics, cursor advance and stop decisions.

The fit completed 44 updates on 78 words in 22 scripts from two actors. Four word targets lacked sufficient support on the native pitch predictor. The first attempt stopped before optimization because its eager pitch predictor was still in float32. Rerunning with the native float64 predictor matched the released inference path. The first held attempt loaded the Talker module before setting one scheduler slot and produced no audio. The corrected held worker reused the completed checkpoint and the original seeds.

| Fresh Talker generation on 16 held scripts | Zero | Half | Full |
| --- | ---: | ---: | ---: |
| CTC edits over 128 words | 27 | 25 | 21 |
| Whisper edits over 128 words | 18 | 17 | 17 |
| Exact on both word clocks | 6/16 | 7/16 | 7/16 |
| Scripts with more CTC edits | 0/16 | 1/16 | 2/16 |
| Scripts with more Whisper edits | 0/16 | 1/16 | 2/16 |
| Median absolute pitch error on 54 words with both clocks | 3.641 st | 3.668 st | 3.966 st |
| Scripts changing duration by at least one second | 0/16 | 2/16 | 4/16 |

All 64 waveforms reproduced their own PCM with the native saved-frame replay. All 16 neutral and 16 zero-strength controls also matched the original archived recordings and reused their word scores. The 32 positive-strength waveforms had new word checks. At full strength, the text cursor departed from stock on 12/16 lines, at a median first divergence of 16 Talker frames. Duration changes ranged from −3.24 to +3.24 seconds. Aggregate edits improved but individual lines and the measured pitch target worsened. Hold both strengths. Use the captured generated frames and cursor traces to compare teacher-forced and generated-history rehearsal before another memory fit.

The receipt is `word-laugh-text-trajectory.x4omBY`. `training-evidence.sha256` and `held-evidence.sha256` pin the fit and full generation. `held/scores.json` is SHA-256 `d4e5f00a2a5ddc29a54368d1eb696ff2222f97dc615e920361a75d82e6c7a7f7`, and `held/rollout-timing.json` has the paired native cursor and duration summary.

### Rehearsal on generated Talker histories

The saved text-memory checkpoint generated 44 fitting-script rollouts at half and full strength using the pinned original seeds. All 44 replayed byte for byte. Only ex01 and ex02 participated in training. We reused original acoustic frames where a generated history lacked a corresponding text cursor and excluded those positions from the associated history loss. Aligning by cursor and relative dwell retained 1,423 of 1,540 frame histories. The fit completed 44 updates on 78 supported pitch words across 22 scripts. It paired the original pitch objective with codec and timing preservation under generated acoustic histories. Held inference let the native Talker choose its own acoustic frames, cursor and stop as usual.

| Generated-history fit on 16 held scripts | Zero | Half | Full |
| --- | ---: | ---: | ---: |
| CTC edits over 128 words | 27 | 29 | 29 |
| Whisper edits over 128 words | 18 | 16 | 17 |
| Scripts with more CTC edits | 0/16 | 4/16 | 3/16 |
| Scripts with more Whisper edits | 0/16 | 1/16 | 2/16 |
| Matched voiced word coverage | 54/54 | 53/54 | 54/54 |
| Median pitch error in semitones | 3.641 | 4.108 | 3.941 |
| Median zero-strength error on the same voiced subset | 3.641 | 3.583 | 3.641 |
| Duration changes of at least one second | 0/16 | 4/16 | 5/16 |

All 64 fresh waveforms replayed with identical PCM, including 32 neutral and zero controls that matched the archived stock. At full strength 13/16 cursors diverged from the original stock, compared with 12/16 before rehearsal. The duration range widened from −3.24 to +3.24 seconds before rehearsal to −3.40 to +5.52 seconds after it. The fitting-script rehearsal failed to improve held clock stability or bring the pitch target closer than stock. Hold the checkpoint. The receipt is `word-laugh-rollout-rehearsal.Ryealy`; the held score at `work/held/scores.json` has SHA-256 `c3e02f91fed3211b28c397ce8b7c1d8c1f3319affe29a4823bd33001c17fd1e4`. Keep the fresh on-policy training histories and their provenance with the existing neutral controls.

### Graded word targets across expressive directions

The two verified ElevenLabs archives contain 378 original recordings and 126 same-speaker, same-script plain, light and strong triplets. The join excluded all 120 registered provider-comparison texts. The two word clocks were exact at all three strengths on 75 triplets. Two of those had no voiced word supported at both strengths, leaving 73 eligible triplets and 434 matched words. All 434 had duration measurements from both clocks. The 12 requested directions include laughter, speech through laughter, breath, fear, anger, intimacy, sadness, teasing, sigh, relief, restraint and cadence. Coverage ranges from a single cadence triplet to 37 laughter triplets.

Stronger cues produced a greater pitch change in the same direction on 167 of 434 words. Keep the signed changes at both strengths, including reversals. The package balances total training weight across directions, balances available speakers within each direction and retains all 53 excluded triplets with reasons. Requested style and strength, automated evidence and listeners' judgments remain separate. Reuse `graded-expression-triplets.HxJ95P/triplets.json`, SHA-256 `093b218298c0b27ea826380bfca817f3eaff360deb36cfce196d3c0473748ee9`. Both archives and every original WAV digest verified. The two joins reproduced byte for byte.

### Shared graded native delivery

The 73 eligible provider triplets reduce to 48 distinct scripts. The registration assigns 41 scripts to the optimizer and reserves seven, one per direction with multiple scripts. The two provider voices can recur across the split. This measures transfer to held wording. The 120 provider benchmark texts remain separate. Store the complete registration and all 48 original default-voice captures under `graded-native-delivery.OTH2fF`. All native mel captures reproduced the original continuous PCM byte for byte. The two CPU word clocks admitted 248 aligned fitting words and 41 held words. After checking native voicing, the optimizer used 222 of the 248 fitting words. The registration preserves all directions, including those with one script and therefore no held case.

The shared rank-eight condition adjusts delivery through the original Talker model. The fit learns a separate bounded vector at the two supported strengths, 0.5 and 1.0, under a shared basis. Each script contributes one update at each grade. Per-word training uses signed pitch motion, a lagged waveform periodicity proxy through the native HiFT windows, and the Talker's expected advance as a proxy for changes to both measured word durations. Fixed history and cached E2 context anchor the derivatives. Codec retention and stop/advance regularizers constrain drift. These measurements describe the optimizer and its surrogates. Qualification uses fresh autoregressive speech and measures pitch, harmonicity and both word durations from the resulting waveform.

The fit completed 82 updates with 6,332 MiB peak CUDA memory reserved under the broker scope. The checkpoint digest is `c7bf75800d581ddfff0bc1481bf08b9424d7f90eb602e36468afa4d33eb9260c`. The receipt retains a supervisor startup race, an incompatible cadence tensor dtype and a separate release invocation failure. The final optimizer completed once. The broker release and checkpoint digest were then independently verified without another fit. [Fit summary](/eval/fine-tuning-suite/sophon-voice/receipts/graded-native-delivery.OTH2fF/fit-3/summary.json) · [Aligned labels](/eval/fine-tuning-suite/sophon-voice/receipts/graded-native-delivery.OTH2fF/fit-3/aligned.json)

Generate all 28 held recordings using `capture_graded_native_delivery.py`. Each script shares the same seed across fresh stock, explicit zero, light and strong arms. Compare the zero and stock PCM and frame tensors. Use `score_graded_native_delivery.py` after both CPU clocks finish. It preserves word edits for each line and arm, matched acoustic errors and the denominators of unavailable word-level measurements. Train and qualify only on the matching registration and original native voice. An independent provider listening panel and a microphone-to-speaker gate are separate release requirements.

The expanded registration checks 127 unique George and Sarah PCM references feeding 60 grade triplets. Multiple directions share an exact native capture while the full script stays in one split. The supplemental optimizer intake has 28 cases across three scripts with 163 aligned targets. Its additional held script has ten directions and 68 aligned targets. The frozen 120 provider comparisons and 30 independent packet tests are outside the optimizer. The original 41 training cases and seven held cases retain their roles. Pass the supplemental root and its registration and mel digests with `fit_graded_native_delivery.py --additional`. The fit binds both manifests and checks that the original voice and model match. Run each held registration with the same sealed weights. Match its capture and score to its own manifest. [Additional registration and word coverage](/eval/fine-tuning-suite/sophon-voice/receipts/graded-provider-expansion.yt8RtJ/registration-coverage.json)

The expanded fit completed 138 updates across 69 cases and 18 directions. The original voice supported 359 voiced targets out of the 411 aligned fitting observations. Peak CUDA reservation was 6,674 MiB, and the broker verified release before held generation began. [Fit receipt](/eval/fine-tuning-suite/sophon-voice/receipts/graded-provider-expansion.yt8RtJ/fit-1/summary.json)

All 17 zero-strength controls matched their stock frames and PCM byte for byte. Both word clocks and Chromium verified all 68 fresh held takes. The original seven cases kept all CTC word counts. One light laugh added two Whisper edits at the opening. Strong pitch error fell from 2.46 to 2.24 semitones against stock across 39 matched voiced words. The matched comparison with the earlier fit on those same words moves strong median pitch error from 2.34 to 2.24 and harmonicity error from 1.89 to 2.47 dB. The median paired strong pitch error change is +0.02 semitones. [Original held audio](/eval/fine-tuning-suite/sophon-voice/receipts/graded-provider-expansion.yt8RtJ/original/held-presentation/index.html) · [Comparison with the earlier fit on matching cells](/eval/fine-tuning-suite/sophon-voice/receipts/graded-provider-expansion.yt8RtJ/original-paired-change.json)

The ten directions on the additional held wording showed two Whisper regressions at light strength and two at strong strength, with no added CTC edits. Strong pitch error rose from 5.69 to 6.10 semitones against stock across 56 matched words. Both medians worsened on pitch and harmonicity at both strengths. The four new word regressions had identical native cursors and duration to their matched stock. Three of these changed Whisper's rendering of “You knew” to “How do you know.” Compare emitted codes and continuous residuals on fresh fitting speech before the next retention fit. Keep these held clips outside it. [Additional held audio](/eval/fine-tuning-suite/sophon-voice/receipts/graded-provider-expansion.yt8RtJ/additional/held-presentation/index.html) · [Matched cursor and speech audit](/eval/fine-tuning-suite/sophon-voice/receipts/graded-provider-expansion.yt8RtJ/held-trajectory-audit.json)

All seven explicit zero controls matched their stock PCM and Talker frames. Both recognizers recovered every word in each of the 28 native clips. For 40 of 41 held words, both recordings supported a voiced pitch and harmonicity measurement. At light strength, median pitch error rose from 2.59 to 2.98 semitones and harmonicity error rose from 1.26 to 1.90 dB. At strong strength, those errors fell from 2.79 to 2.61 semitones and from 1.76 to 1.74 dB. Across all 41 words, median CTC duration error doubled at light strength from 10 to 20 ms. Strong CTC stayed at 10 ms, and both Whisper duration comparisons stayed at 20 ms. Retain the word and identity passes and the mixed acoustic results. The strong speech-through-laughter example “That was the parade? I counted one truck and a bird” had harmonicity error of 1.27 dB against 3.36 dB for stock on seven words. The same clip's pitch error increased. [Held scores](/eval/fine-tuning-suite/sophon-voice/receipts/graded-native-delivery.OTH2fF/held-verdict.json) · [Original-level listening report](/eval/fine-tuning-suite/sophon-voice/receipts/graded-native-delivery.OTH2fF/held-presentation/index.html)

On the same original audio, both recognizers supported 55 matched word starts per grade. The median change in 4–10 kHz local peak prominence was −0.10 dB at light strength and −0.06 dB at strong strength. The largest increases were 13.00 and 7.47 dB, respectively. The strongest full-strength increase occurred on “the” in the kettle sigh. Its waveform shows a several-cycle voiced attack, and the high-band rise overlaps that voiced region. These measurements locate spectral events for listening review on the exact PCM. Whole-clip playback and physical speaker evidence remain separate. [Paired onset measurements](/eval/fine-tuning-suite/sophon-voice/receipts/native-grade-response.PmzUJ9/previous-held-onsets/paired-onset-deltas.json) · [Waveforms and spectrograms](/eval/fine-tuning-suite/sophon-voice/receipts/native-grade-response.PmzUJ9/previous-held-onsets/onset-waveforms-and-spectra.png)

### Calibrate three strengths on actual generated speech

The shared fit used only one training script for eight directions. While broader supervision is assembled, the response experiment measures how each frozen direction transfers through the original autoregressive path. The registered grid uses the fitted light vector, a 50/50 blend, and the fitted strong vector, each at amplitudes 0.5, 1.0 and 1.5. Fresh stock plus the nine nonzero arms account for 410 native recordings on the 41 fitting scripts. Each script uses a shared seed and independent stream phase across arms. Start `run_native_grade_response.sh` under the Observatory and use `score_native_grade_response.sh` to begin both CPU word clocks as each capture block closes.

The scorer compares all three curves on the same measurable word and axis cells. It preserves original word counts and explicit missing cells, applies the same threshold to both recognizers across every script and curve strength, and averages endpoint error within directions before weighting the directions equally. The low and high endpoints compare against the two available provider acoustic labels. The middle amplitude provides an ordering observation. Judge adjacent levels by their signed movement along the measured strong reference change. Preserve the 75% ordering gate and report the number of measured cells out of the registered denominator. A lexically clean result remains diagnostic if it misses the endpoint or ordering conditions. The seven script-held cases are rendered after the selection receipt seals. [Response registration](/eval/fine-tuning-suite/sophon-voice/receipts/native-grade-response.PmzUJ9/plan.json)

All 410 registered captures replayed exactly. All curves used the same 892 of 1,024 registered word and axis measurements. The light, blended and strong vectors ordered 59, 71 and 58 of 123 adjacent steps, respectively. They added 18, 13 and 18 script-strength-clock word regressions. Every curve missed at least one provider endpoint improvement. The fit has no admitted curve, and the seven held scripts stayed outside the selection.

Across 369 conditioned fitting recordings, 42 added edits on at least one clock across 14 scripts. Thirty-one of these failures matched the original stock cursor trace, and all 42 have a lexically retained nonzero grade on the same script. Pairing each failure with the closest retained condition leaves 31 pairs with identical text cursors, adapter windows and decoder batches. Use `probe_graded_codec_residual.py` for this training-only cohort. It requires exact PCM reconstruction of both controls, then exchanges each E2 component separately while preserving the original schedule. [Training selection](/eval/fine-tuning-suite/sophon-voice/receipts/native-grade-response.PmzUJ9/selection.json) · [Word drift and matched training controls](/eval/fine-tuning-suite/sophon-voice/receipts/native-grade-response.PmzUJ9/grade-training-word-drift.json)

Both original controls reconstructed byte for byte in all 31 matched pairs. The CPU clocks scored 62 new hybrid WAVs and reused the original pinned scores for the 62 exact controls. One pair already had identical emitted codes. Substituting the retained hard codes recovered the stock word-edit counts on both clocks in 21/31 pairs. Substituting the retained continuous residual recovered both in 11/31. On the 23 CTC failure pairs, the code and residual substitutions recovered 14 and nine respectively. On the ten Whisper failure pairs, they recovered nine and three. The failure scopes overlap. This identifies the hard codes as the first lexical supervision target for the next graded fit. Preserve the independent residual path and continue measuring its effect. Train on the eligible contrasts and the verified local anchors, then regenerate speech through the original autoregressive path before applying the held and provider gates. [Independent component scores](/eval/fine-tuning-suite/sophon-voice/receipts/native-grade-response.PmzUJ9/codec-probe-verdict.json) · [Original-level listening report](/eval/fine-tuning-suite/sophon-voice/receipts/native-grade-response.PmzUJ9/codec-presentation/index.html)

The next optimizer registration seals the 21 code contrasts confirmed by both clocks, 23 lexically retained grade rehearsals and 94 local acoustic targets. It retains the ten unresolved exact pairs for diagnosis and protects the seven held scripts. The source PCM and frame digests make repeat acquisition unnecessary. [Lexical rehearsal registration](/eval/fine-tuning-suite/sophon-voice/receipts/native-grade-response.PmzUJ9/graded-lexical-rehearsal-registration.json)

### Joint graded lexical rehearsal

`fit_graded_lexical_rehearsal.py` corrects the original delivery vectors with one shared low-rank map and a bounded direction offset. The code term anchors predictions to the original generated history and prefers the retained take's codes where the intervention restored word counts. The retained-grade term constrains codec logits, decoder detail and native timing on lexically retained takes. The acoustic term reuses the original Talker, E2 and HiFT training path on the joined pitch, periodicity and cadence targets. The 13 directions include smile, supported here by one local word. No inference rule selects a different tool, text or waveform for a particular script.

The first preflight stopped on a confirmed swap where the emitted hard-code indices matched. Inspection of the original speech-token projection found that the emitted feature uses up to three following code positions and two preceding positions. The second attempt was stopped during acoustic preparation. The final fit covers each position that can influence an emitted feature in the archived native window, including context around a removed emission row. The single emitted-code match enters that loss through its contributing context. The first two attempt logs and scoped GPU release receipts remain alongside the final fit.

The learned low, medium and high grades use the original light vector, its midpoint with strong, and the original strong vector plus the learned correction at each point. Run `capture_graded_lexical_rehearsal.py` on the same seven protected texts in a fresh process after sealing the fit and releasing the optimizer scope. The held panel includes stock, both prior grades and all three learned grades. Verify the 21 PCM controls against their archived stock and prior-grade WAVs. The two independent word clocks, the 75% adjacent order gate and the paired acoustic endpoints determine the development result.

The final fit completed 196 updates on 21 code contrasts, 23 retained rehearsals and 255 voiced targets across 54 acoustic examples. Its code loss covers 818 position occurrences in the original projection windows. Peak CUDA memory reserved was 7,320 MiB. On the archived provider training labels, 61 triplets supported the same signed acoustic projection. Of their 122 available two-step comparisons, 110 were ordered, and 49 triplets ordered both. This is a property of the two available reference strengths. The three-step development gate remains on fresh model generations. [Fit receipt](/eval/fine-tuning-suite/sophon-voice/receipts/graded-lexical-fit.tsTIvR/fit-3/summary.json) · [Reference ordering](/eval/fine-tuning-suite/sophon-voice/receipts/graded-lexical-fit.tsTIvR/reference-order.json)

All 42 fresh recordings replayed exactly. All 21 stock and prior-grade controls matched their archived PCM. CTC recovered every word. Whisper added one edit, at the high anger setting. The learned grades ordered 6 of 21 adjacent steps against the 75% gate. On the same 158 of 164 measured word and acoustic-axis cells, the low endpoint error fell from 0.2844 to 0.2670 and the high endpoint error rose from 0.2981 to 0.3278. The losses are dimensionless, direction-balanced Huber errors. These results leave the checkpoint experimental. [Held decision](/eval/fine-tuning-suite/sophon-voice/receipts/graded-lexical-fit.tsTIvR/dev-verdict.json) · [Verified original-level listening](/eval/fine-tuning-suite/sophon-voice/receipts/graded-lexical-fit.tsTIvR/held-presentation/index.html)

`audit_graded_pitch_transfer.py` replayed the original 42 held recordings to capture the native pitch predictor inputs. On the same independently aligned words, final waveform and predictor had the same pitch sign on 23/27, 26/27 and 26/29 measurable changes at low, medium and high grades. Across 36 matched words, the measured median absolute pitch movements were 0.30, 0.27 and 0.35 semitones. The native predictor measured 0.57, 0.26 and 0.43 semitones on those grades. The paired provider targets were 2.59 semitones at low and 3.26 at high on the same subsets. The predictor largely tracks the small changes at high strength. Increase the learned response and supervise order directly on training sequences while protecting the emitted code context. The held comparison stays a diagnostic input to this decision. [Pitch comparison](/eval/fine-tuning-suite/sophon-voice/receipts/graded-lexical-fit.tsTIvR/pitch-comparison.json) · [Matched response magnitudes](/eval/fine-tuning-suite/sophon-voice/receipts/graded-lexical-fit.tsTIvR/pitch-engagement.json)

The next registration preserves all 61 observed fitting endpoints. It admits 49 ordered groups for direct adjacent-step supervision and marks the middle target as interpolation between the two measured positive grades. The seven held scripts and the separate provider benchmark stay outside the optimizer. [Ordered strength registration](/eval/fine-tuning-suite/sophon-voice/receipts/graded-lexical-fit.tsTIvR/ordinal-anchor-registration.json)

### Direct three-step strength fitting

`fit_graded_order.py` starts from the three grade vectors of the lexical rehearsal checkpoint and fits shared low-rank corrections to all three. Each acoustic update computes the signed projection of pitch, periodicity and cadence change along the registered strong reference. The loss supervises individual grade targets, the three adjacent differences and a minimum positive movement on each ordered source group. The middle target comes from the measured endpoints. The code-repair and retained-history paths continue to use the original projection-aware decoder context. The first gradient preflight observed a kernel difference when the snapshot disabled gradients. The final recipe uses the same gradient-enabled native forward pass for the snapshot and each single-grade recomputation. Every update verifies agreement before applying the joint gradient.

The separate human intake verified 67 of 75 registered voiced contexts across four readers and 17 scripts. It added 33 anger and 34 happiness endpoints, with median absolute changes of 3.17 and 5.10 semitones, respectively. Pitch and periodicity were measured on the original 24 kHz mapped human PCM within independently supported words. Duration describes the shared aligned span. The original matched records provide one directed endpoint per affect. The input receipt keeps their native waveform and latent digests, and all 17 native mel captures replayed the original PCM byte for byte. [Human target measurements](/eval/fine-tuning-suite/sophon-voice/receipts/graded-order-fit.jICc1E/human-affect-endpoints.json) · [Exact native mel anchors](/eval/fine-tuning-suite/sophon-voice/receipts/graded-order-fit.jICc1E/human-native/mels/summary.json)

The fit completed 196 updates on 54 acoustic examples and 44 lexical rehearsals. Thirty-six acoustic examples carried measured order supervision. The two training passes ordered 54 and 48 of 108 steps. The 42 held WAVs replayed exactly, and all 21 archived controls matched. On the 158 shared word and acoustic-axis cells, held ordering improved from 6/21 to 10/21 against the 75% gate. Across 39 common voiced words, high-grade median absolute pitch movement increased from 0.35 to 0.39 semitones. The matching reference movement was 2.46 semitones. Both recognizers counted an added “that” on the strongest speech-laugh take. Its final-period cursor held for 20 native frames, and its duration rose from 3.88 to 6.96 seconds. The strongest anger take cleared both word checks in this run. Keep the trained weights experimental. [Held listening report](/eval/fine-tuning-suite/sophon-voice/receipts/graded-order-fit.jICc1E/held-presentation/index.html) · [Shared-cell comparison](/eval/fine-tuning-suite/sophon-voice/receipts/graded-order-fit.jICc1E/ordered-fit-paired-change.json) · [Terminal trace](/eval/fine-tuning-suite/sophon-voice/receipts/graded-order-fit.jICc1E/ordered-terminal-attribution.json)

A separate replay applied the previously published punctuation weights at their original setting to all 42 arms. All 42 replays were exact, the 21 archived controls matched, and 41 WAVs matched the unguarded run byte for byte. Only the high speech-laugh take changed. Its trailing “that” disappeared, and its duration fell from 6.96 to 5.72 seconds against stock at 3.88 seconds. Both word clocks reported zero edits across all 42 takes. The seven normalized scripts were absent from the punctuation fit's 80 training and 29 validation entries. Strength ordering remained at 10/21, and high-grade endpoint error was 0.29046 against the previous 0.28661. The combined candidate remains experimental. [Original-level listening report](/eval/fine-tuning-suite/sophon-voice/receipts/graded-order-fit.jICc1E/with-published-punctuation/held-presentation/index.html) · [Script overlap audit](/eval/fine-tuning-suite/sophon-voice/receipts/graded-order-fit.jICc1E/with-published-punctuation/punctuation-fit-script-overlap.json)

### Finish the matched provider reference inventory

The archive audit verified 11 canonical references per route out of 120. The older complete captures used different requests. Each route can resume 89 missing non-dictionary cases, comprising 5,688 submitted text characters before any new capture. The other 20 cases require verified pronunciation controls on both routes. The prepared per-case PLS files preserve the authored readings as aliases and remain drafts until the chosen voice is checked on both routes. The new reference runner accepts versioned locators and reuses the byte-exact old clips when the complete request matches. [Capture gaps and resume selections](/eval/fine-tuning-suite/sophon-voice/receipts/graded-order-fit.jICc1E/provider-resume/summary.json)

### Add same-reader human endpoints to the strength fit

The follow-up used the 196-update checkpoint as its warm start. The original voiced-frame eligibility check admitted 61 of the 67 new human words across 28 directed takes. The 252 updates kept all 54 existing graded acoustic examples and 44 generated lexical rehearsals. The human pairs supervised only the strong grade. The newly added happiness direction has an exact zero vector at low and medium strength. GPU 2 reserved a peak of 7,590 MiB and the broker verified release. [Fit receipt](/eval/fine-tuning-suite/sophon-voice/receipts/graded-human-endpoint-fit.t6QeVz/fit-1/summary.json) · [Checkpoint geometry](/eval/fine-tuning-suite/sophon-voice/receipts/graded-human-endpoint-fit.t6QeVz/checkpoint-geometry.json)

All 42 guarded held renders replayed exactly and the 21 controls matched their archives. On the same 152 acoustic measurements, ordering rose from 10/21 to 11/21 against a 75% gate. Low and high endpoint errors both rose, from 0.26679 to 0.28455 and from 0.30650 to 0.32312, respectively. Across 38 matched voiced words, median high-grade pitch movement rose from 0.33 to 0.40 semitones against a reference of 2.79. Five word-clock checks worsened across four takes. Both clocks again detected an extra sound transcribed as “tha” or “that” at the end of the strongest speech-through-laughter take despite the published punctuation advance. Its duration reached 6.64 seconds, compared with 5.72 seconds for the earlier guarded fit. [Held decision and tracks](/eval/fine-tuning-suite/sophon-voice/receipts/graded-human-endpoint-fit.t6QeVz/held-presentation/index.html) · [Common-measurement comparison](/eval/fine-tuning-suite/sophon-voice/receipts/graded-human-endpoint-fit.t6QeVz/ordered-fit-paired-change.json)

On the separate seven-script, two-reader endpoint panel, all 26 renders replayed exactly. Both recognizers scored every render and neither direction added a word edit relative to its comparator. Of 36 registered human contexts, 34 had enough human voicing for inclusion. On common Phosphor spans, 12/16 anger contexts put the median absolute pitch error at 2.54 semitones, up from 2.37 for the earlier strength fit. On 17/18 happiness contexts it moved from 4.62 at stock to 4.53. That compares one full-strength endpoint with stock. Lower happiness strengths and listener control judgments remain unqualified. [Measured transfer](/eval/fine-tuning-suite/sophon-voice/receipts/graded-human-endpoint-fit.t6QeVz/human-hold/scores.json) · [Listening report](/eval/fine-tuning-suite/sophon-voice/receipts/graded-human-endpoint-fit.t6QeVz/human-hold/held-presentation/index.html)

In original pre-speaker PCM, 55 common high-strength word-start windows put the 95th-percentile sample step at 2.94 times the local P99, up from 2.57. The corresponding high-band burst prominence moved from 28.59 to 29.46 dB. These measures describe sharpness near approximate word starts. Judgments about cracks and natural consonants require listening. In a separate analysis using only training readers and scripts, a fixed style offset predicted human pitch movement better than the tested linear combination of nearby native pitch, harmonicity and spectral features. Use fresh generated training histories to isolate word and timing regressions before increasing delivery magnitude further, preserving the held scripts and the independent listening requirement. [Word-start audit](/eval/fine-tuning-suite/sophon-voice/receipts/graded-human-endpoint-fit.t6QeVz/onset-followup.json) · [Context audit](/eval/fine-tuning-suite/sophon-voice/receipts/graded-human-endpoint-fit.t6QeVz/context-audit.json)

### Additional local word targets from archived readings

`prepare_local_grade_targets.py` recovered 98 voiced word targets from 36 of 51 previously rejected groups. Both recognizers support the target and its two neighboring words at all three grades. The three-word sequence occurs exactly once in every original transcript, and the independently supported spans are in order. Archive SHA-256 checks bind every word measure to its original audio. Two rejected groups overlap the existing held scripts and stay protected. The other 15 candidate groups still have zero usable local targets. The output retains the original whole-script word edits and exclusion reason. It is tagged for local acoustic supervision only.

The recovered counts are 60 laughter, 31 speech through laughter, four breath, two sigh and one smile. All 13 previously unused texts now have a byte-exact stock waveform and mel replay. The remaining usable targets attach to existing fitting scripts and reuse their native recordings. Both native word clocks supported 94 of the 98 targets. The fit can use the linked native intervals and mel hashes directly. One smile word is evidence for a local training example. General smile control still requires held speech. [Local target receipt](/eval/fine-tuning-suite/sophon-voice/receipts/native-grade-response.PmzUJ9/local-training-targets.json) · [Native alignment](/eval/fine-tuning-suite/sophon-voice/receipts/native-grade-response.PmzUJ9/local-native-aligned.json)

### Generated word and timing correction

All 287 stock and graded captures on 41 original training scripts replayed exactly. Both CPU recognizers scored every take. The two checkpoints differed on 17 current takes where at least one word check worsened. Thirteen of those had a clean comparator with the same cursor, adapter and decoder schedule, three had a clean comparator with a different schedule, and one had no clean comparator. Seven current takes recovered words and were clear on both clocks. For all 13 matching timelines, replays preserved both original controls. A hard-code swap alone cleared both recognizers on 11 pairs. Only verified matching-timeline swaps supply codec repair labels. [Generated contrast inventory](/eval/fine-tuning-suite/sophon-voice/receipts/graded-generated-retention.VutrB0/contrasts.json) · [Component replay results](/eval/fine-tuning-suite/sophon-voice/receipts/graded-generated-retention.VutrB0/codec-probe-verdict.json)

The bounded correction completed 106 updates on 11 codec repairs, three timing examples with separately aligned source tokens, and 39 stable generated rehearsals. Among the 17 initially regressed takes, CTC edits fell from nine to four and Whisper edits fell from 15 to 11. Across all 123 fresh training takes, CTC rose from 39 to 41 and Whisper from 47 to 49. On the 144 common held acoustic cells, ordered steps fell from 10/21 to 7/21, both endpoint errors rose, and added word checks fell from five to four. The release gates failed. The results support additional acoustic constraints during lexical repair and preserve the earlier qualified listening reference. [Fit receipt](/eval/fine-tuning-suite/sophon-voice/receipts/graded-generated-retention.VutrB0/fit-1/summary.json) · [Fresh training verification](/eval/fine-tuning-suite/sophon-voice/receipts/graded-generated-retention.VutrB0/training-check/decision.json) · [Held listening report](/eval/fine-tuning-suite/sophon-voice/receipts/graded-generated-retention.VutrB0/held/held-presentation/index.html)

The expanded graded checkpoint uses new, fitting-only autoregressive captures at stock, explicit zero, light and strong. Its 41 original and 28 supplemental fitting cases generated 276 WAVs with byte-exact native replay. The pair registration retains every conditioned take whose CTC or Whisper word count worsened relative to stock. A component replay requires a word-exact donor on both recognizers with the same text cursors, adapter windows, decoder batches and output sample count. Prefer a clean conditioned donor when it shares the timeline. Preserve unmatched takes and keep the held scripts outside the diagnostic fitting sources. [Expanded fitting replay](/eval/fine-tuning-suite/sophon-voice/receipts/graded-provider-generated-retention.i6OtlR)

The 28 supplemental fitting cases yielded 56 conditioned takes and one added CTC check. Its clean donor used a different timeline. On these fitting cases, 31 of 56 steps advanced toward the strong reference direction. Mean strong-setting projections ranged from −0.042 for fear to 0.113 for suggestive delivery, where 1.0 is the full paired reference change. The emitted-acoustic registration admitted 37 grade takes with both word clocks exact in both stock and conditioned speech. It preserves 234 word observations with measured or missing values for each axis. [Supplemental word diagnostics](/eval/fine-tuning-suite/sophon-voice/receipts/graded-provider-generated-retention.i6OtlR/additional/fitting-pairs.json) · [Strength audit](/eval/fine-tuning-suite/sophon-voice/receipts/graded-provider-generated-retention.i6OtlR/additional/emitted-strength-audit.json) · [Fitting-only emitted targets](/eval/fine-tuning-suite/sophon-voice/receipts/graded-provider-generated-retention.i6OtlR/additional/emitted-word-endpoints.json)

The 41 original fitting cases ordered 46 of 82 adjacent steps. Their 82 conditioned takes had 11 word regressions against stock, of which five had an exact-timeline, word-exact donor. Swapping only the hard speech codes recovered both primary word checks in four of the five pairs. Swapping the continuous residual recovered zero pairs. Parakeet also transcribed the four recovered clips exactly. The five pairs are from three fitting scripts and include three recovered takes whose clean donor is stock. The label manifest binds the four repairs, 75 changed emitted-code slots and 83 word-exact fitting grades with 510 word observations. Use the acoustic observations to preserve and train delivery range alongside lexical repair. [Original strength audit](/eval/fine-tuning-suite/sophon-voice/receipts/graded-provider-generated-retention.i6OtlR/original/emitted-strength-audit.json) · [Component results](/eval/fine-tuning-suite/sophon-voice/receipts/graded-provider-generated-retention.i6OtlR/original/codec-probe-verdict.json) · [Third-clock component comparison](/eval/fine-tuning-suite/sophon-voice/receipts/graded-provider-generated-retention.i6OtlR/original/swap-third-clock/comparison.json) · [Sealed fitting labels](/eval/fine-tuning-suite/sophon-voice/receipts/graded-provider-generated-retention.i6OtlR/next-training-inputs.json)

The emitted repair fit starts from the learned light and strong conditions and shares a bounded correction basis across delivery directions. Each acoustic target starts from the change measured in fresh fitting speech. The optimizer adds the change from its differentiable native decoder relative to that decoder's own starting point. Pitch, harmonicity and the two measured word durations contribute where the original word measurements are present. The fit retains the code, timing and acoustic protection terms and supervises the verified code repairs on their recorded histories. Rerender both development cohorts with the sealed conditions and compare them with the prior checkpoint on byte-identical stock speech. [Fit input receipt](/eval/fine-tuning-suite/sophon-voice/receipts/graded-emitted-repair.A8taKE/fit-inputs.sha256)

The fit completed 174 updates on four code repairs and 83 emitted grades with 1,264 measured acoustic cells from the training partitions. Both lanes produced finite nonzero gradients on every update. The largest changes to a condition coordinate were 0.0100 at light strength and 0.0168 at strong strength. Peak CUDA reservation was 6,356 MiB and the broker verified release before development synthesis. [Fit receipt](/eval/fine-tuning-suite/sophon-voice/receipts/graded-emitted-repair.A8taKE/fit-1/summary.json) · [Parameter audit](/eval/fine-tuning-suite/sophon-voice/receipts/graded-emitted-repair.A8taKE/parameter-audit.json)

Both word clocks and Chromium verified all 68 development recordings. The 17 zero conditions matched stock PCM and Talker frames. On 158 common acoustic cells across the original cases, adjacent strength steps fell from eight to five of 14. Seven-case light pitch error fell from 2.74 to 2.17 semitones across 39 words. On 196 common cells across the ten directions on the additional script, ordering rose from nine to ten of 20. On 43 measurable words for that script, strong pitch error fell from 6.36 to 6.03 semitones, while light pitch error rose from 2.25 to 2.42. The number of added CTC or Whisper word checks relative to stock rose from five to 11 across both cohorts. The candidate missed development qualification. [Matched development score](/eval/fine-tuning-suite/sophon-voice/receipts/graded-emitted-repair.A8taKE/paired-held-comparison.json) · [Original development audio](/eval/fine-tuning-suite/sophon-voice/receipts/graded-emitted-repair.A8taKE/original/held-presentation/index.html) · [Additional development audio](/eval/fine-tuning-suite/sophon-voice/receipts/graded-emitted-repair.A8taKE/additional/held-presentation/index.html)

### Cross stock and directed speech-code components

Across all 138 registered fitting grades of the expanded two-strength fit, 94 share identical native schedules with their stock control. The crossed replay verified the original controls bit for bit and scored 185 distinct new hybrid WAVs. On 2,050 common acoustic cells, the mean of the per-direction median projections toward the reference was 0.028 for full directed speech, −0.012 for stock hard codes with the directed residual, and 0.014 for directed hard codes with the stock residual. Projection 1.0 represents the full reference change on the chosen scales. The four arms made 36, 38, 43 and 30 CTC word edits respectively in stock, directed, stock codes and stock residual order. Their Whisper counts were 79, 49, 65 and 58. The 44 changed-timeline grades stay in the denominator. Chromium decoded the 128 selected original-level WAVs. [Combined metrics](/eval/fine-tuning-suite/sophon-voice/receipts/graded-stock-code-factorial.USMZzM/factorial-summary.json) · [Component listening packet](/eval/fine-tuning-suite/sophon-voice/receipts/graded-stock-code-factorial.USMZzM/held-presentation/index.html)

The generated-retention fit uses the same starting conditions, four code repairs, 83 word-exact fitting grades and acoustic targets as the emitted repair pilot. It adds code, residual and timing protection on the actual generated speech history of every clean emitted grade. The additional objective has weight 0.6. The generated-history lane uses the same sealed fitting speech, the original decoder and both independent word clocks for admission. Both direct native development cohorts and their original stock PCM are fixed for comparison after the fit. [Fit inputs](/eval/fine-tuning-suite/sophon-voice/receipts/graded-generated-guard.mgpBHq/fit-inputs.sha256)

The fit completed all 174 updates. Both clocks and Chromium verified 68 held recordings, including 17 byte-exact zero controls. Against the earlier repair fit, ordering rose from 14/34 to 18/34 on common acoustic cells and word checks with added edits against stock fell from 11 to eight. The seven original scripts had zero additional word checks. Seven of eight remaining checks regressed at the strong condition on the supplemental script. The fit missed the registered word criterion. [Paired comparison](/eval/fine-tuning-suite/sophon-voice/receipts/graded-generated-guard.mgpBHq/paired-graded-emitted-repair.A8taKE.json) · [Original cohort audio](/eval/fine-tuning-suite/sophon-voice/receipts/graded-generated-guard.mgpBHq/original/held-presentation/index.html) · [Supplemental cohort audio](/eval/fine-tuning-suite/sophon-voice/receipts/graded-generated-guard.mgpBHq/additional/held-presentation/index.html)

Run `score_graded_stock_factorial.py targets` on the two sealed fitting scores and emitted training inputs. Admit a hybrid when both independent transcripts are word-exact, the signed direction projection improves over stock and full directed speech, and absolute scaled endpoint error falls on the same eight or more acoustic cells. Six grades favored stock hard codes and three favored the stock residual across 186 shared cells. Chromium verified all 36 original-level tracks in the fitting report. The next fit passes `--component-targets` and its digest to the generated-history objective. Code targets change only the registered codec margins. Residual targets use the original decoder windows and emitted feature mask. The other 74 generated rehearsals use their original targets. Apply the same held scoring before interpreting any improvement. [Target manifest](/eval/fine-tuning-suite/sophon-voice/receipts/graded-hybrid-distillation.jDgkGb/component-targets.json) · [Original-level fitting comparisons](/eval/fine-tuning-suite/sophon-voice/receipts/graded-hybrid-distillation.jDgkGb/held-presentation/index.html)

The first component fit completed 21 updates before the residual branch passed a window index to the stop-logit loss. The retry preserves the fit inputs and schedule and uses distinct window and stop-logit variables. A focused test verifies that the residual branch keeps the timing term and passes the expected gradient to the condition. [First attempt](/eval/fine-tuning-suite/sophon-voice/receipts/graded-hybrid-distillation.jDgkGb/first-attempt-evidence.sha256) · [Retry inputs](/eval/fine-tuning-suite/sophon-voice/receipts/graded-hybrid-distillation.jDgkGb/retry-1/fit-inputs.sha256)

The retry completed 174 updates with all nine component targets and 74 existing generated-history anchors. Across 68 original-level held recordings, all 17 zero controls remained byte-exact. On 348 common acoustic cells, ordered steps fell from 18/34 to 15/34 versus the generated-history guard. Added CTC word checks fell from three to one and added Whisper checks rose from five to 14. All 15 checks occur on the supplemental script. The fit missed development qualification. [Paired metrics](/eval/fine-tuning-suite/sophon-voice/receipts/graded-hybrid-distillation.jDgkGb/retry-1/paired-graded-generated-guard.mgpBHq.json) · [Fit evidence](/eval/fine-tuning-suite/sophon-voice/receipts/graded-hybrid-distillation.jDgkGb/retry-1/fit-1-evidence.sha256)

The guard had six recordings flagged by at least one registered recognizer and the component fit had 14. Every flagged recording in both fits retained the complete stock timeline. Independent Parakeet corroborated zero of the guard's six and one of the component fit's 14. It also flagged two recordings per fit that both registered clocks passed. The flagged supplemental grades share one reference script. Use independent listening to resolve held word disagreements and confirm new lexical targets on fitting-only recordings. [Guard word comparison](/eval/fine-tuning-suite/sophon-voice/receipts/graded-decision-word-disagreements.RUOiE0/guard-retry/three-clock-verdict.json) · [Component timeline audit](/eval/fine-tuning-suite/sophon-voice/receipts/graded-decision-word-disagreements.RUOiE0/component/timeline-verdict.json) · [Listening comparison](/eval/fine-tuning-suite/sophon-voice/receipts/graded-decision-word-disagreements.RUOiE0/held-presentation/index.html)

The independent transducer scored all 276 fitting recordings. Both WAVs in each of the 83 existing acoustic anchors were word-exact on all three recognizers. Among other fitting takes, all three clocks corroborated two regressions at strong intensity. One changes an opening word and has a verified code-repair donor. The other repeats material near the end of an already unstable reading and grows from 6.00 to 9.88 seconds. That script has no registered clean donor. Keep it in the fitting diagnostic and evaluate stopping behavior across other script families before deriving a new timing target. [Verified fitting anchors](/eval/fine-tuning-suite/sophon-voice/receipts/graded-decision-word-disagreements.RUOiE0/fitting/verified-fitting-anchors.json)

### Check learned stopping on the graded native corpus

Across 69 strong takes, 12 had at least 200 ms of activity after the final supported word and a 250 ms grace period. The published punctuation classifier crossed threshold on three of those 12 archived traces. The binary and signed-duration readiness classifiers each covered six, with no predicted trigger before a supported final word across all four grade arms. On the repeated strong ending, two recognizers place the final word end at or before 4.16 s. The final punctuation cursor begins near 6.64 s and the published classifier first fires at 9.08 s on the archived frame clock. The signed-duration model first crosses its threshold at 4.48 s. Fresh native replay measures actual audio changes after frontend and decoder context. [Published component screen](/eval/fine-tuning-suite/sophon-voice/receipts/graded-punctuation-audit.HuR0tN/archive-audit.json) · [Readiness screen](/eval/fine-tuning-suite/sophon-voice/receipts/graded-punctuation-audit.HuR0tN/readiness/retry/archive-audit.json)

The published component changed 13 of 276 fresh replays and kept all 69 stock-to-zero comparisons byte-exact. All 11 changed recordings with supported ends lost at least 200 ms of post-word activity. One CTC and five Parakeet checks added edits. Parakeet placed revisions in the identical PCM prefix on three recordings, including a new opening word within the first 80 ms of a take whose first 4.08 seconds matched exactly. Two recordings had differences before the original final-word boundary. On the repeated strong ending, post-word activity fell from 4.66 to 3.98 seconds. The fitting replay missed word preservation. [Paired replay](/eval/fine-tuning-suite/sophon-voice/receipts/graded-punctuation-audit.HuR0tN/comparison/paired-verdict.json) · [Unchanged-prefix diagnostic](/eval/fine-tuning-suite/sophon-voice/receipts/graded-punctuation-audit.HuR0tN/comparison/word-prefix-diagnostic.json)

Signed-duration readiness changed 24 takes and kept all 69 zero controls exact. All 22 timed changed tails lost at least 200 ms of activity. CTC and Whisper added zero word edits on individual takes. Parakeet added edits on three recordings. Five changed before the supported final-word end. On the repeated strong ending, duration fell from 9.88 to 5.08 s, active tail from 4.66 to 0.08 s, and CTC, Whisper and Parakeet edits moved from 4, 2 and 2 to 1, 0 and 1. Chromium verified 72 original-level clips in the comparison. [Signed-duration replay](/eval/fine-tuning-suite/sophon-voice/receipts/graded-punctuation-audit.HuR0tN/signed-duration-replay/comparison/paired-verdict.json) · [Listening comparison](/eval/fine-tuning-suite/sophon-voice/receipts/graded-punctuation-audit.HuR0tN/held-presentation/index.html)

The graded endpoint intake adds 123 paired timing assignments across ten directions from the fitting-only provider archive. Eighty-eight matching reference deadlines fall within the native captures. Use the remaining matches to supervise the frames before completion. The guarded fit combines the previous human sources with these graded targets and uses the greater of the established decoder margin and the measured lead on the graded replay. Calibration holds all conditions for a script out together and keeps all 17 development case definitions and 120 provider benchmark texts out of fitting. [Terminal teacher intake](/eval/fine-tuning-suite/sophon-voice/receipts/graded-punctuation-audit.HuR0tN/terminal-teacher-intake.json)

The fit joined 84 distinct graded recordings from three fitting scripts with 93 prior human-aligned pairs. Decoder lead on the signed replay raised the protection margin to 660 ms. After applying it, all graded completion deadlines fell beyond the captured terminal frames. These examples supply pre-completion supervision. The sealed fit recorded eight trigger events after the deadline in group-held folds and one after the deadline across 15 independent timing pairs. The same 276-recording native replay measures whether the learned cutoff preserves the ends of words and still shortens unwanted tails. The first supervisor queried its log before creation. The next attempt completed fit computations and stopped while exporting a NumPy count. The sealed run fixes both issues with unchanged inputs. [Graded fit](/eval/fine-tuning-suite/sophon-voice/receipts/graded-punctuation-audit.HuR0tN/graded-readiness-fit/sealed-retry/fit.json)

The margin-protected native replay covered all 276 takes, kept 69 stock-to-zero controls exact and shortened the post-word activity in all 22 changed takes with supported ends. None of those 22 diverged before the aligned original final word ended. Two changed takes lacked a supported original ending. CTC and Whisper found zero additional word edits. Parakeet flagged five takes and placed revisions within the identical audio prefix on four. The 9.88-second restrained read fell to 5.24 seconds, kept the original PCM through 4.72 seconds, and had 0.28 seconds of measured activity after the final word. Chromium verified 72 original-level comparison clips. [Paired native replay](/eval/fine-tuning-suite/sophon-voice/receipts/graded-punctuation-audit.HuR0tN/graded-margin-replay/comparison/paired-verdict.json) · [Recognizer revision timing](/eval/fine-tuning-suite/sophon-voice/receipts/graded-punctuation-audit.HuR0tN/graded-margin-replay/comparison/word-prefix-diagnostic.json) · [Listening comparison](/eval/fine-tuning-suite/sophon-voice/receipts/graded-punctuation-audit.HuR0tN/graded-margin-replay/paired-listening/retry/held-presentation/index.html)

The independent endpoint replay uses the frozen 86-prompt panel, including its explicit closing cues. Text normalization found no overlap with the 96 distinct fitting texts or 15 timing-validation texts. The composition replay uses the generated-history expression checkpoint and the same terminal fit on the registered 68 development recordings. It retains every strength, checks zero identity and lists changed stock recordings when comparing relative acoustic measurements. These tests cover the terminal component and its direct interaction with the selected expression fit. [Endpoint split proof](/eval/fine-tuning-suite/sophon-voice/receipts/graded-punctuation-audit.HuR0tN/margin-guarded-holdout/split-evidence.json) · [Composition inputs](/eval/fine-tuning-suite/sophon-voice/receipts/graded-punctuation-audit.HuR0tN/combined-graded-holdout/combined-inputs.sha256)

All 258 held renders finished. The terminal component preserved all 27 intentional closing cues and 86 zero controls exactly. It changed eight recordings and shortened five nonterminal tails. Over 814 words, CTC edits fell from 82 to 78 and Whisper edits fell from 35 to 31. Neither clock added edits on any changed take. Chromium verified the 70 selected original-level tracks. All 68 integrated renders matched the expression checkpoint alone byte for byte. The combined checkpoint retained its 18/34 strength ordering and eight word checks with added edits against stock. The general expression gate remains open. [Endpoint qualification](/eval/fine-tuning-suite/sophon-voice/receipts/graded-punctuation-audit.HuR0tN/margin-guarded-holdout/score/qualification.json) · [Composition result](/eval/fine-tuning-suite/sophon-voice/receipts/graded-punctuation-audit.HuR0tN/combined-graded-holdout/combined-verdict.json)

The isolated streaming replay completed all 20 WebSocket and Suite speech-client cases on the original Talker. Both deliberate closing cues and both short follow-ups retained exact PCM, and all four cancellations had no later samples. The changing continuation fell from 9.72 to 8.00 seconds. Whisper matched all 12 words in both arms. CTC aligned the last word to 6.34 seconds in both and dropped one late insertion in the fitted arm. The first PCM difference was at 2.16 seconds, during the interval between the two clauses. The initial package used the text hidden width in place of the decoder latent width. A later supervisor used an empty readiness marker. The sealed run uses the original latent width and the worker health payload for readiness, and the broker verified release. These checks measure the digital service and client. [Streaming results](/eval/fine-tuning-suite/sophon-voice/receipts/graded-punctuation-audit.HuR0tN/margin-stream-replay/ready-retry.CsAPCk/stream-verification.json) · [Word alignment](/eval/fine-tuning-suite/sophon-voice/receipts/graded-punctuation-audit.HuR0tN/margin-stream-replay/ready-retry.CsAPCk/word-check.u1BesA/evidence.sha256)

### Adjacent expression with speech retention

Run `fit_graded_emitted_repair.py --generated-guard-weight .6 --guard-adjacent-steps` from the same provider expansion checkpoint, 83 emitted acoustic anchors and four code repairs as the generated-history retention control. The ordinal loss uses only words and acoustic axes with measurements in both grades, and compares both steps with the signed strong target. The step projection uses the gradient of the generated-code rehearsal and native preservation loss. It removes the conflicting component of the proposed AdamW update, including the effects of adaptive scaling and momentum. This constrains the local training objective. Fresh generated audio still determines word fidelity. The code-repair lane keeps its original updates. [Pinned training inputs](/eval/fine-tuning-suite/sophon-voice/receipts/graded-protected-adjacent.0Y9Byo/fit-inputs.sha256)

Forty fitting cases have both grade anchors on common cells. Laughter and speech through laughter account for 17 of those cases. Breath, intimate and whisper have one paired fitting case each. Score the same 68 held takes with the held-verified terminal component and the same pinned default voice. The original scale and 75% gate require 26 of 34 ordered steps, and the decision also requires both style-balanced endpoint losses to improve, at least 65% common acoustic coverage, exact stock and zero controls, and no added edits on either word clock. The gate reproduced 18 of 34 and eight word checks with added edits for the prior combined checkpoint. [Fitting support](/eval/fine-tuning-suite/sophon-voice/receipts/graded-protected-adjacent.0Y9Byo/adjacent-anchor-support.json) · [Pinned development inputs](/eval/fine-tuning-suite/sophon-voice/receipts/graded-protected-adjacent.0Y9Byo/held-inputs.sha256)

The fit completed 174 updates and reserved a peak of 6,612 MiB. Adjacent loss entered 160 updates, and the guard adjusted 73 proposed steps. The broker released both held scopes after all 68 exact replays, and Chromium verified all 68 original-level WAVs. The first replay supervisor used the prior experiment's checksum filename and exited before admission. The retry used the same sealed fit and held registration. On 350 of 436 common acoustic cells, the original cohort improved from 6/14 to 8/14 ordered steps, and the supplemental cohort fell from 12/20 to 11/20. Style-balanced endpoint loss fell from 0.2341 to 0.2289 at light and rose from 0.4521 to 0.4542 at strong. Both stock cohorts and all 17 zero controls remained exact. The checkpoint missed the strength, endpoint and word gates. [Development decision](/eval/fine-tuning-suite/sophon-voice/receipts/graded-protected-adjacent.0Y9Byo/held-retry.OVXjOH/development-decision.json) · [Original listening report](/eval/fine-tuning-suite/sophon-voice/receipts/graded-protected-adjacent.0Y9Byo/held-retry.OVXjOH/original/held-presentation/index.html) · [Supplemental listening report](/eval/fine-tuning-suite/sophon-voice/receipts/graded-protected-adjacent.0Y9Byo/held-retry.OVXjOH/additional/held-presentation/index.html)

All 15 primary word checks with added edits occurred across 13 recordings of the supplemental script. The automatic transcripts place the changes near its opening words. All 13 retained their stock Talker cursor, adapter window and decoder batch scheduling. Parakeet found no additional edits on those 13 and one added edit on a different recording. At the first three words of the supplemental script, 17 instances had matched timing and acoustic support in all arms. Their high-band burst prominence P95 changed from 19.45 to 19.09 dB. These timings and peaks give partial coverage of the disputed openings. The registered CTC and Whisper outcomes govern admission. [Native schedule diagnostic](/eval/fine-tuning-suite/sophon-voice/receipts/graded-protected-adjacent.0Y9Byo/held-retry.OVXjOH/third-clock.WstbxJ/protected-adjacent-held/timeline-verdict.json) · [Shared onset measurements](/eval/fine-tuning-suite/sophon-voice/receipts/graded-protected-adjacent.0Y9Byo/held-retry.OVXjOH/onset-comparison.json)

### Hold the native codes fixed while learning delivery

The component comparison includes all 27 held grades with unchanged decoder scheduling. Seven changed schedules stayed out of the swaps. Across the matched pairs, 273 of 1,608 emitted hard codes differed from stock. The two crossed arms produced 54 new waveforms. Substituting stock hard codes recovered both stock word counts on 10 of 13 flagged recordings, with zero added CTC checks and nine added Whisper checks across all 27 pairs. Substituting the stock residual recovered five flagged recordings and produced one added CTC and ten added Whisper checks across the cohort. On 622 of 744 common word-axis cells, the median direction projection across 25 pairs with at least eight cells moved from −0.0232 directed to +0.0011 with stock codes and −0.0142 with stock residuals. The original development failure remains recorded. The first CPU supervisor polled a log before creation. The retry used the same sealed waveforms and all 108 original-level tracks were verified in Chromium. [Component score](/eval/fine-tuning-suite/sophon-voice/receipts/graded-protected-adjacent.0Y9Byo/held-component-audit.5Kj1hS/cpu-retry.I1PKtD/component-summary.json) · [Listening report](/eval/fine-tuning-suite/sophon-voice/receipts/graded-protected-adjacent.0Y9Byo/held-component-audit.5Kj1hS/cpu-retry.I1PKtD/held-presentation/index.html)

`fit_graded_residual_gain.py` holds the stock latent and code embeddings fixed during training. A bounded gain per style, grade and decoder channel multiplies the original continuous residual. The loss measures relative voiced pitch and periodicity at independently timed training words, with preservation losses outside those regions and near supported word attacks. The fit trains both strengths on the archived fitting scripts without using any held swaps as supervision. `replay_graded_residual_gain.py` verifies byte-identical stock and zero PCM on the complete held registration, preserves the stock timing and both code and frame inputs, and renders each new grade twice. Include the unchanged timing columns in the existing acoustic comparison. Cadence, live conversation and provider preference have their own release evidence requirements. [Training inputs](/eval/fine-tuning-suite/sophon-voice/receipts/graded-protected-adjacent.0Y9Byo/graded-residual-gain.GvuNaZ/fit-inputs.sha256) · [Held replay inputs](/eval/fine-tuning-suite/sophon-voice/receipts/graded-protected-adjacent.0Y9Byo/graded-residual-gain.GvuNaZ/held-inputs.sha256)

All 276 updates completed on 69 fitting cases. The learned channel gains ranged from 0.473 to 1.507 and the fit reserved a peak of 5,586 MiB. The broker confirmed release after training and both held replays. All 68 held waveforms reproduced exactly, including all 17 stock and zero comparisons. On 348 of 436 common acoustic cells against the previous trained delivery checkpoint, endpoint loss improved at both grades. The original cohort moved from 6/14 to 8/14 ordered steps with no added word edits, and the supplemental cohort moved from 12/20 to 10/20. Overall ordering stayed at 18/34 and word checks with added edits rose from eight to 13. Chromium verified all 68 report WAVs and a separate blinded worksheet covering the 34 nonzero pairs. Independent ratings remain open. [Fit evidence](/eval/fine-tuning-suite/sophon-voice/receipts/graded-protected-adjacent.0Y9Byo/graded-residual-gain.GvuNaZ/fit-1-evidence.sha256) · [Development decision](/eval/fine-tuning-suite/sophon-voice/receipts/graded-protected-adjacent.0Y9Byo/graded-residual-gain.GvuNaZ/development-decision.json) · [Blinded listening worksheet](/eval/fine-tuning-suite/sophon-voice/receipts/graded-protected-adjacent.0Y9Byo/graded-residual-gain.GvuNaZ/blind-comparison.iV1U2w/reviewers/index.html)

Parakeet scored the same 68 waveforms. It corroborated none of the primary regressions on 12 supplemental takes and flagged one different recording in the seven-script cohort. The stock cursor, adapter and decoder schedules were exact on all 34 directed takes. Residual changes alone can still change transcriptions, so the fixed-code route requires its own pronunciation evidence. [Three-clock score](/eval/fine-tuning-suite/sophon-voice/receipts/graded-protected-adjacent.0Y9Byo/graded-residual-gain.GvuNaZ/third-clock.qxohX2/residual-gain-held/three-clock-verdict.json)

### Train the adjacent grades through native excitation

`refine_graded_residual_source.py` uses the sealed channel gains as a warm start and checks regenerated native source PCM before the first update. During fitting, the original HiFT predictor and source generator regenerate excitation on the archived packet schedule. The phone posterior gives a separate loss on independently timed words. Both grades participate in the direction-projection loss, with one gradient pass per grade. The stock code embeddings stay fixed. Across all 69 fitting pairs, 54 provider references followed their observed neutral-to-light-to-strong pitch and periodicity order on the registered acoustic projection, and 58 ordered when including both timing axes. Keep all 69 fitting pairs and their measured endpoints. [Reference grade audit](/eval/fine-tuning-suite/sophon-voice/receipts/graded-protected-adjacent.0Y9Byo/native-source-ordinal.XuierJ/training-target-order.json) · [Fitting inputs](/eval/fine-tuning-suite/sophon-voice/receipts/graded-protected-adjacent.0Y9Byo/native-source-ordinal.XuierJ/fit-inputs.sha256)

`audit_graded_continuity.py` measures all 126 shared 320 ms joins at each strength and uses the half-packet offsets for the low-band comparison. The previous fit increased 22–85 Hz prominence at the join by median contrasts of 2.89 dB at light and 2.68 dB at strong relative to the stock contrasts. Its 95th-percentile sample step divided by the local P99 moved from 0.376 to 0.366 at light and 0.449 at strong. These are PCM diagnostics for suspected periodic artifacts. [Packet baseline](/eval/fine-tuning-suite/sophon-voice/receipts/graded-protected-adjacent.0Y9Byo/native-source-ordinal.XuierJ/reference-packet-continuity.json)

`prepare_provider_endpoint_expansion.py` recovered 30 high or extreme provider pairs across eight directions from two unused fitting scripts. Both clocks agreed with the complete words in the matched original takes. Native word anchors and both original provider recordings supported 162 jointly voiced pitch and periodicity measurements. The intake rejected 24 unvoiced observations and one pair without any jointly voiced target. All existing scripts and the 120-case benchmark stay reserved from the new intake. The resulting archive supervises strong delivery using measured endpoints. [Admitted endpoints](/eval/fine-tuning-suite/sophon-voice/receipts/graded-protected-adjacent.0Y9Byo/native-source-ordinal.XuierJ/additional-strong-endpoints.json)

The native-source fit completed 276 updates after reproducing the original PCM on 69 fitting cases. The first phone loss reached the learned gains with finite gradient norm 1.373, and peak PyTorch reservation was 6,428 MiB. All 68 held replays were exact and the broker released all fit and replay scopes. Ordering fell from 18/34 to 16/34 and checks with added edits rose from 13 to 17. On 370 common word-axis cells, the two style-balanced endpoint losses rose from 0.2072 to 0.2126 and 0.4425 to 0.4489. All 17 stock and zero controls remained exact. The fit stayed experimental. [Held decision](/eval/fine-tuning-suite/sophon-voice/receipts/graded-protected-adjacent.0Y9Byo/native-source-ordinal.XuierJ/development-decision.json) · [Held audio](/eval/fine-tuning-suite/sophon-voice/receipts/graded-protected-adjacent.0Y9Byo/native-source-ordinal.XuierJ/original/held-presentation/index.html)

Across the same 126 joins per grade, 95th-percentile sample-step ratios changed from 0.366 to 0.421 at light and from 0.449 to 0.356 at strong. The corresponding stock ratio was 0.376. In the 22–85 Hz band, the median across cases of the join-minus-midpoint peak contrast was 6.68 dB at light and 6.46 dB at strong, against 3.91 dB in stock. The low-frequency periodic difference remains present in the original-level PCM. Parakeet completed all 68 takes and detected no added edits over stock. The 17 primary regressions covered 16 recordings, all with unchanged stock timing. [Measured packet continuity](/eval/fine-tuning-suite/sophon-voice/receipts/graded-protected-adjacent.0Y9Byo/native-source-ordinal.XuierJ/packet-continuity.json) · [Three-clock evidence](/eval/fine-tuning-suite/sophon-voice/receipts/graded-protected-adjacent.0Y9Byo/native-source-ordinal.XuierJ/third-clock.etIk0D/native-source-ordinal-held/three-clock-verdict.json)

### Fit strength from measured pitch and source-noise response

`fit_graded_source_controls.py` measures both signs of two bounded controls on original Talker frames. One shifts low-frequency mel harmonics and native excitation pitch together. The second changes native voiced source noise. A smoothed envelope derived from the original mel gates both controls. The fit balances scripts within each direction and penalizes adjacent changes that oppose the observed provider order. It keeps the 16 added script and direction cases as strong endpoints only. During held replay, the controller receives the direction, grade and original mel frames. Word timing and target measurements stay in scoring. [Probe policy and measurements](/eval/fine-tuning-suite/sophon-voice/receipts/graded-protected-adjacent.0Y9Byo/calibrated-source.9odGnn/probes/response.json)

The 85 fitting cases used 46 distinct stock originals and 230 probe WAVs, with 472 word observations supported across all five arms. The solver fit 18 directions. Recomputing its zero-control baseline with the same robust objective as the fitted arms confirmed an improvement for 17 directions and reproduced every fitted command. The fitting-only leave-one-script-out prediction improved 51 of 80 folds, with median scaled error moving from 0.917 to 0.896. Cadence, teasing, sigh, intimate and restraint each had one fitting script in this diagnostic. [Pinned fit inputs and output](/eval/fine-tuning-suite/sophon-voice/receipts/graded-protected-adjacent.0Y9Byo/calibrated-source.9odGnn/fit-1-evidence.sha256) · [Recomputed objective](/eval/fine-tuning-suite/sophon-voice/receipts/graded-protected-adjacent.0Y9Byo/calibrated-source.9odGnn/refit-objective-check.json) · [Fitting-script transfer](/eval/fine-tuning-suite/sophon-voice/receipts/graded-protected-adjacent.0Y9Byo/calibrated-source.9odGnn/fitting-script-transfer.json)

Both word clocks scored all 68 exact repeated renders and Chromium verified every original-level WAV. All 17 stock and zero comparisons were byte-exact. Compared with the continuous residual fit on 380 common acoustic cells, ordering rose from 18/34 to 19/34 against 26 required. Style-balanced endpoint loss rose from 0.2256 to 0.2388 at light and fell from 0.4533 to 0.4214 at strong. The word checks with more edits than stock fell from one to zero on CTC and from 12 to seven on Whisper. The primary word, ordering and endpoint gates failed. [Held decision](/eval/fine-tuning-suite/sophon-voice/receipts/graded-protected-adjacent.0Y9Byo/calibrated-source.9odGnn/development-decision.json) · [Original held audio](/eval/fine-tuning-suite/sophon-voice/receipts/graded-protected-adjacent.0Y9Byo/calibrated-source.9odGnn/original/held-presentation/index.html) · [Supplemental held audio](/eval/fine-tuning-suite/sophon-voice/receipts/graded-protected-adjacent.0Y9Byo/calibrated-source.9odGnn/additional/held-presentation/index.html)

Across 126 matched 320 ms joins per grade, the 95th-percentile sample step relative to local P99 fell from the stock value of 0.376 to 0.311 at light and 0.295 at strong. Median 22–85 Hz packet-clock prominence fell from 6.80 to 5.60 dB at light and from 6.59 to 5.62 dB at strong compared with the continuous residual fit. Stock prominence was 3.91 dB. These waveform measurements give a paired comparison of the discontinuities. [Packet continuity evidence](/eval/fine-tuning-suite/sophon-voice/receipts/graded-protected-adjacent.0Y9Byo/calibrated-source.9odGnn/packet-continuity.json)

Parakeet scored the same 68 takes. It reproduced none of the seven Whisper regressions and detected added edits on one different recording. The stock cursor, adapter and decoder schedules matched all 34 directed takes. The registered word gate remains failed. [Three-clock comparison](/eval/fine-tuning-suite/sophon-voice/receipts/graded-protected-adjacent.0Y9Byo/calibrated-source.9odGnn/third-clock.AjV3Hu/calibrated-source-held/three-clock-verdict.json) · [Native schedule comparison](/eval/fine-tuning-suite/sophon-voice/receipts/graded-protected-adjacent.0Y9Byo/calibrated-source.9odGnn/third-clock.AjV3Hu/calibrated-source-held/timeline-verdict.json)

### Couple spectral contrast and voiced excitation

Run `fit_graded_source_controls.py calibrate --couple-harmonicity` on the same original Talker fitting archive. Positive commands sharpen local mel contrast in the harmonic band and reduce the existing voiced source noise. Negative commands flatten that contrast and increase the noise. Changes use a bounded band weight and the causal activity envelope, while the absolute phase and packet windows follow stock. Pitch uses the previous control. Verify both signs through the original HiFT waveform path and fit the same two requested grades on the measured response. [Probe evidence](/eval/fine-tuning-suite/sophon-voice/receipts/graded-protected-adjacent.0Y9Byo/harmonic-contrast.3ZugjP/render-evidence.sha256)

All 85 cases and 230 probes completed. Forty-six stock originals matched byte for byte. On 471 shared fitting words, the median signed harmonicity response was 0.620 dB per command dB on the negative branch and 0.450 dB on the positive branch. The previous excitation-only noise actuator had median absolute response near 0.001 dB on both branches. On 80 predictions with one fitting script omitted within each direction, median scaled endpoint error fell from 0.620 to 0.609 and 41 comparisons improved. [Paired actuator and fitting transfer](/eval/fine-tuning-suite/sophon-voice/receipts/graded-protected-adjacent.0Y9Byo/harmonic-contrast.3ZugjP/fitting-contrast-comparison.json)

Both clocks scored all 68 exact held replays. Chromium verified all 68 original-level WAVs, including 17 byte-identical stock and zero comparisons. Against the previous source control, ordering stayed at 20/34 on 374 common cells. Style-balanced endpoint loss moved from 0.2166 to 0.2001 at light and 0.4083 to 0.4127 at strong. CTC found zero checks with added edits over stock. Whisper found six, down from seven, all in the supplemental cohort. Against the continuous residual checkpoint on 364 common cells, ordering rose from 19/34 to 21/34 and both endpoints improved. The qualification still requires 26/34 ordered steps and zero added word checks. These cohorts are development evidence for an original Talker replay. [Paired source-control decision](/eval/fine-tuning-suite/sophon-voice/receipts/graded-protected-adjacent.0Y9Byo/harmonic-contrast.3ZugjP/development-decision.json) · [Paired continuous residual decision](/eval/fine-tuning-suite/sophon-voice/receipts/graded-protected-adjacent.0Y9Byo/harmonic-contrast.3ZugjP/residual-development-decision.json) · [Original held audio](/eval/fine-tuning-suite/sophon-voice/receipts/graded-protected-adjacent.0Y9Byo/harmonic-contrast.3ZugjP/original/held-presentation/index.html) · [Supplemental held audio](/eval/fine-tuning-suite/sophon-voice/receipts/graded-protected-adjacent.0Y9Byo/harmonic-contrast.3ZugjP/additional/held-presentation/index.html)

Across 126 matched packet joins per grade, median 22–85 Hz packet-clock prominence fell from 5.60 to 5.34 dB at light and from 5.62 to 5.33 dB at strong compared with the previous source control. Stock was 3.91 dB. The median held CAM++ cosine to the default enrollment moved from 0.563 to 0.561 at light and 0.548 to 0.581 at strong. Stock was 0.626 across the same 17 scripts. [Packet continuity evidence](/eval/fine-tuning-suite/sophon-voice/receipts/graded-protected-adjacent.0Y9Byo/harmonic-contrast.3ZugjP/packet-continuity.json) · [Pinned CAM++ comparison](/eval/fine-tuning-suite/sophon-voice/receipts/graded-protected-adjacent.0Y9Byo/harmonic-contrast.3ZugjP/speaker/results.json)

Parakeet found zero word checks with added edits over stock across the same 68 takes. All 34 directed takes kept the archived native schedule, including the six with increased Whisper edits. The primary word gate remains failed. [Independent word comparison](/eval/fine-tuning-suite/sophon-voice/receipts/graded-protected-adjacent.0Y9Byo/harmonic-contrast.3ZugjP/third-clock.AlROyh/harmonic-contrast-held/three-clock-verdict.json) · [Native schedule comparison](/eval/fine-tuning-suite/sophon-voice/receipts/graded-protected-adjacent.0Y9Byo/harmonic-contrast.3ZugjP/third-clock.AlROyh/harmonic-contrast-held/timeline-verdict.json)

### Learn graded cadence from paired provider words

`fit_graded_native_cadence.py` uses native mel speech masks and a fitted voicing-transition guard to estimate available stretch or compression. It integrates the eligible mel time over CTC and Whisper intervals independently and fits two bounded per-direction rates against the archived provider duration shifts. At replay, the rates depend on the requested direction and grade and the mask uses the native mel prefix. It remaps the original HiFT window offsets on the output clock and keeps the original Talker frames, hard codes and spectral commands. The first renderer stopped on a final batch with two overlapping native requests. The retry preserved each request's original context offset on the new clock and used the same sealed fit. [Timing fit](/eval/fine-tuning-suite/sophon-voice/receipts/graded-protected-adjacent.0Y9Byo/graded-cadence.9OiTDx/fit-1/fit-timing.json) · [First render failure](/eval/fine-tuning-suite/sophon-voice/receipts/graded-protected-adjacent.0Y9Byo/graded-cadence-replay.udUQmn/first-render-failure.sha256)

The fit used 411 supported words in 69 original cases. It improved 28 of 63 script-held predictions within fitting speech. Mean absolute error across those comparisons rose from 29.3 to 30.5 ms. The separate provider intake used already archived neutral and high or extreme versions to recover 186 duration targets on both clocks from 31 pairs, two unused fitting scripts and eight directions. The previous voiced endpoint file reproduced exactly. These additional timings were collected after sealing this fit. [Timing intake](/eval/fine-tuning-suite/sophon-voice/receipts/graded-protected-adjacent.0Y9Byo/graded-cadence.9OiTDx/provider-timing.swD4gt/strong-duration-targets.json)

All 68 held recordings reproduced exactly and passed the browser playback check. The 17 stock and zero controls remained unchanged. Compared with harmonic contrast alone, ordering moved from 20/34 to 21/34 on 358 common cells, below 26 required. The light endpoint loss rose from 0.1970 to 0.2269 and the strong endpoint loss fell from 0.4166 to 0.4120. Word checks with added edits over stock rose from six to ten, one on CTC and nine on Whisper. [Held decision](/eval/fine-tuning-suite/sophon-voice/receipts/graded-protected-adjacent.0Y9Byo/graded-cadence-replay.udUQmn/development-decision.json) · [Original held audio](/eval/fine-tuning-suite/sophon-voice/receipts/graded-protected-adjacent.0Y9Byo/graded-cadence-replay.udUQmn/original/held-presentation/index.html) · [Supplemental held audio](/eval/fine-tuning-suite/sophon-voice/receipts/graded-protected-adjacent.0Y9Byo/graded-cadence-replay.udUQmn/additional/held-presentation/index.html)

Light and strong changed 14/17 and 17/17 clip lengths, respectively, with changes between −120 and +240 ms. Across 92 common words, mean CTC duration error moved from 12.06 to 12.94 ms at light and 13.58 to 15.11 ms at strong. Whisper moved from 28.75 to 35.43 ms at light and 30.33 to 27.51 ms at strong. On 110 measured native HiFT joins per grade, the stock step ratio P95 of 0.608 increased to 0.713 at light and 0.791 at strong. These are measured emitted joins with each arm's own packet midpoints. Median CAM++ cosine to the default speaker fell from 0.561 to 0.528 at light and 0.581 to 0.539 at strong. Stock was 0.626. The fit missed qualification. [Timing readout](/eval/fine-tuning-suite/sophon-voice/receipts/graded-protected-adjacent.0Y9Byo/graded-cadence-replay.udUQmn/timing-readout.json) · [Packet continuity](/eval/fine-tuning-suite/sophon-voice/receipts/graded-protected-adjacent.0Y9Byo/graded-cadence-replay.udUQmn/packet-continuity.json) · [Speaker comparison](/eval/fine-tuning-suite/sophon-voice/receipts/graded-protected-adjacent.0Y9Byo/graded-cadence-replay.udUQmn/speaker/results.json)

The independent Parakeet comparison found zero added word checks across the same 68 takes. Nine of the ten primary regressions had a changed output sample count. All 34 directed takes kept the original text alignment, adapter windows and E2 batch schedule. The primary word gate remains failed. [Three-clock comparison](/eval/fine-tuning-suite/sophon-voice/receipts/graded-protected-adjacent.0Y9Byo/graded-cadence-replay.udUQmn/third-clock.RCQ5gm/graded-cadence-held/three-clock-verdict.json) · [Native timeline comparison](/eval/fine-tuning-suite/sophon-voice/receipts/graded-protected-adjacent.0Y9Byo/graded-cadence-replay.udUQmn/third-clock.RCQ5gm/graded-cadence-held/timeline-verdict.json)

### Fit affect timing at the Talker advance head

`fit_graded_native_advance.py` maps the two original word clocks to the observed fractional cursor and estimates how a bounded logit tilt would change its progress through each word. It compares an offset and a contextual readout on omitted fitting scripts using the exact nonlinear advance response. The fit keeps the original head wherever it scores best or the setting lacks script-disjoint coverage. The 46 recorded native trajectories supplied 1,442 supported word-clock entries, including 192 strong-endpoint entries from the expanded archive. Contextual control was selected for 16 of 36 style and strength settings. The other 20 kept the original head. Across 143 omitted-script comparisons, mean absolute progress-ratio error moved from 0.10504 to 0.10464. Captured-state selection is separate from fresh waveform generation. [Sealed fit](/eval/fine-tuning-suite/sophon-voice/receipts/graded-protected-adjacent.0Y9Byo/graded-advance.fuvpGg/fit-1/summary.json)

The first capture rejected combining two advance hooks. The retry composed learned advance and qualified terminal readiness in order, with fractional progress restoration at the native terminal lookahead. It ran the original Talker on both frozen held cohorts and applied the already pinned pitch and harmonic-contrast controls on the new native recordings. All 68 final WAVs were byte-identical to the harmonic-contrast comparison. In 18 of the 34 directed takes, fractional progress changed, by at most 0.055 tokens, and no changes reached the integer text cursor or native PCM. Default-voice CAM++ medians reproduced at 0.561 light and 0.581 strong. The cadence control therefore produced no audible change on these takes. [Fractional and integer response](/eval/fine-tuning-suite/sophon-voice/receipts/graded-protected-adjacent.0Y9Byo/graded-advance-replay.yOQtD3/fractional-advance.json) · [Paired waveform identity](/eval/fine-tuning-suite/sophon-voice/receipts/graded-protected-adjacent.0Y9Byo/graded-advance-replay.yOQtD3/paired-waveform-identity.json) · [Speaker comparison](/eval/fine-tuning-suite/sophon-voice/receipts/graded-protected-adjacent.0Y9Byo/graded-advance-replay.yOQtD3/speaker/results.json)

Both registered word clocks and Chromium verified the new replays. The 17 stock and zero controls matched exactly. Ordering stayed at 20 of 34 on 388 common acoustic cells, below the required 26. The six existing Whisper word-check regressions and both endpoint losses stayed equal to the harmonic-contrast comparison. Parakeet found zero added word checks relative to stock. [Held decision](/eval/fine-tuning-suite/sophon-voice/receipts/graded-protected-adjacent.0Y9Byo/graded-advance-replay.yOQtD3/development-decision.json) · [Independent word checks](/eval/fine-tuning-suite/sophon-voice/receipts/graded-protected-adjacent.0Y9Byo/graded-advance-replay.yOQtD3/third-clock.inMgBS/advance-held/three-clock-verdict.json) · [Original held audio](/eval/fine-tuning-suite/sophon-voice/receipts/graded-protected-adjacent.0Y9Byo/graded-advance-replay.yOQtD3/original/held-presentation/index.html) · [Supplemental held audio](/eval/fine-tuning-suite/sophon-voice/receipts/graded-protected-adjacent.0Y9Byo/graded-advance-replay.yOQtD3/additional/held-presentation/index.html)

### Train on discrete Talker token transitions

`fit_graded_native_advance.py --token-timing` maps the original native token clock through both provider word-duration shifts and supervises frames where the two clocks agree on the token. The transport control moves a bounded fraction of the original advance distribution by one supported step. The fitting comparison tracks the discrete cursor on captured trajectories, with offsets reset at observed stall-forced moves and inside the terminal guard. The native renderer uses the same bounded transport, the original force rule, and the already qualified terminal guard.

The training corpus supplied 1,433 agreed frame observations, 147 of which requested a different token from stock. The unscaled control increased mean absolute cursor error across 143 omitted-script comparisons from 0.0867 tokens at stock to 0.1831 for the offset and 0.3602 for the contextual readout. All 36 style and strength settings retained stock. The redundant replay was stopped and the GPU release was verified. [Unscaled fit](/eval/fine-tuning-suite/sophon-voice/receipts/graded-protected-adjacent.0Y9Byo/token-timing.nKAjbD/fit-1/summary.json)

A separate fit compared five gains from 0.0625 to 1.0 on those same fitting splits. It selected the 0.25 offset at strong fear and the 0.0625 contextual readout at light relief. The other 34 settings kept stock. Mean omitted-script cursor error fell to 0.0816 tokens, with three folds improving and one worsening. These are held fitting-script estimates on captured trajectories. The calibrated fit alone entered the frozen fresh-generation comparison. [Calibrated fit](/eval/fine-tuning-suite/sophon-voice/receipts/graded-protected-adjacent.0Y9Byo/token-timing-calibrated.Fs0AOS/fit-1/summary.json)

All 68 held waveforms reproduced exactly and matched the harmonic-contrast comparison. The three directed takes with nonzero transport changed fractional progress by at most 0.051 tokens. None changed the integer cursor or the PCM. Strength ordering stayed at 20/34 against 26 required. Whisper flagged the same six word checks relative to stock. CTC and Parakeet flagged zero. Median default-speaker similarity stayed at 0.561 light and 0.581 strong. The candidate missed qualification. [Held decision](/eval/fine-tuning-suite/sophon-voice/receipts/graded-protected-adjacent.0Y9Byo/token-timing-calibrated.Fs0AOS/development-decision.json) · [Fractional response](/eval/fine-tuning-suite/sophon-voice/receipts/graded-protected-adjacent.0Y9Byo/token-timing-calibrated.Fs0AOS/fractional-advance.json) · [Paired waveform identity](/eval/fine-tuning-suite/sophon-voice/receipts/graded-protected-adjacent.0Y9Byo/token-timing-calibrated.Fs0AOS/paired-waveform-identity.json)

The fitting-only emitted response used two distinct fitting texts per direction and 20 exact native recordings. Stock and zero matched on all four prompts. At 1×, 4× and 16× the calibrated gain, the native cursor and PCM changed on 3/4, 4/4 and 4/4 prompts. All three gain arms added zero CTC and Whisper word edits across 31 jointly aligned words per arm. Across the 28 words also supported by the provider targets in every arm, mean CTC duration error rose from 11.4 ms in stock to 17.1, 20.7 and 22.1 ms. Mean Whisper error rose from 25.0 ms to 27.9, 30.0 and 30.7 ms. The emitted control can move cadence on fitting speech. The measured gains moved those words farther from the requested timings. [Native response and word counts](/eval/fine-tuning-suite/sophon-voice/receipts/graded-protected-adjacent.0Y9Byo/token-timing-emitted.lHR4q2/emitted-timing-response.json) · [Actual duration error on common words](/eval/fine-tuning-suite/sophon-voice/receipts/graded-protected-adjacent.0Y9Byo/token-timing-emitted.lHR4q2/provider-timing-response.json)

### Fit local accent in native pitch and harmonic contrast

`fit_graded_source_controls.py calibrate --couple-harmonicity --prosody-modulation` measures a bounded local stress contour from the native mel frames. It uses the present voiced-band energy and a causal running mean. The two added signed probe pairs apply the contour to pitch and harmonic contrast independently. The fitter limits their combined action with each global control. The mel and excitation routes keep the original sample and packet clocks. Held rendering uses the original mel prefix, direction and requested grade. The provider word labels are reserved for fitting and held scoring.

The calibration rendered 414 waveforms from 46 distinct stock originals across 85 fitting cases. Both pitch and contrast accent responses retained 471 common aligned words. The fully flexible four-control fit improved 26 of 80 omitted-script predictions and raised median scaled endpoint error from 0.6091 to 0.6297. On 68 held waveforms, ordering moved from 20/34 to 23/34 on 380 common cells, still below 26 required. The strong endpoint improved and the light endpoint worsened. Whisper word checks with added edits rose from six to ten, and CTC found zero. The low-band packet prominence rose from 5.34 to 6.24 dB at light and from 5.33 to 5.93 dB at strong. The default-speaker cosine was 0.559 light and 0.584 strong, against 0.561 and 0.581 with the previous control. [Fitting response](/eval/fine-tuning-suite/sophon-voice/receipts/graded-protected-adjacent.0Y9Byo/accent-prosody.RNLeLM/fitting-accent-comparison.json) · [Held decision](/eval/fine-tuning-suite/sophon-voice/receipts/graded-protected-adjacent.0Y9Byo/accent-prosody.RNLeLM/development-decision.json) · [Packet continuity](/eval/fine-tuning-suite/sophon-voice/receipts/graded-protected-adjacent.0Y9Byo/accent-prosody.RNLeLM/packet-continuity.json)

A second fit ties each local accent command at light to half of its strong value while fitting the global commands separately. Paired omitted-script means selected the shared accent for anger, fear and sadness. The other 15 directions reproduced the prior global commands exactly. Across all 80 fitting-script folds, mean scaled error moved from 0.9526 to 0.9520. The selection and both requested strengths were sealed before the separate held rerender. [Shared-contour fit](/eval/fine-tuning-suite/sophon-voice/receipts/graded-protected-adjacent.0Y9Byo/tied-accent-prosody.LqDvCX/fit-1/summary.json)

The shared contour changed ten of 68 held recordings, covering both grades in its five eligible cases. All stock and zero controls reproduced exactly. On 372 common cells, ordering moved from 20/34 to 21/34. The light endpoint worsened and strong improved slightly. CTC kept zero added word checks and Whisper increased from six to nine, all three added checks at light intensity. Default enrollment median cosines stayed at 0.561 light and 0.581 strong. The shared fit missed qualification. [Held shared-contour decision](/eval/fine-tuning-suite/sophon-voice/receipts/graded-protected-adjacent.0Y9Byo/tied-accent-prosody.LqDvCX/development-decision.json) · [Paired waveform evidence](/eval/fine-tuning-suite/sophon-voice/receipts/graded-protected-adjacent.0Y9Byo/tied-accent-prosody.LqDvCX/paired-waveform-identity.json)

The word-start comparison uses the same stock-derived positions in each corresponding waveform. Across 34 opening word measurements, high-band prominence P95 was 15.11 dB for the global control, 15.08 dB for the flexible contour and 16.46 dB for the shared contour. Across 240 later words, it was 24.25, 24.34 and 23.82 dB. The flexible contour's greater number of primary word-check misses occurred alongside nearly unchanged opening peak prominence. The peak comparison alone gives no general link between those misses and sharp word attacks. [Stock-aligned word-start measurements](/eval/fine-tuning-suite/sophon-voice/receipts/graded-protected-adjacent.0Y9Byo/tied-accent-prosody.LqDvCX/word-attacks.json)

Parakeet scored 68 recordings per fit and found zero checks with added edits over stock. All directed native frame schedules matched stock. The six global-control Whisper misses increased to ten with the flexible contour and nine with the shared contour. The primary word gate remains failed for both. [Flexible three-clock comparison](/eval/fine-tuning-suite/sophon-voice/receipts/graded-protected-adjacent.0Y9Byo/accent-prosody.RNLeLM/third-clock.h8wNRj/accent-prosody-held/three-clock-verdict.json) · [Shared-contour three-clock comparison](/eval/fine-tuning-suite/sophon-voice/receipts/graded-protected-adjacent.0Y9Byo/tied-accent-prosody.LqDvCX/third-clock.cVDCzP/tied-accent-prosody-held/three-clock-verdict.json)

### Use original-mel pitch and protect speech transitions

`fit_graded_source_controls.py calibrate --voiced-guard` binds the archived causal speech and voicing-transition classifiers. Both classifiers passed their omitted-reader comparisons. In the protected replay, the original mel window supplies the pitch predictor on its native clock. Requested pitch and contrast changes recover gradually after a detected transition and are active inside permitted speech regions. The zero arm keeps the original HiFT route. On 46 unique stock waveforms in 85 fitting cases, the guard permitted 2,298 of 7,226 mel frames. The 414 signed render probes retained 481 measurable word observations and shared 471 with the flexible accent fit. Within the fitting pool, the protected variant improved 39/80 omitted-script predictions. Median scaled endpoint error moved from 0.6297 to 0.6277. [Guarded probe evidence](/eval/fine-tuning-suite/sophon-voice/receipts/graded-protected-adjacent.0Y9Byo/guarded-accent.jEqryZ/probes/response.json) · [Fitting-script transfer](/eval/fine-tuning-suite/sophon-voice/receipts/graded-protected-adjacent.0Y9Byo/guarded-accent.jEqryZ/fitting-guarded-comparison.json)

All 68 held recordings replayed exactly with 17 stock and zero identities. On 364 shared acoustic cells, both endpoint losses improved slightly versus the global harmonic baseline, from 0.1937 to 0.1913 at light and 0.4127 to 0.4120 at strong. Ordering fell from 21/34 to 20/34, against 26 required. Whisper word-check regressions rose from six to fifteen. CTC and Parakeet added zero. On those same cells, the flexible accent fit scored 24/34 steps and ten Whisper regressions. Default-voice similarity increased from 0.561 to 0.589 at light and from 0.581 to 0.587 at strong against an original stock median of 0.626. The guarded fit missed qualification. [Held decision](/eval/fine-tuning-suite/sophon-voice/receipts/graded-protected-adjacent.0Y9Byo/guarded-accent.jEqryZ/development-decision.json) · [Flexible-fit comparison](/eval/fine-tuning-suite/sophon-voice/receipts/graded-protected-adjacent.0Y9Byo/guarded-accent.jEqryZ/flexible-development-decision.json) · [Independent word checks](/eval/fine-tuning-suite/sophon-voice/receipts/graded-protected-adjacent.0Y9Byo/guarded-accent.jEqryZ/third-clock.M4pVOj/guarded-accent-held/three-clock-verdict.json) · [Default-voice identity](/eval/fine-tuning-suite/sophon-voice/receipts/graded-protected-adjacent.0Y9Byo/guarded-accent.jEqryZ/speaker/results.json)

The fitting-only comparison verified 150 replays across 30 text-and-direction cases, spanning 17 scripts and 18 directions. It reused archived George, Jessica and Sarah targets. On 706 common acoustic cells, the guard reduced CTC regressions from four to two, increased Whisper regressions from two to three, and reduced ordered strength steps from 43/60 to 36/60. Only relief and speech laughter retained the words and strength ordering while improving at least one acoustic measure. That fitting decision set the per-direction policies before held replay. [Word and strength comparison](/eval/fine-tuning-suite/sophon-voice/receipts/graded-protected-adjacent.0Y9Byo/guarded-accent-fitting.VkI3WT/fitting-word-robustness.json) · [Frozen direction choices](/eval/fine-tuning-suite/sophon-voice/receipts/graded-protected-adjacent.0Y9Byo/guarded-accent-fitting.VkI3WT/fitting-control-selection.json)

All 68 held recordings replayed exactly. The two selected directions accounted for the four changed WAVs, and all 17 zero controls stayed byte-exact. On 388 shared acoustic cells, ordering fell from 22/34 to 21/34 against 26 required, and both endpoint losses rose. Whisper flagged one more recording relative to stock, the light relief line. CTC and Parakeet added zero regressions across the 68 recordings. Median default-voice similarity was unchanged at each strength. Measured 22–85 Hz prominence at 126 matched packet joins per strength remained above stock by 2.33 dB at light strength and 1.96 dB at strong strength. The flexible control remains the comparison baseline. [Held decision](/eval/fine-tuning-suite/sophon-voice/receipts/graded-protected-adjacent.0Y9Byo/selected-accent.rDqygp/development-decision.json) · [Waveform scope](/eval/fine-tuning-suite/sophon-voice/receipts/graded-protected-adjacent.0Y9Byo/selected-accent.rDqygp/selection-scope.json) · [Packet continuity](/eval/fine-tuning-suite/sophon-voice/receipts/graded-protected-adjacent.0Y9Byo/selected-accent.rDqygp/packet-continuity.json) · [Independent word checks](/eval/fine-tuning-suite/sophon-voice/receipts/graded-protected-adjacent.0Y9Byo/selected-accent.rDqygp/third-clock/selected-accent-held/three-clock-verdict.json)

### Fit the measured low-frequency response at packet joins

The fit reused 414 signed WAV probes from 46 original native recordings. It added the positive change in 22–85 Hz prominence at 320 ms joins relative to packet midpoints to the existing pitch, harmonicity, and strength-ordering objective. Across 80 omitted training-script folds, median predicted excess fell from 0.081 to 0.042 dB at light strength and from 0.145 to 0.107 dB at strong strength. The predicted word-level ordering count fell from 485 to 479 of 736. All 18 directions received both fitted commands. [Signed probe fit](/eval/fine-tuning-suite/sophon-voice/receipts/graded-protected-adjacent.0Y9Byo/packet-aware-accent.cDClt6/packet-fit.json)

The single-control probes predicted the sign of the emitted change on 19/30 light and 16/30 strong archived fitting clips with joint controls. Median absolute errors were 1.07 and 1.39 dB. Predicting zero change yielded 0.72 and 1.07 dB on the same clips. Observed native waveform measurements determine whether this objective transfers. [Emitted response audit](/eval/fine-tuning-suite/sophon-voice/receipts/graded-protected-adjacent.0Y9Byo/packet-aware-accent.cDClt6/emitted-response-audit.json)

All 68 native waveforms and 17 zero controls replayed exactly. The fit retained 22/34 ordered strength steps across 378 common acoustic cells. Whisper regressions relative to stock fell from ten to eight, with zero added on CTC and Parakeet. The strong endpoint loss fell from 0.4187 to 0.4092 and the light loss rose from 0.2222 to 0.2322. At nominal 320 ms positions, the median per-recording change in 22–85 Hz prominence was +0.54 dB at light strength and −0.41 dB at strong strength across the 17 held scripts. The recorded-join comparison below revises the interpretation of those numbers. The fit missed qualification. [Held decision](/eval/fine-tuning-suite/sophon-voice/receipts/graded-protected-adjacent.0Y9Byo/packet-aware-accent.cDClt6/development-decision.json) · [Nominal-clock measurements](/eval/fine-tuning-suite/sophon-voice/receipts/graded-protected-adjacent.0Y9Byo/packet-aware-accent.cDClt6/paired-emitted-joins.json) · [Independent word checks](/eval/fine-tuning-suite/sophon-voice/receipts/graded-protected-adjacent.0Y9Byo/packet-aware-accent.cDClt6/third-clock/packet-aware-accent-held/three-clock-verdict.json)

All 150 fitting WAVs replayed exactly. On 706 common cells across 30 fitting cases, applying the packet-aware fit at both grades reduced CTC regressions over stock from four to three, matched Whisper at two, and reduced strength ordering from 43/60 to 40/60. Both endpoint errors rose. Median paired packet contrast changed by −0.035 dB at light and +0.169 dB at strong. Both mixed configurations reached 39/60 steps and missed other frozen criteria. The fitting decision admitted no strength combination. Future packet response probes should vary the controls together around the actual light and strong outputs because the isolated signed responses poorly predicted emitted packet contrast. [Fitting word and expression results](/eval/fine-tuning-suite/sophon-voice/receipts/graded-protected-adjacent.0Y9Byo/packet-aware-accent.cDClt6/emitted-fitting/fitting-word-robustness.json) · [Frozen combination decision](/eval/fine-tuning-suite/sophon-voice/receipts/graded-protected-adjacent.0Y9Byo/packet-aware-accent.cDClt6/emitted-fitting/emitted-grade-selection.json)

### Measure combined pitch and contrast around both emitted strengths

On 30 fitting cases, a 3×3 pitch and contrast grid generated 480 native WAVs that repeated byte for byte. The 90 stock and center WAVs came from the sealed archive. The analysis used 177 of 179 independently timed words and measured the actual decoder joins. On 120 corner comparisons per grade, the median error from adding the separately measured adjustments was 0.82 dB at light and 1.10 dB at strong. Predicting no change had errors of 0.61 and 0.74 dB. The measured joint responses formed the basis of the fit. [Native capture](/eval/fine-tuning-suite/sophon-voice/receipts/graded-protected-adjacent.0Y9Byo/joint-packet-response.tbJOXT/capture/summary.json) · [Joint fitting results](/eval/fine-tuning-suite/sophon-voice/receipts/graded-protected-adjacent.0Y9Byo/joint-packet-response.tbJOXT/joint-fit.json)

Four of 81 grade combinations passed the acoustic screen. The first choice kept light unchanged and raised strong-grade pitch commands by up to 35% within the original bounds. It retained 44/60 ordered steps and reduced strong-grade median paired join prominence by 0.45 dB. Omitted-family selection retained 44/60 across 17 fitting scripts. It reduced strong paired prominence by 0.52 dB and slightly increased light endpoint error. Both word clocks reused 61 identical results and scored 29 changed clips. Strong CTC checks with added edits fell from three to two and first-word misses fell from five to four. Whisper and both light-grade word checks retained their previous counts. The fitting decision advanced the first choice to held development. [Joint fitting results](/eval/fine-tuning-suite/sophon-voice/receipts/graded-protected-adjacent.0Y9Byo/joint-packet-response.tbJOXT/joint-fit.json) · [Independent fitting word gate](/eval/fine-tuning-suite/sophon-voice/receipts/graded-protected-adjacent.0Y9Byo/joint-packet-response.tbJOXT/joint-word-decision.json)

All 68 held WAVs and all 17 zero controls reproduced exactly. The choice retained 23/34 ordered steps on 380 common cells, against the required 26. Strong endpoint loss improved from 0.4189 to 0.4137. The light endpoint stayed exact. Whisper regressions relative to stock fell from ten to nine, CTC added zero, and Parakeet flagged one additional recording. Default-voice similarity at strong fell from 0.584 to 0.565. The choice missed qualification. [Held decision](/eval/fine-tuning-suite/sophon-voice/receipts/graded-protected-adjacent.0Y9Byo/joint-packet-response.tbJOXT/held-evaluation/development-decision.json) · [Three word clocks](/eval/fine-tuning-suite/sophon-voice/receipts/graded-protected-adjacent.0Y9Byo/joint-packet-response.tbJOXT/held-evaluation/third-clock/joint-controls-held/three-clock-verdict.json) · [Speaker comparison](/eval/fine-tuning-suite/sophon-voice/receipts/graded-protected-adjacent.0Y9Byo/joint-packet-response.tbJOXT/held-evaluation/speaker/results.json)

The 68-WAV retrace preserved every PCM digest and recorded the first emitted join at sample 3,840, or 160 ms, on all 17 held scripts. Later positions varied with decoder batching. The selected control reduced median strong-grade prominence by 0.13 dB at nominal positions. Its median change was 0.00 dB at the actual joins. For the earlier continuity-aware fit, the median strong paired change was −0.41 dB on the nominal clock and +0.38 dB on the emitted clock. The nominal metric and the actual join metric measure different phases of the same recordings. Native replay now preserves the emitted offsets for future audits. [Same-PCM comparison of both clocks](/eval/fine-tuning-suite/sophon-voice/receipts/graded-protected-adjacent.0Y9Byo/joint-packet-response.tbJOXT/recorded-joins/join-clock-comparison.json)

### Separate E2 block effects from the emitted HiFT clock

In 30 fitting utterances, replayed the exact stock mel and an E2-origin intervention under both the original HiFT windows and an 80 ms HiFT prefix delay. The E2 intervention added the difference between the paired eager solves to the exact native stock mel, holding the original words, duration, and noise IDs fixed. All 150 PCM tracks repeated byte for byte and all stock digests matched their original recordings. Across 24 strong cue comparisons, the 160 ms E2 shift moved the low-band pulse by a median 143.76 ms. Across 26 strong cue comparisons, the isolated HiFT delay moved it by a median 0.0008 ms. The median HiFT-only waveform difference was 0.16% of stock RMS. In these recordings the periodic pulse followed the E2 block origin. [Paired waveform phase analysis](/eval/fine-tuning-suite/sophon-voice/receipts/graded-protected-adjacent.0Y9Byo/packet-phase-isolation.nSy6Y2/phase-score.json) · [Waveform and word attribution](/eval/fine-tuning-suite/sophon-voice/receipts/graded-protected-adjacent.0Y9Byo/packet-phase-isolation.nSy6Y2/failure-attribution.json)

Blending the staggered E2 estimate into the low mel bands at native block edges reduced median cue modulation by 2.93 dB across 14 supported cue windows. One full-clip result worsened more than the 3 dB limit, CTC and Whisper flagged three and two added word checks, and one supported word was lost. The sweep then rendered 90 new exact WAVs at 25%, 50%, and 75% strength. Median cue reductions were 0.80, 1.15, and 2.50 dB. The 50% setting was the smallest acoustic pass. It added three CTC checks and one Whisper check and lost one aligned word span. The lost span contained identical PCM and the recognizers returned the same transcripts as stock. CTC confidence fell from 0.812 to 0.675, below the existing timing-support threshold. The half-strength fit missed the frozen word gate and the held recordings stayed sealed. [Full-strength word screen](/eval/fine-tuning-suite/sophon-voice/receipts/graded-protected-adjacent.0Y9Byo/packet-phase-isolation.nSy6Y2/phase-word-score.json) · [Strength selection](/eval/fine-tuning-suite/sophon-voice/receipts/graded-protected-adjacent.0Y9Byo/packet-phase-isolation.nSy6Y2/blend-fit/blend-acoustic-score.json) · [Selected word screen](/eval/fine-tuning-suite/sophon-voice/receipts/graded-protected-adjacent.0Y9Byo/packet-phase-isolation.nSy6Y2/blend-fit/phase-word-score.json) · [Selected CTC receipt](/eval/fine-tuning-suite/sophon-voice/receipts/graded-protected-adjacent.0Y9Byo/packet-phase-isolation.nSy6Y2/blend-fit/capture/ctc/summary.json)

### Distill the alternate E2 context with phonetic preservation

The causal eight-band residual trained on 30 fitting clips with 825 paired-origin teacher frames and 4,088 mel frames protected by timed word edges. The waveform stage regenerated native pitch and excitation and trained for 60 updates. Its frozen independent phone network supplied 7,292 frame distributions, including 5,252 within timed words. The loss covered the whole utterance and the largest phone deviations. The first update verified that the phone loss reached the correction parameters through native PCM. The 15 calibration scripts stayed separate. [Training evidence](/eval/fine-tuning-suite/sophon-voice/receipts/graded-protected-adjacent.0Y9Byo/phase-phone-preservation.yjl3ct/fit/training-evidence.json) · [Native phone gradient](/eval/fine-tuning-suite/sophon-voice/receipts/graded-protected-adjacent.0Y9Byo/phase-phone-preservation.yjl3ct/fit/phone-gradient.json)

The initial GPU residual replay exceeded the existing numerical tolerance for packetwise equivalence. The same checkpoint passed that check using the existing CPU residual route, then reproduced both strengths through the original HiFT and all 15 stock and zero pairs exactly. Calibration reused 15 archived stock scores and measured the two recognizers on 30 changed tracks. At half strength there were zero added word checks or lost timing spans. Median cue reduction was 0.054 dB against 1 dB required, while the median recorded-join contrast fell 0.356 dB. Full strength raised cue modulation 0.418 dB and lost one supported word span. Neither setting advanced. [Calibration decision](/eval/fine-tuning-suite/sophon-voice/receipts/graded-protected-adjacent.0Y9Byo/phase-phone-preservation.yjl3ct/fit/calibration/selection.json)

Reproducing the absolute-penalty initialization gave a mean absolute correction of 0.00047 mel units on the teacher frames. The final waveform fit raised it to 0.01479, with 0.01356 on the other frames. An equal-budget three-fold comparison replaced the absolute penalties outside target frames with squared penalties. On omitted fitting transcripts it lowered teacher MAE from 0.09665 to 0.08184 across 6,600 target values. Mean correction in protected regions rose from 0.00093 to 0.04803 mel units. The balanced seed can recover more of the target and needs a native word and acoustic qualification. [Seed attribution](/eval/fine-tuning-suite/sophon-voice/receipts/graded-protected-adjacent.0Y9Byo/phase-phone-preservation.yjl3ct/seed-attribution.json) · [Script-disjoint seed comparison](/eval/fine-tuning-suite/sophon-voice/receipts/graded-protected-adjacent.0Y9Byo/phase-phone-preservation.yjl3ct/balanced-seed/summary.json)

Repeating the same 60 waveform updates with the balanced seed preserved the original optimizer partition, policy and phone teacher. Both strengths rendered exactly on 15 calibration utterances, and both original word clocks reused the matching stock PCM results. At half strength, median cue reduction improved from 0.054 to 0.567 dB against the required 1 dB. Neither recognizer added a word edit, and one supported span was lost. Prominence at the recorded HiFT joins rose by a median 0.528 dB. Full strength reduced cue modulation by 0.521 dB, added one word-check regression and raised actual join prominence by 2.156 dB. Both strengths passed the whole-clip and cue-level guards. The candidate missed calibration and the held panel stayed sealed. The two measured phases support separate training terms for E2 pulse reduction and HiFT join preservation. [Balanced fit](/eval/fine-tuning-suite/sophon-voice/receipts/graded-protected-adjacent.0Y9Byo/phase-phone-preservation.yjl3ct/balanced-run/fit/fit.json) · [Calibration decision](/eval/fine-tuning-suite/sophon-voice/receipts/graded-protected-adjacent.0Y9Byo/phase-phone-preservation.yjl3ct/balanced-run/fit/calibration/selection.json)

### Preserve emitted PCM joins while training the E2 correction

Keep the balanced seed, 30 archived Phosphor fitting clips and original full-utterance phone loss. Derive join offsets from the actual PCM emission slices. A differentiable 22–85 Hz filter and 18 ms RMS envelope measure the local peak, its prominence above nearby flanks and its prominence relative to the space between joins. Penalize increases over stock in each measure. Including the absolute peak discourages raising the intervening audio. Keep the existing E2 pulse target and use the independent emitted-join measurement on the same 15 calibration scripts with a required median increase of at most 0 dB. Both Whisper and CTC must still preserve word checks and timing support. Use the archived same-voice stock PCM and reserve the 15 held scripts until a strength passes. [Pinned training inputs](/eval/fine-tuning-suite/sophon-voice/receipts/graded-protected-adjacent.0Y9Byo/e2-two-clock.82eNia/fit-inputs.sha256) · [Frozen calibration policy](/eval/fine-tuning-suite/sophon-voice/receipts/graded-protected-adjacent.0Y9Byo/e2-two-clock.82eNia/eval-policy.json)

The 60-update fit covered 405 joins and verified a finite gradient from the emitted-join loss through the original decoder. Both strengths passed the E2 cue reduction threshold on six eligible cues. The median reduction was 1.058 dB at half strength and 2.561 dB at full strength. Both had zero added word checks, lost timing spans, whole-clip regressions and cue-level misses across the 15 calibration utterances. Recorded-join contrast rose by 1.004 dB at half strength and 1.735 dB at full strength. Both failed the registered decision and the 15 held clips stayed sealed. [Gradient receipt](/eval/fine-tuning-suite/sophon-voice/receipts/graded-protected-adjacent.0Y9Byo/e2-two-clock.82eNia/fit/join-gradient.json) · [Calibration decision](/eval/fine-tuning-suite/sophon-voice/receipts/graded-protected-adjacent.0Y9Byo/e2-two-clock.82eNia/fit/calibration/selection.json)

The median local prominence at actual joins fell by 0.242 and 0.039 dB, while midpoint prominence fell by 0.872 and 1.573 dB. Absolute join peaks rose by 0.160 and 0.141 dB. Of the 201 scored midpoint positions, 186 sit exactly on an E2 packet start. The failed contrast consequently mixes the E2 target with the HiFT comparison. Use the archived independent phase shifts to test phase-specific measurements on the fitting set before registering another calibration. [Contrast attribution](/eval/fine-tuning-suite/sophon-voice/receipts/graded-protected-adjacent.0Y9Byo/e2-two-clock.82eNia/join-contrast-attribution.json)

### Identify audible join effects at fixed sample positions

Reused the four audited PCM arms for each of the 30 fitting scripts. Holding E2 fixed while delaying HiFT by 80 ms moved 405 unique joins. In 60 paired comparisons, the median low-frequency contrast changed by 0.00012 dB at the same sample positions and by 1.397 dB when the measurement followed the repositioned joins. The median waveform difference was 5.12 PCM16 counts RMS for the HiFT shift and 4,561 for the E2 shift. Individual HiFT comparisons had sample differences up to 1,834 counts. The stock audio had one join step at least twice its local 99th percentile in 435 measured joins. Preserve localized sample-step checks alongside the low-band measurements. [Intervention audit](/eval/fine-tuning-suite/sophon-voice/receipts/graded-protected-adjacent.0Y9Byo/join-reference-isolation.JYubh0/audit.json) · [Reproduction evidence](/eval/fine-tuning-suite/sophon-voice/receipts/graded-protected-adjacent.0Y9Byo/join-reference-isolation.JYubh0/evidence.sha256)

For the next fit, keep the balanced initialization, independent phone objective and 1 dB cue threshold. Train against the stock peak and local prominence at each original join, and penalize any PCM step that exceeds both the stock step and the stock local 99th percentile. Register calibration before rendering both candidate strengths. Require both median acoustic changes to be at most 0 dB and no new step above twice the local stock 99th percentile and the original step. Keep the earlier midpoint contrast in the decision for comparison. Preserve the whole-clip, cue level, word and timing gates, and reserve the held speech for one qualifying strength. [Training policy](/eval/fine-tuning-suite/sophon-voice/receipts/graded-protected-adjacent.0Y9Byo/e2-fixed-join.9thQ2f/policy.json) · [Calibration policy](/eval/fine-tuning-suite/sophon-voice/receipts/graded-protected-adjacent.0Y9Byo/e2-fixed-join.9thQ2f/eval-policy.json)

Rescoring the previous candidate with the fixed-join measures also rejected both strengths. Half strength raised the median low-band join peak 0.160 dB and full strength raised it 0.141 dB. Neither increased median local prominence or introduced a PCM step outlier. This archived comparison isolates the remaining fixed-position peak failure. [Prior candidate diagnostic](/eval/fine-tuning-suite/sophon-voice/receipts/graded-protected-adjacent.0Y9Byo/e2-fixed-join.9thQ2f/prior-fit-fixed-join-audit.json)

After 60 fixed-reference updates, full strength reduced E2 cue modulation by a median 2.006 dB over six qualified cues. At the actual joins it reduced median peak by 0.006 dB and median local prominence by 0.171 dB, with no added step outliers. Both recognizers preserved the existing word-check counts on all 15 recordings. Two aligned word spans lost independent support. Half strength reduced cue modulation by 0.827 dB, raised median local join prominence by 0.083 dB, and lost one timing span. Both candidates failed the registered decision and the held clips remain sealed. [Fixed-join fit](/eval/fine-tuning-suite/sophon-voice/receipts/graded-protected-adjacent.0Y9Byo/e2-fixed-join.9thQ2f/fit/fit.json) · [Calibration decision](/eval/fine-tuning-suite/sophon-voice/receipts/graded-protected-adjacent.0Y9Byo/e2-fixed-join.9thQ2f/fit/calibration/selection.json)

Both strengths shifted one CTC word onset 20 ms later while Whisper held its original interval. The overlap fell from 40 ms to 20 ms. At full strength CTC could no longer anchor a second word to the reference, while Whisper retained its timing. The two losses identify the active constraint at full strength. Preserve recognizer support in fitting through lexical boundaries with narrow timing overlap before rerunning calibration. [Word timing attribution](/eval/fine-tuning-suite/sophon-voice/receipts/graded-protected-adjacent.0Y9Byo/e2-fixed-join.9thQ2f/lost-timing-audit.json)

### Supervise when phones occur within each word

Keep the balanced seed and pulse, fixed PCM join and whole-utterance phone losses. Build time windows from the union of each independently matched word's CTC and Whisper intervals on the fitting clips. Inside each window, use the frozen phone recognizer's stock output to supervise both the temporal distribution of each supported phone and its total probability mass. Weight the narrow timing overlaps more heavily and keep the original end-to-end calibration requirements. The optimizer uses stock-phone targets from the 30 fitting clips. Evaluate with the previously registered CTC and Whisper scorers on separate scripts. [Pinned fit inputs](/eval/fine-tuning-suite/sophon-voice/receipts/graded-protected-adjacent.0Y9Byo/e2-word-timing.Ogbmwi/fit-inputs.sha256) · [Training policy](/eval/fine-tuning-suite/sophon-voice/receipts/graded-protected-adjacent.0Y9Byo/e2-word-timing.Ogbmwi/policy.json)

The fit completed 60 updates over 318 timed words and verified a gradient through original native PCM. On fitting clips, a controlled advance of 20 ms raised the median timing objective from zero to 1.231, and a 20 ms delay raised it to 1.133. On the 15 calibration clips, both strengths passed the fixed-position join, level and word-edit checks. Half strength preserved every timing span and reduced cue modulation 0.783 dB. Full strength reduced it 1.315 dB and lost one timing span where the CTC onset moved 20 ms later. The previous fit lost two spans at full strength. Neither original strength qualified. [Timing gradient](/eval/fine-tuning-suite/sophon-voice/receipts/graded-protected-adjacent.0Y9Byo/e2-word-timing.Ogbmwi/fit/timing-gradient.json) · [Shift response](/eval/fine-tuning-suite/sophon-voice/receipts/graded-protected-adjacent.0Y9Byo/e2-word-timing.Ogbmwi/timing-sensitivity.json) · [Calibration decision](/eval/fine-tuning-suite/sophon-voice/receipts/graded-protected-adjacent.0Y9Byo/e2-word-timing.Ogbmwi/fit/calibration/selection.json) · [Lost timing support](/eval/fine-tuning-suite/sophon-voice/receipts/graded-protected-adjacent.0Y9Byo/e2-word-timing.Ogbmwi/lost-timing-audit.json)

The original gains bracket the two constraints. Register a single midpoint trial at 0.75 before rendering, preserve the exact checkpoint and calibration policy, and verify a new original PCM replay. Open the independent held panel only on a passing calibration decision. [Midpoint registration](/eval/fine-tuning-suite/sophon-voice/receipts/graded-protected-adjacent.0Y9Byo/e2-word-timing-midpoint.hzfZBx/registration.json)

The midpoint reduced median cue modulation by 1.207 dB, lowered the fixed-position join peak by 0.160 dB and lowered local join prominence by 0.701 dB. It preserved every previously supported timing span and added no sample-step or level misses. CTC inserted one token in a closing-laugh comparison. The middle gain consequently missed the word gate even though both endpoint gains preserved word-edit counts. This motivates lexical supervision across gains and around nonverbal cue transitions. The independent held panel remained sealed. [Midpoint calibration](/eval/fine-tuning-suite/sophon-voice/receipts/graded-protected-adjacent.0Y9Byo/e2-word-timing-midpoint.hzfZBx/fit/calibration/selection.json) · [Recognizer attribution](/eval/fine-tuning-suite/sophon-voice/receipts/graded-protected-adjacent.0Y9Byo/e2-word-timing-midpoint.hzfZBx/edit-audit.json)

### Train all three correction gains on fitting speech

Train every one of the 30 fitting clips at 0.50, 0.75 and 1.00 gain, rotating the gain across epochs. The fitting pulse target scales with gain. All calibration gates keep their original thresholds. Preserve stock phone timing, fixed-position join peaks and local levels as before. Add a penalty on large increases in phone probability at frames outside independently timed words where the original phone recognizer assigned at least 80% probability to blank. Use the original PCM and the same cue energy and envelope targets, including laughter and breaths. The penalty depends on stock and candidate acoustics for each fitting clip. Evaluate the three gains on the unchanged calibration panel, and reserve the separate held panel for a fully qualified strength. [Training policy](/eval/fine-tuning-suite/sophon-voice/receipts/graded-protected-adjacent.0Y9Byo/e2-graded-lexical.fRZhu8/policy.json) · [Calibration policy](/eval/fine-tuning-suite/sophon-voice/receipts/graded-protected-adjacent.0Y9Byo/e2-graded-lexical.fRZhu8/eval-policy.json)

Parakeet scored all 15 stock and midpoint pairs from the preceding fit. Both sets had three total word edits and no pair gained edits. Parakeet and Whisper agreed on the closing-laugh clip where CTC inserted a low-confidence token at 3.80 seconds, inside the independently bracketed laugh interval. The registered CTC failure remains part of the decision. [Third-recognizer comparison](/eval/fine-tuning-suite/sophon-voice/receipts/graded-protected-adjacent.0Y9Byo/e2-graded-lexical.fRZhu8/prior-midpoint-independent-words/comparison.json) · [Prior calibration](/eval/fine-tuning-suite/sophon-voice/receipts/graded-protected-adjacent.0Y9Byo/e2-word-timing-midpoint.hzfZBx/fit/calibration/selection.json)

The new fit verified 90 updates, 318 aligned words and 1,894 protected blank frames. At 0.50, 0.75 and 1.00 gain, the median pulse reduction was 0.519, 1.151 and 1.118 dB. Fixed-position join peaks rose 0.272, 0.148 and 0.583 dB. The studied closing-laugh insertion cleared. One opening-laugh recording accounted for both added word checks at the endpoints and each lost timing span at 0.75 and 1.00 gain. No arm passed. Repeat the same schedule with the stock blank term set to zero to isolate its contribution from training at three gains. [Three-gain fit](/eval/fine-tuning-suite/sophon-voice/receipts/graded-protected-adjacent.0Y9Byo/e2-graded-lexical.fRZhu8/fit/fit.json) · [Calibration and attribution](/eval/fine-tuning-suite/sophon-voice/receipts/graded-protected-adjacent.0Y9Byo/e2-graded-lexical.fRZhu8/fit/calibration/selection.json) · [Registered paired policy](/eval/fine-tuning-suite/sophon-voice/receipts/graded-protected-adjacent.0Y9Byo/e2-graded-blank-ablation.eiDBSU/policy.json)

The matched gain-only fit used the same seed, data order, gain assignments, 90 updates and stock references. Removing the penalty lowered the paired median join peak at every gain. At half strength, the fit reduced the pulse 1.364 dB while preserving word counts, timing, local join prominence and all step and level checks. Its median fixed-position join peak rose 0.176 dB against the zero-increase gate. At 0.75 gain the peak rose 0.018 dB and one word check and one timing span regressed. Full strength reduced the pulse 1.878 dB and lowered the peak by 0.083 dB, with one new word check and a 0.083 dB increase in local join prominence. No arm qualified to open the held panel. [Matched ablation](/eval/fine-tuning-suite/sophon-voice/receipts/graded-protected-adjacent.0Y9Byo/e2-graded-blank-ablation.eiDBSU/paired-ablation.json) · [Calibration decision](/eval/fine-tuning-suite/sophon-voice/receipts/graded-protected-adjacent.0Y9Byo/e2-graded-blank-ablation.eiDBSU/fit/calibration/selection.json)

Verified a larger fitting pool of 90 original-voice recordings and their exact PCM, archived mel features and both word clocks. It contains 18 clips per cue class and 952 independently aligned words, including 171 with at most 60 ms of overlap. Excluded 60 distinct transcripts registered for calibration or held use across the source panels. Use the broader pool to address the remaining local peak and transition misses against the matched gain-only fit. [Expanded optimizer readiness](/eval/fine-tuning-suite/sophon-voice/receipts/graded-protected-adjacent.0Y9Byo/e2-graded-blank-ablation.eiDBSU/expanded-readiness/readiness.json)

### Calibrate the broader three-gain fit

Pass the verified optimizer inventory with `--fitting-inventory` and `--fitting-inventory-sha256` to admit the original 30 training clips and the 60 additional native recordings. The same conditioning, engine, exact PCM and independent word-clock checks apply to all three archives. Keep the fitted seed from the original 30 clips. The additional clips use their original waveform and word boundaries during waveform training. Train each optimizer clip at every gain with the same loss weights as the gain-only comparison. Use only the original 15 calibration scripts for strength selection and leave all registered reserve transcripts outside training. [Expanded fitting inventory](/eval/fine-tuning-suite/sophon-voice/receipts/graded-protected-adjacent.0Y9Byo/e2-graded-expanded.disSJD/fitting-inventory.json) · [Pinned training inputs](/eval/fine-tuning-suite/sophon-voice/receipts/graded-protected-adjacent.0Y9Byo/e2-graded-expanded.disSJD/fit-inputs.sha256)

The expanded fit completed 270 updates. Median fixed join peaks fell by 0.386, 0.677 and 0.663 dB across the three strengths, while the E2 pulse increased by 0.220, 0.115 and 0.828 dB. Half and full strength preserved every registered word and timing check. At 0.75 strength one word check worsened and two timing spans lost support. The pulse decreased or stayed level across 3 of 12 adjacent gain steps, compared with 10 of 12 in the smaller gain-only fit. No strength qualified. The larger sample pool also increased the update budget from 90 to 270 with otherwise unchanged loss and optimizer settings. [Calibration decision](/eval/fine-tuning-suite/sophon-voice/receipts/graded-protected-adjacent.0Y9Byo/e2-graded-expanded.disSJD/fit/calibration/selection.json) · [Paired comparison](/eval/fine-tuning-suite/sophon-voice/receipts/graded-protected-adjacent.0Y9Byo/e2-graded-expanded.disSJD/expanded-calibration-comparison.json)

Capture E2 packet origins 0 and 8 on the 60 added fitting clips while keeping the absolute noise IDs, native content and history duration fixed. Reuse the original 30 paired traces. Fit and measure the mel teacher across three archive-disjoint folds of optimizer speech, then save the pooled seed with its full fitting inventory digest. The new seed remains subject to native PCM calibration and the unchanged held qualification. [Anchored archive capture](/eval/fine-tuning-suite/sophon-voice/receipts/graded-protected-adjacent.0Y9Byo/e2-graded-expanded.disSJD/additional-origins/anchored/trace-policy.sha256) · [Expanded archive capture](/eval/fine-tuning-suite/sophon-voice/receipts/graded-protected-adjacent.0Y9Byo/e2-graded-expanded.disSJD/additional-origins/expanded/trace-policy.sha256)

The new traces produced 15,592 supervised mel values across all 90 fitting clips. Training on two archives beat the zero-correction reference on each omitted archive. The original seed still had lower error than the pooled seed on both additional archives. Across the three archives, mean absolute target error was 0.0692 for the original seed, 0.0862 for the pooled seed, 0.1411 for the gain-only waveform checkpoint and 0.3708 for the expanded waveform checkpoint. Mean adjustments around timed words grew from 0.0474 mel units for the original seed to 0.2621 for the expanded checkpoint. Use the original seed and retain the measured phase targets during waveform optimization. The fitting-only comparison leaves PCM calibration and held qualification pending. [Archive-disjoint transfer](/eval/fine-tuning-suite/sophon-voice/receipts/graded-protected-adjacent.0Y9Byo/e2-graded-expanded.disSJD/expanded-phase-teacher/summary.json) · [Waveform target retention](/eval/fine-tuning-suite/sophon-voice/receipts/graded-protected-adjacent.0Y9Byo/e2-graded-expanded.disSJD/expanded-phase-teacher/waveform-teacher-comparison.json)

### Retain signed phase targets in the waveform objective

Supply `--phase-plan` with its checksum and the pinned fitting inventory. Verify that the 90 teacher records match the stock mel and optimizer transcripts across the three archives. Train at the three registered gains from the original seed. Normalize the mel change by the applied gain and match its signed low-band phase target on 1,949 supervised frames. Penalize adjustments on other frames using the original seed's word-guard weights. The new term uses weight 6.0 in the otherwise matched waveform fit. Keep all registered calibration gates and the independent held recordings outside fitting. [Training policy](/eval/fine-tuning-suite/sophon-voice/receipts/graded-protected-adjacent.0Y9Byo/e2-phase-retention.hsAqg8/policy.json) · [Phase plan](/eval/fine-tuning-suite/sophon-voice/receipts/graded-protected-adjacent.0Y9Byo/e2-phase-retention.hsAqg8/phase-plan.json)

Measure the phase target independently by applying its signed mel correction directly to the supported fitting frames with a short taper. Compare both the original stock excitation and regenerated excitation on the exact native sample clock. Keep the target replay as an acoustic diagnosis on fitting speech. Its score does not enter calibration or held admission. [Direct target replay inputs](/eval/fine-tuning-suite/sophon-voice/receipts/graded-protected-adjacent.0Y9Byo/e2-phase-retention.hsAqg8/teacher-native-replay/inputs.sha256)

The direct teacher changed 35 of 90 fitting clips with measurable cue windows. Across those cues, regenerated excitation reduced the median pulse by 1.153 dB and original excitation reduced it by 0.893 dB. In both paths the median change in fixed-position join peaks and local prominence was within floating-point precision of zero. No new join step outliers appeared. This verifies an acoustic effect from the target on fitting speech with a known frame mask. An inference-time model still needs to find those regions and preserve the words. [Direct target replay](/eval/fine-tuning-suite/sophon-voice/receipts/graded-protected-adjacent.0Y9Byo/e2-phase-retention.hsAqg8/teacher-native-replay/pcm/summary.json)

The retuned fit completed 270 waveform updates with finite gradients from the signed phase objective. Across 15,592 fitting target values, mean absolute error fell from 0.3708 in the matched waveform fit to 0.1754 with phase retention. Mean change around timed words fell from 0.2621 to 0.1193 mel units. The original seed measured 0.0692 and 0.0474 respectively. These fitted-target measurements establish how much phase information the new objective retained. [Gradient receipt](/eval/fine-tuning-suite/sophon-voice/receipts/graded-protected-adjacent.0Y9Byo/e2-phase-retention.hsAqg8/fit/phase-gradient.json) · [Waveform target attribution](/eval/fine-tuning-suite/sophon-voice/receipts/graded-protected-adjacent.0Y9Byo/e2-phase-retention.hsAqg8/waveform-teacher-comparison.json)

On 15 calibration clips, median pulse modulation rose 0.174 dB at half gain and 0.023 dB at three-quarter gain. It fell 0.039 dB at full gain. The full-gain fit preserved word and timing checks and passed both fixed-position join measures. The two lower gains each added one word check. Across the six measurable cue windows, 7 of 12 adjacent gain steps kept the pulse level or reduced it, up from 3 of 12 in the matched expanded baseline. Every arm missed calibration. The held panel remains sealed. [Calibration decision](/eval/fine-tuning-suite/sophon-voice/receipts/graded-protected-adjacent.0Y9Byo/e2-phase-retention.hsAqg8/fit/calibration/selection.json) · [Matched calibration](/eval/fine-tuning-suite/sophon-voice/receipts/graded-protected-adjacent.0Y9Byo/e2-phase-retention.hsAqg8/phase-calibration-comparison.json)

Train a causal frame readout to predict the direct teacher's support mask from current and past stock mels. Score each optimizer archive after fitting on the other two. Packet position alone achieved average precision of 0.066–0.114 across the three folds. The five-frame readout achieved 0.307–0.459, and the 16-frame readout reached 0.314–0.472. With a fixed 0.90 score, the longer readout found 25–35% of target frames at 36–59% precision. Activations occurred on 0.48–1.33% of the protected word-edge frames. Use these measures for the next joint location and correction fit. Neither readout has passed the native waveform and independent speech checks. [Five-frame transfer](/eval/fine-tuning-suite/sophon-voice/receipts/graded-protected-adjacent.0Y9Byo/e2-phase-retention.hsAqg8/phase-support/fit/summary.json) · [16-frame transfer](/eval/fine-tuning-suite/sophon-voice/receipts/graded-protected-adjacent.0Y9Byo/e2-phase-retention.hsAqg8/phase-support-longer-context/fit/summary.json)

### Train a causal gate with the original waveform objective

Pass `--support-summary` with its SHA-256 to initialize the frame readout. The receipt must match the fitting inventory and phase plan. A sigmoid of the 16-frame readout scales the bounded low-band correction. Train both components through the original HiFT waveform and add frame-support cross-entropy at weight 0.4 with a positive-label weight of 4. Keep the signed phase target, three gains, original PCM schedule, and independent calibration policy. The fit receipt binds both checkpoint files and the gradient from rendered PCM to the readout. Resume calibration and admitted held replay through `load_phase_phone_fit` so both components are restored. [Run inputs](/eval/fine-tuning-suite/sophon-voice/receipts/graded-protected-adjacent.0Y9Byo/e2-localized-phase.XkCilD/fit-inputs.sha256)

The fit finished 270 updates, 90 per gain. Across the 90 fitting clips, joint localization reduced signed phase target mean absolute error from 0.1754 to 0.1063 relative to the waveform fit and reduced mean guarded-frame changes from 0.1193 to 0.0032 mel units. The initialized readout reached average precision 0.638 on those same fitting clips and the jointly trained readout reached 0.450. At a 0.90 score, precision increased from 66.3% to 82.1% while recall fell from 44.6% to 4.9%. Those same-clip scores quantify a shift toward sparse, high-confidence updates. The archive-disjoint readout scores above remain the measure of transfer. [Native gradient proof](/eval/fine-tuning-suite/sophon-voice/receipts/graded-protected-adjacent.0Y9Byo/e2-localized-phase.XkCilD/fit/localization-gradient.json) · [Fitting comparison](/eval/fine-tuning-suite/sophon-voice/receipts/graded-protected-adjacent.0Y9Byo/e2-localized-phase.XkCilD/localization-diagnostic.json)

Both word checks scored all 45 candidate WAVs across the 15 calibration clips. On six measurable cues, median pulse reductions were 0.193, 0.192 and 0.587 dB at gains 0.50, 0.75 and 1.00. Full gain preserved words and timing, with no added whole-clip, level or join-step outliers. Median peak at the original PCM joins rose 0.025 dB and all three gains missed the fixed-join guard and the 1 dB pulse requirement. At three-quarter gain, one timed span also lost support. The pulse stayed level or fell across 9 of 12 adjacent gain steps, up from 7 of 12 in the preceding fit. The held panel remains sealed. [Calibration decision](/eval/fine-tuning-suite/sophon-voice/receipts/graded-protected-adjacent.0Y9Byo/e2-localized-phase.XkCilD/fit/calibration/selection.json) · [Matched calibration comparison](/eval/fine-tuning-suite/sophon-voice/receipts/graded-protected-adjacent.0Y9Byo/e2-localized-phase.XkCilD/paired-calibration-comparison.json)

### Separate detector coverage from the learned correction

Replay the four combinations at full gain through the original native schedule, using the initialized and trained versions of each component. Keep every optimizer clip and measure pulse modulation on the 35 original cue windows with both phase targets and enough acoustic support. The two detectors found 870 and 96 of the same 1,949 target frames at a 0.90 score. The stock controls and all four arms passed PCM digest and sample-clock checks across all 90 scripts. [Component replay inputs](/eval/fine-tuning-suite/sophon-voice/receipts/graded-protected-adjacent.0Y9Byo/e2-localization-components.VIfQsJ/inputs.sha256) · [Fitting PCM comparison](/eval/fine-tuning-suite/sophon-voice/receipts/graded-protected-adjacent.0Y9Byo/e2-localization-components.VIfQsJ/pcm/summary.json)

| Correction | Detector | Median cue pulse change on 35 cues, dB | Median fixed join peak change on 90 clips, dB | Median fixed join prominence change on 90 clips, dB |
| --- | --- | ---: | ---: | ---: |
| Initialized | Initialized | −0.936 | +0.031 | +0.021 |
| Initialized | Trained | −0.120 | +0.006 | +0.002 |
| Trained | Initialized | −1.257 | +0.004 | −0.175 |
| Trained | Trained | −0.139 | −0.019 | −0.055 |

All four arms added zero sample-step outliers across 1,375 positions each. Keeping the trained correction and restoring its initialized detector improved the pulse by a median paired 0.997 dB on the same 35 cues. Seal that pairing for the three-gain calibration with both checkpoint digests, the parent fit receipt, and the fitting-only decision. The first replay stopped at HiFT pitch preparation because the runner created inference tensors. The retry used the native no-grad mode and completed all 450 tracks. [First attempt](/eval/fine-tuning-suite/sophon-voice/receipts/graded-protected-adjacent.0Y9Byo/e2-localization-components.hMsRwG/failure-evidence.sha256) · [Sealed pairing](/eval/fine-tuning-suite/sophon-voice/receipts/graded-protected-adjacent.0Y9Byo/e2-initial-detector.B3oeO7/fit/fit.json)

The initialized-detector pairing produced 45 candidate WAVs across 15 calibration scripts. Median pulse reductions across six measurable cues were 0.854, 0.969 and 1.155 dB at the three gains. Both word checks retained their edit counts at every gain. At three-quarter and full gain, the same short article lost timing support. CTC moved its onset 20 ms later and Whisper kept its original timestamps, reducing overlap from 40 to 20 ms. The full-gain median fixed join peak rose 0.039 dB and its prominence fell 0.041 dB. All three gains missed the join gate. They added zero step outliers and passed the cue-level and whole-clip pulse guards. Held speech remains sealed. The next fit keeps the initialized detector fixed and trains the correction with the original PCM join and short-word timing targets over all fitting speech. [Registered decision](/eval/fine-tuning-suite/sophon-voice/receipts/graded-protected-adjacent.0Y9Byo/e2-initial-detector.B3oeO7/fit/calibration/selection.json)

### Fit the waveform correction with the detector held fixed

Start from the sealed component pairing using `--initial-fit` and its SHA-256 with `freeze_phase_support` enabled. Check that the parent used the same optimizer waveforms, word and phone measurements, origins, and signed phase targets. Train only the correction for 270 updates at the three existing gains. The registered warm-start policy uses a learning rate of 0.00015, doubles the fixed-join and phone-timing loss weights to 3.0 and 1.6, and retains the signed phase weight at 6.0. Before calibration, compare the detector state with the original checkpoint and copy its verified file byte for byte. [Frozen-detector policy](/eval/fine-tuning-suite/sophon-voice/receipts/graded-protected-adjacent.0Y9Byo/e2-frozen-detector.f3nLPH/policy.json) · [Run inputs](/eval/fine-tuning-suite/sophon-voice/receipts/graded-protected-adjacent.0Y9Byo/e2-frozen-detector.f3nLPH/fit-inputs.sha256)

### Calibrate strength from emitted native speech

The registered capture rendered nine native conditions on each of the 41 fitting scripts. Three families tested interpolation toward the repaired conditions, a lexical-repair difference applied to the guarded conditions, and expansion of the guarded strength range. All 369 new WAVs replayed exactly. Both independent word clocks also verified their relation to 410 archived training takes. A single shared choice per grade kept deployment independent of scripts and fixed the checkpoint before protected evaluation.

Of 216 schedules, two retained every baseline acoustic cell. The selected schedule changed only the middle condition by scaling it by 1.15. On training clips, one additional script-grade-clock check went above the stock word error count and three came back to stock or better, reducing the total from 20 to 18. Three raw counts worsened relative to the guarded checkpoint. Ordered steps rose from 57/123 to 58/123 on 914 shared acoustic cells. The local checkpoint and training decision reproduced byte for byte. [Frozen training decision](/eval/fine-tuning-suite/sophon-voice/receipts/emitted-grade-calibration.9YIuEl/fit-1/training-decision.json) · [Reproduction checksums](/eval/fine-tuning-suite/sophon-voice/receipts/emitted-grade-calibration.9YIuEl/reproduced-fit-evidence.sha256)

All 42 protected renders replayed exactly. The 21 stock and prior controls and all 14 low and high renders matched the guarded archive. The middle grade changed all seven recordings. On 158 shared acoustic cells, ordering stayed at 10/21, endpoints tied the guarded checkpoint, and one word check regressed. In 54 paired middle-grade word-start windows, the 95th-percentile step to local amplitude ratio fell from 2.29 to 1.91 and high-band burst prominence rose from 28.51 to 28.87 dB. Chromium verified playback assets for all 42 original-level WAVs. The waveform measures require listening to classify audible artifacts. [Held comparison](/eval/fine-tuning-suite/sophon-voice/receipts/emitted-grade-calibration.9YIuEl/held/ordered-fit-paired-change.json) · [Onset measurements](/eval/fine-tuning-suite/sophon-voice/receipts/emitted-grade-calibration.9YIuEl/held/onset-followup.json) · [Listening report](/eval/fine-tuning-suite/sophon-voice/receipts/emitted-grade-calibration.9YIuEl/held/held-presentation/index.html)

The separate fixed-denominator fit charges absent endpoint values at least the guarded cell's measured loss and uses shared support for ordinal tie-breaking. It was fixed before the first protected result and ranked all 216 schedules on the same training pool. Its selected schedule used the lexical-repair difference at low, the 1.15 expansion at medium and the halfway repair blend at high. Training word checks with added edits against stock fell from 20 to 10 and ordering rose from 57/123 to 64/123. The schedule measured 900 of 1,024 registered cells in common with the guard. The low endpoint loss moved from 0.3389 to 0.3355 on the fixed denominator, and the high loss rose from 0.4509 to 0.4652. Nine raw word counts regressed against the guard. No schedule passed the full training gate. [Training decision](/eval/fine-tuning-suite/sophon-voice/receipts/emitted-grade-calibration.9YIuEl/fixed-support/fit-1/training-decision.json)

All 42 protected renders replayed exactly. On the same 158 cells, ordering fell from 10/21 to 8/21, the low endpoint loss rose from 0.2554 to 0.2811, the high loss rose from 0.3006 to 0.3221, and five word checks added edits. Across 55 paired high-grade word starts, the 95th-percentile sample-step ratio rose from 2.57 to 3.35 and the high-band burst prominence rose from 28.59 to 28.85 dB. Chromium verified all 42 original-level WAVs. Keep the earlier guarded fit as the strength reference. [Held comparison](/eval/fine-tuning-suite/sophon-voice/receipts/emitted-grade-calibration.9YIuEl/fixed-support/held/ordered-fit-paired-change.json) · [Onset measurements](/eval/fine-tuning-suite/sophon-voice/receipts/emitted-grade-calibration.9YIuEl/fixed-support/held/onset-followup.json) · [Listening report](/eval/fine-tuning-suite/sophon-voice/receipts/emitted-grade-calibration.9YIuEl/fixed-support/held/held-presentation/index.html)

### Protect word starts at high cue strength

Warm start from the guarded native strength fit and freeze the low and medium condition vectors. Apply `fit_graded_order.py --protect-high-onsets` to the registered fitting words that have both independent clocks and enough native voicing. The loss measures sample steps around the CTC word start in the original continuous output of the training graph. It charges a candidate peak only above 115% of the same stock peak, with a 0.015 PCM amplitude floor. The existing pitch, periodicity, timing and lexical supervision stays active. The native render path and published punctuation advance stay in use during qualification. Compare both recognizers and the registered expression gates, then audit matched word starts on freshly generated PCM. The development panel remains separate from the source-disjoint listening and physical release checks.

The fit completed 140 updates on 54 acoustic examples, 255 supported word-start windows and 16 lexical rehearsals. The 26 low and medium direction vectors matched the prior weights exactly. GPU 2 reserved a peak of 6,938 MiB. The broker verified release after both GPU jobs. All 42 fresh recordings replayed exactly, and the 35 recordings outside the high setting matched the earlier PCM digests. The listening report was rebuilt from sealed captures and word clocks after correcting its input and retry logic. Chromium verified the 42 original-level WAVs. [Fit and weight identity](/eval/fine-tuning-suite/sophon-voice/receipts/graded-high-onset-fit.tw4iSR/conditions-identity.json) · [Listening report](/eval/fine-tuning-suite/sophon-voice/receipts/graded-high-onset-fit.tw4iSR/held/held-presentation/index.html)

On 154 shared acoustic cells, ordering stayed at 10/21 and high endpoint loss rose from 0.3186 to 0.3524. High-grade median absolute pitch movement rose from 0.37 to 0.46 semitones on 38 matched words, with 2.79 semitones in the corresponding reference. Two high-grade CTC checks added edits, one each for intimate and fear. On 53 shared high-grade word starts, the 95th-percentile absolute sample step rose from 0.353 to 0.389 PCM units, the ratio to the local P99 rose from 2.15 to 2.51 and high-band burst prominence rose from 28.59 to 29.68 dB. The candidate failed the original strength, endpoint and lexical gates. The training loss uses a fixed Talker history, and these results require measuring changes on fresh generated histories before using it for another fit. [Held comparison](/eval/fine-tuning-suite/sophon-voice/receipts/graded-high-onset-fit.tw4iSR/held/ordered-fit-paired-change.json) · [Word-start measurements](/eval/fine-tuning-suite/sophon-voice/receipts/graded-high-onset-fit.tw4iSR/held/onset-followup.json)

### Rehearse separately verified speech-code and residual targets

The training replay regenerated only the 41 changed high-strength takes. The stock and guarded comparison WAVs and their clocks came from the earlier pinned capture at the same seeds. All newly emitted native PCM replayed exactly. On 280 words independently supported in all three arms, the sample-step ratio P95 moved from 2.12 to 2.02. High-band burst prominence rose from 27.17 to 28.84 dB. The number of word starts above the training loss's stock-relative absolute step threshold rose from 56 to 59. CTC edits fell from 13 to 12 and Whisper edits rose from 13 to 15 over 320 registered words. All four word-check regressions occurred in the 27 takes with identical text cursors, adapter windows, decoder batches and native duration. [Training replay comparison](/eval/fine-tuning-suite/sophon-voice/receipts/high-onset-train-replay.4ZtwTB/onset-transfer.json)

The component diagnostic replayed all 27 matching pairs, including cases with and without word regressions, and reproduced the 54 original WAVs byte for byte. Across those pairs, 377 of 1,895 emitted hard-code positions changed. Both recognizers scored the 54 novel hybrid WAVs. Guarded codes recovered two of the four word-count regressions, and the guarded residual recovered the other two. On 178 words supported in every arm, the step ratio P95 was 2.13 for guarded speech, 2.12 for the candidate, 2.33 with guarded codes and 2.45 with the guarded residual. The component combinations establish a lexical recovery path on each fitting case. Their waveform peaks still require supervision and listening. The score retry matched archive identities by waveform hash where take names overlapped. Chromium verified all 16 diagnostic listening tracks. [Component comparison](/eval/fine-tuning-suite/sophon-voice/receipts/high-onset-train-replay.4ZtwTB/component-swaps/acoustic-component-attribution.json) · [Original-level listening report](/eval/fine-tuning-suite/sophon-voice/receipts/high-onset-train-replay.4ZtwTB/component-swaps/listening-report/index.html)

The joint rehearsal starts from the captured high-strength fit. Its two code targets come from complete lexical recoveries on a matched native schedule. Its two residual targets use the exact guarded continuous conditioning where that swap alone recovered the guarded word counts. The residual loss keeps the native candidate code distribution and timing as preservation targets. The fit completed 38 updates on the four repairs and 15 clean generated rehearsals. Peak reserved CUDA memory was 5,046 MiB on GPU 2. [Joint fit](/eval/fine-tuning-suite/sophon-voice/receipts/graded-high-component-fit.JeUsI2/fit-1/summary.json)

All 42 protected recordings replayed exactly. The 35 controls outside high strength matched the guarded PCM, and all 26 low and medium condition vectors stayed byte-identical. Against the word-start checkpoint used to initialize the fit, ordering moved from 10/21 to 11/21, one of two previously added word edits disappeared, and high endpoint error fell from 0.3524 to 0.3408 on 154 shared cells. On 53 shared high-grade starts, the sample-step ratio P95 moved from 2.51 to 2.43, while the absolute sample-step P95 rose from 0.389 to 0.393. Against the earlier guarded checkpoint on 156 cells, the high endpoint error rose from 0.3085 to 0.3311, and the remaining high-strength fear recording added one CTC edit. The step ratio P95 rose from 2.64 to 2.91 across 54 words in that comparison. High-grade median pitch movement reached 0.50 semitones on the 38 common words, against 0.37 for the guard and 2.79 for the matched provider reference. The checkpoint missed the release gates. All original-level protected tracks passed browser verification, and the broker verified both GPU scope releases. [Comparison with starting checkpoint](/eval/fine-tuning-suite/sophon-voice/receipts/graded-high-component-fit.JeUsI2/held/component-fit-vs-warm-start.json) · [Comparison with guarded checkpoint](/eval/fine-tuning-suite/sophon-voice/receipts/graded-high-component-fit.JeUsI2/held/ordered-fit-paired-change.json) · [Protected listening report](/eval/fine-tuning-suite/sophon-voice/receipts/graded-high-component-fit.JeUsI2/held/held-presentation/index.html)

### Fit high strength on listener-rated human endpoints

The full CREMA-D intake recovered 17 same-actor neutral-to-directed pairs with exact CTC and Whisper transcripts on both human takes and the corresponding native take. The 41 voiced observations included 17 anger, seven fear, six happiness and 11 sadness observations. The other 42 pairs had an edit on at least one clock and take. Eight original stock scripts reproduced both their PCM and scheduled mel sequences byte for byte. The source recognizer retry reused the completed CTC outputs and verified the same original 16 kHz inputs. [Source selection and voice votes](/eval/fine-tuning-suite/sophon-voice/receipts/crema-native-endpoints.DC1eI6/source/registration.json) · [Matched measurements and omissions](/eval/fine-tuning-suite/sophon-voice/receipts/crema-native-endpoints.DC1eI6/human-affect-endpoints.json)

`fit_graded_order.py --human-high-only` combines the signed reader targets at the same native word, freezes the low and medium settings, and fits only the high settings for directions represented by the human references. It retains the corresponding graded-acoustic examples and generated lexical rehearsal. The fit took 34 updates from the guarded checkpoint. Of 28 combined native words, 22 across 11 script-direction groups supported native voicing. Three original graded examples and three generated lexical examples also entered the optimizer. The 26 existing lower vectors, two new zero-valued happiness lower vectors and 10 unrelated high vectors kept their initial values exactly. GPU 2 peak reserved memory was 5,382 MiB. [Fit summary](/eval/fine-tuning-suite/sophon-voice/receipts/crema-native-endpoints.DC1eI6/fit-1/summary.json) · [Weight identity](/eval/fine-tuning-suite/sophon-voice/receipts/crema-native-endpoints.DC1eI6/conditions-identity.json)

All 42 protected recordings replayed exactly and Chromium verified their original-level WAVs. Forty matched the guarded PCM byte for byte. The other two were high-strength fear and anger. Both lexical checks passed. On 160 shared cells, high endpoint loss fell from 0.2905 to 0.2788 against the guarded checkpoint, also below the registered previous endpoint of 0.2866. Low endpoint loss remained at 0.2412, below the registered previous endpoint of 0.2696. The shared ordering count stayed at 10/21, below the required 16. On 55 shared high-grade word starts, step-ratio P95 and high-band prominence P95 stayed at 2.57 and 28.59 dB. The absolute sample step P95 rose from 0.350 to 0.387, and high-band burst duration P95 rose from 151 to 176 ms. These acoustic measurements await independent listening. The protected panel lacks happiness and sadness cases for the new high settings. The candidate remains experimental. [Matched guarded comparison](/eval/fine-tuning-suite/sophon-voice/receipts/crema-native-endpoints.DC1eI6/held/ordered-fit-paired-change.json) · [Onset comparison](/eval/fine-tuning-suite/sophon-voice/receipts/crema-native-endpoints.DC1eI6/held/onset-followup.json) · [Protected listening report](/eval/fine-tuning-suite/sophon-voice/receipts/crema-native-endpoints.DC1eI6/held/held-presentation/index.html)

### Fit the low and medium cue settings against the frozen high endpoint

Generate the latest high condition and five fractions of that condition, from 0.20 to 0.80, on the 41 original fitting scripts. All 246 recordings replayed exactly and both independent word clocks scored the original PCM. Thirty-eight high recordings matched the earlier guarded archive byte for byte. The other three used changed high vectors. Stock, low and medium measurements from the guarded archive were reused with their pinned clocks. The fitting scorer counts ordering on the same stock and baseline word-axis support for every setting. A missing candidate measurement removes the affected ordering comparison from the numerator. [Fitting decision and frozen inputs](/eval/fine-tuning-suite/sophon-voice/receipts/anchored-grade-fit.6cpV9E/fit-1/training-decision.json)

One of 21 schedules improved fitting order while retaining the low endpoint error, acoustic coverage and total word edits on both clocks. It kept the fitted low setting and used 0.80 of the high vector as medium. On fixed support it ordered 60/123 steps against 58/123, reduced added word checks from 20 to 17 and reduced Whisper edits from 46 to 43. CTC stayed at 44 edits. Four individual word checks worsened. A second schedule was locked on the same fitting evidence before any new protected score. Using 0.80 of high as low and keeping the fitted medium ordered 64/123 steps, with 37 CTC and 42 Whisper edits. Its low endpoint loss rose from 0.3389 to 0.3454. The high vectors stayed exact for both schedules. [Second fitting selection](/eval/fine-tuning-suite/sophon-voice/receipts/anchored-grade-fit.6cpV9E/order-trial/training-selection.json)

The first schedule completed all 42 exact protected replays and passed both word clocks. On 160 cells shared with the starting checkpoint, ordered steps rose from 10/21 to 12/21. The low-to-medium transition improved from 1/7 to 4/7 and the medium-to-high transition moved from 4/7 to 3/7. Low and high endpoint losses stayed at 0.2412 and 0.2788 on those same cells. The registered scorer measured 162 cells for the new candidate, ordered 11/21 steps and recorded a high endpoint miss on that support. All seven high recordings and the seven low recordings matched the starting PCM byte for byte. At medium strength, the absolute sample step P95 fell from 0.400 to 0.377 across 55 shared word starts. High-band burst prominence P95 rose from 28.49 to 29.87 dB. Chromium verified all 42 original-level listening tracks. [Registered verdict](/eval/fine-tuning-suite/sophon-voice/receipts/anchored-grade-fit.6cpV9E/held/dev-verdict.json) · [Comparison on shared cells](/eval/fine-tuning-suite/sophon-voice/receipts/anchored-grade-fit.6cpV9E/held/ordered-fit-paired-change.json) · [Listening report](/eval/fine-tuning-suite/sophon-voice/receipts/anchored-grade-fit.6cpV9E/held/held-presentation/index.html)

The second schedule completed all 42 exact protected replays. The 35 medium, high and archive-control recordings matched the starting PCM byte for byte. Both lexical checks and both endpoint comparisons passed the registered gates. On the same 160 shared acoustic cells, ordering fell from 10/21 to 9/21, and low endpoint error rose from 0.2412 to 0.2425. Low-strength sample-step ratio P95 rose from 2.51 to 2.95 across 55 shared word starts. Chromium verified all 42 original-level tracks, and the broker verified release after both protected render jobs. The better fitting ordering of the second schedule failed to transfer to the protected scripts. Both schedules missed the 16/21 ordering requirement. [Registered verdict](/eval/fine-tuning-suite/sophon-voice/receipts/anchored-grade-fit.6cpV9E/order-trial/held/dev-verdict.json) · [Shared comparison](/eval/fine-tuning-suite/sophon-voice/receipts/anchored-grade-fit.6cpV9E/order-trial/held/ordered-fit-paired-change.json) · [Listening report](/eval/fine-tuning-suite/sophon-voice/receipts/anchored-grade-fit.6cpV9E/order-trial/held/held-presentation/index.html)

### Train cue spacing from measured native trajectories

`prepare_calibrated_grade_replay.py` binds the emitted strength projections for all 41 original fitting scripts to the starting checkpoint, script registration, voice and archived renders. It requires exact native replay and matching waveform hashes for both word clocks. Rehearsal uses only takes with zero word errors under both clocks, with up to three takes per style and grade picked by a stable hash. This supplies 35 generated examples, including 12 at low, 11 at medium and 12 at high. The seven protected scripts stay outside both preparation and fitting. [Preparation and input hashes](/eval/fine-tuning-suite/sophon-voice/receipts/calibrated-order-replay.X9TVKG/replay-preparation-evidence.sha256)

`fit_graded_order.py --emitted-anchors` starts each projected training trajectory at the strength measured on actual audio. During the fit, it adds the change measured by the differentiable decoder relative to that decoder's own starting point. The loss rewards positive steps toward the registered intervals, retains the acoustic endpoint targets, and penalizes movement of the strong endpoint. The condition corrections are bounded to 0.035 per coordinate at low and medium and 0.015 at high. Lexical rehearsal uses the recorded codes, continuous features and timing of the generated takes. Fresh native generation with both independent word clocks determines whether the fit transfers to protected speech.

The optimizer completed all 178 updates on 54 acoustic examples and 35 lexical rehearsals. Forty-one acoustic examples had measured generated anchors. Maximum absolute coordinate changes were 0.0265 at low, 0.0175 at medium and 0.0070 at high. CUDA peak reserved memory was 6,538 MiB on GPU 2. The broker verified release before the protected evaluation. Rebuilding the anchor input using the decision's pinned source, capture, plan and word clock manifests reproduced the training input byte for byte. [Fit receipt](/eval/fine-tuning-suite/sophon-voice/receipts/calibrated-order-replay.X9TVKG/fit-1/summary.json) · [Condition bounds](/eval/fine-tuning-suite/sophon-voice/receipts/calibrated-order-replay.X9TVKG/condition-bounds.json) · [Anchor reproduction](/eval/fine-tuning-suite/sophon-voice/receipts/calibrated-order-replay.X9TVKG/reproduce-pinned/evidence.sha256)

The 42 protected recordings replayed exactly and Chromium verified them at original level. All 21 stock and prior WAVs matched the starting archive. On 154 shared acoustic cells, ordered steps fell from 12/21 to 11/21. Low endpoint error rose from 0.2548 to 0.2885 and high endpoint error rose from 0.3062 to 0.3255. There were three additional word checks with edits, on high intimate, medium laugh and high fear. Across 53 shared high-strength word starts, sample-step P95 fell from 0.387 to 0.363 in the original PCM and high-band burst prominence rose from 28.59 to 30.90 dB. The candidate failed ordered strength, word retention and both endpoint checks. [Registered verdict](/eval/fine-tuning-suite/sophon-voice/receipts/calibrated-order-replay.X9TVKG/held/dev-verdict.json) · [Comparison on shared cells](/eval/fine-tuning-suite/sophon-voice/receipts/calibrated-order-replay.X9TVKG/held/ordered-fit-paired-change.json) · [Word-start measurements](/eval/fine-tuning-suite/sophon-voice/receipts/calibrated-order-replay.X9TVKG/held/onset-followup.json) · [Listening report](/eval/fine-tuning-suite/sophon-voice/receipts/calibrated-order-replay.X9TVKG/held/held-presentation/index.html)

Nine fitting directions have one script each, and laughter accounts for 24 of the 41 fitting scripts. All 73 eligible triplets in the graded archive map to the 48 scripts already registered. Among the 30 rejected triplets whose text is outside that registration, 24 cover laugh or speech-laugh, four cover smile and two cover intimate delivery. The next intake needs additional scripts for the sparsest cue directions. Keep the protected native and provider panels outside source selection. [Archived source coverage](/eval/fine-tuning-suite/sophon-voice/receipts/calibrated-order-replay.X9TVKG/source-coverage.json)

### Expand the human cue targets with independently matched neighboring words

The supplemental intake uses the same 59 listener-admitted, same-reader CREMA-D pairs and the saved native reference speech. `measure_crema_affect_endpoints.py --matching-word-neighborhoods` retains the strict exact-line measurements. If a take has a word edit elsewhere, the center word and its neighbors must form an unambiguous contiguous match in both decoded and timed word streams. Each word must have reliable overlapping CTC and Whisper timing in the neutral, directed and native takes. Only voiced interior words contribute pitch, periodicity and relative duration targets.

All 41 strict-exact word measurements stayed identical. The neighborhood screen added 18 observations and raised accepted pairs from 17 to 27 of 59. Anger grew from 17 to 21 measurements, fear from seven to ten, sadness from 11 to 14, and happiness from six to 14. The 59 measurements cover 15 actors and five scripts. These are human strong-endpoint measurements for the fitting cohort. The paired fit reuses the strict fit's original warm start, sealed trainer, and unchanged low and medium conditions. [Expansion decision and checksums](/eval/fine-tuning-suite/sophon-voice/receipts/crema-word-neighborhoods.19sTlS/evidence.sha256)

The expanded fit completed 46 updates with 30 native voiced word targets from 17 prepared examples. The strict fit had 22 targets from 11 prepared examples. The expanded fit used 5,424 MiB peak reserved CUDA memory under a 9,600 MiB broker scope, which was released before qualification. The 28 low and medium vectors were byte-identical. All 42 protected replays were exact and Chromium verified the original-level tracks. The 35 stock, prior, low and medium WAVs were byte-identical to the strict fit's recordings. [Fit receipt](/eval/fine-tuning-suite/sophon-voice/receipts/crema-word-neighborhoods.19sTlS/fit-1/summary.json) · [Condition identity](/eval/fine-tuning-suite/sophon-voice/receipts/crema-word-neighborhoods.19sTlS/conditions-identity.json)

Both word clocks passed with zero added edits. On 160 common acoustic cells, ordering stayed at 10/21, below the required 16/21, and high endpoint error rose from 0.2788 to 0.2800 against the registered limit of 0.2866. The high-strength median absolute pitch movement fell from 0.340 to 0.330 semitones across 39 matched words, with 2.455 semitones in the corresponding reference. On 55 matched high-strength word starts, peak sample-step P95 fell from 0.387 to 0.376 in the original PCM. The step-to-local-amplitude ratio and high-band burst prominence P95 stayed unchanged. The original strict-fit checkpoint remains the endpoint reference. [Registered verdict](/eval/fine-tuning-suite/sophon-voice/receipts/crema-word-neighborhoods.19sTlS/held/dev-verdict.json) · [Shared comparison](/eval/fine-tuning-suite/sophon-voice/receipts/crema-word-neighborhoods.19sTlS/held/ordered-fit-paired-change.json) · [Word-start measurements](/eval/fine-tuning-suite/sophon-voice/receipts/crema-word-neighborhoods.19sTlS/held/onset-followup.json) · [Listening report](/eval/fine-tuning-suite/sophon-voice/receipts/crema-word-neighborhoods.19sTlS/held/held-presentation/index.html)

### Separate faster and slower human timing targets

The graded source audit found that the sole cadence fitting script uses “unhurried, with a natural pause” at nominal 0.5 strength and “quickly but clearly” at nominal 1.0. Those readings request opposite timing directions. Preserve the existing scored panels and their decisions. Use separate faster and slower directions in new supervision. The strict CREMA-D grade archive has 38 directed listener comparisons on eligible fitting actors and two complete ordered anger triples, all on “It's eleven o'clock.” That archive adds reader variation on one script. [Source census](/eval/fine-tuning-suite/sophon-voice/receipts/human-grade-source.NKdp8a/crema-census.json)

`prepare_signed_cadence.py` verifies the four original EARS reader archives and seals 60 original 48 kHz recordings. There are 42 recordings across seven scripts for two fitting readers and 18 recordings across three different scripts for two reserved readers. Every reader has regular, faster and slower recordings for the same text. The seven previous native development scripts, existing ordinary-pacing holdout scripts and canonical provider-comparison texts are excluded. The three-take score keeps its original 65% common-word coverage requirement. All 14 fitting groups missed that full-passage screen. Three of six reserved groups met the coverage and direction checks. The paired training inputs use each independently verified regular-to-faster and regular-to-slower word contrast. On recordings with edits elsewhere, both clocks must verify the word and both neighbors in each recording. The full-passage decisions reproduced exactly. [Original registration and input checksums](/eval/fine-tuning-suite/sophon-voice/receipts/human-grade-source.NKdp8a/staging-evidence.sha256) · [Fitting targets](/eval/fine-tuning-suite/sophon-voice/receipts/human-grade-source.NKdp8a/fit/signed-paired-targets.json) · [Reserved measurements](/eval/fine-tuning-suite/sophon-voice/receipts/human-grade-source.NKdp8a/held/signed-paired-targets.json)

The target fit used 585 verified directional word contrasts. Four script-disjoint fitting folds selected separate direction medians over both the no-change baseline and the word-context model. The direction medians are −0.1025 and +0.1705 in log-duration units for faster and slower speech, corresponding to approximately 10% shorter and 19% longer words. On reserved readers and scripts, script-balanced absolute log-duration error went from 0.252 to 0.167 on slower CTC and from 0.332 to 0.236 on slower Whisper. Faster CTC moved from 0.220 to 0.195 and faster Whisper from 0.400 to 0.331. This measures the timing targets on human audio. Native synthesis requires a fitted controller and an independent generated-speech comparison. [Frozen target fit](/eval/fine-tuning-suite/sophon-voice/receipts/human-grade-source.NKdp8a/paired-fit-model.json) · [Held timing score](/eval/fine-tuning-suite/sophon-voice/receipts/human-grade-source.NKdp8a/held-paired-cadence-score.json)

The pinned original Talker rendered the seven fitting scripts under a 9,600 MiB scope on GPU 2. All seven scheduled replays matched their original PCM byte for byte. Both recognizers processed every output. `fit_signed_cadence_targets.py bind-native` joined 325 of 376 distinct script-word-direction observations to independently supported native intervals across all seven scripts. Each target retains the original waveform and latent digests, native word support, paired human take IDs, and separate CTC and Whisper duration ratios. Reserved scripts and readers stayed outside that binding. The broker verified release after capture. [Native replay and checksums](/eval/fine-tuning-suite/sophon-voice/receipts/human-grade-source.NKdp8a/native/capture-evidence.sha256) · [Native training targets](/eval/fine-tuning-suite/sophon-voice/receipts/human-grade-source.NKdp8a/native/native-timing-targets.json)

### Fit signed cadence in the original advance head

`fit_signed_native_advance.py` binds each matched word to the portion of the verified native frame clock that overlaps its recorded word interval. Fit changes in expected token advance to the two-clock human duration ratio, with a distribution-preservation loss and a separate penalty on changes outside supported words. The existing terminal lookahead fades corrections as the last token approaches. Native fitting used 155 faster and 160 slower word targets with measurable progress across seven scripts. It compared an offset and a hidden-state-dependent predictor on each held fitting script and selected an offset for both directions. The fitting objective fell from 0.0924 to 0.0833 for faster and from 0.1178 to 0.0978 for slower. This score uses the archived native trajectories. The peak reserved CUDA memory in the fit was 1,420 MiB on GPU 2. [Fit and sealed weights](/eval/fine-tuning-suite/sophon-voice/receipts/signed-cadence-native-fit.95sDis/fit/summary.json)

Freeze the advance weights and render all ten source-disjoint scripts with stock, zero and three strengths for each requested direction. This isolated advance-head test uses the original default voice and separate native terminal phase restoration. It leaves qualification of the public punctuation component and combined runtime to the established independent tests. All 80 renders replayed exactly. All ten zero-control files matched stock PCM byte for byte. Across the 60 nonzero settings, 37 emitted the stock waveform and native cursor sequence exactly, and 47 retained the stock PCM duration. Two of the larger changes extended the original audio, including an attempted fast reading. This measures response during free generation after the fitting-only proxy improved. [Original render receipts](/eval/fine-tuning-suite/sophon-voice/receipts/signed-cadence-native-fit.95sDis/render-evidence.sha256) · [Native cursor response](/eval/fine-tuning-suite/sophon-voice/receipts/signed-cadence-native-fit.95sDis/cursor-response.json)

Both word clocks supported every same-word ordering comparison at the registered coverage requirement. Median relative duration and pause movement tied stock at all strengths and directions, so 0 of 120 registered steps ordered strictly. Word checks worsened on three CTC comparisons and one Whisper comparison out of 60 per clock. None of the 59 supported post-word comparisons added more than one active second. Among the 159 words supported at fast 1.5×, 18 shortened by more than 10 ms on CTC and 20 lengthened. Whisper counted 27 shorter and 28 longer. The lower fitting loss at the advance head did not transfer to control of spoken timing. Train the next candidate against independently measured duration in fresh fitting speech and reserve the frozen panels for qualification. [Paired score](/eval/fine-tuning-suite/sophon-voice/receipts/signed-cadence-native-fit.95sDis/cadence-score.json) · [Individual word response](/eval/fine-tuning-suite/sophon-voice/receipts/signed-cadence-native-fit.95sDis/word-response.json) · [Original-level listening report](/eval/fine-tuning-suite/sophon-voice/receipts/signed-cadence-native-fit.95sDis/presentation/index.html)

### Calibrate signed timing on the native decoder clock

The native advance-head fit ordered 0/120 measured steps in free generation. The next calibration uses the time axis before HiFT. The original saved Talker frames and E2 packet schedule supply the mel sequence. The causal speech mask predicts which available frames can change duration. The renderer maps them to compressed or expanded mel intervals and keeps the original HiFT overlap length in output-time frames when shortening. HiFT emits one continuous PCM stream, preserving the original gain. The transition-protected arm also uses the pinned voicing classifier to avoid interpolating between mel frames on opposite sides of a detected voicing boundary.

Both paths use the same seven fitting scripts and ten decoder ratios, with stock and zero-strength references. The schedule selector compares the same independently supported native words across all five settings in each direction. It tests all ten ordered three-strength combinations per direction, measures new word edits and post-word activity, and compares recognized duration ratios to the graded human targets. The selection requires at least 75% strictly ordered steps, zero added word checks and zero added excessive tails with sufficient support. Both directions must qualify before opening the reserved panel.

On the first grid, all 84 takes were produced with exact scheduled replay, including the seven byte-identical zero controls. Each script had 11 distinct output durations across stock and ten nonzero settings. Median total PCM duration changed by −460 to −2,260 ms over the five faster ratios and by +600 to +3,000 ms over the five slower ratios. The leading faster schedule ordered 39/42 recognized steps with four added word checks. The leading slower schedule ordered 28/42 steps with six added word checks. Other schedules reached 40/42 faster and 39/42 slower while adding more word checks. All 70 nonzero renders had measured final-word support and zero added excessive tails. Neither direction passed the complete fitting gate. [Fitting decision](/eval/fine-tuning-suite/sophon-voice/receipts/emitted-signed-cadence.hKPwfl/calibration.json) · [Original-level listening report](/eval/fine-tuning-suite/sophon-voice/receipts/emitted-signed-cadence.hKPwfl/presentation/index.html)

The transition-protected grid also produced 84 exact replays and seven byte-identical zero controls. Its leading faster schedule ordered 38/42 recognized steps and added two word-check regressions. The leading slower schedule ordered 32/42 and added four. All 70 matched nonzero controls retained the exact duration of their counterparts in the first grid. At those matched durations, CTC word edits improved in six clips and worsened in seven. Whisper improved in 11 and worsened in five. Across 2,561 shared word starts, the high-band burst prominence P95 rose from 25.01 to 27.88 dB and the PCM sample-step ratio P95 rose from 2.17 to 2.29. There were no added excessive tails in 69 supported comparisons. The duration actuator now makes measurable graded changes, and both schedules still fail word retention. Keep the reserved panel closed while fitting a smoother transition response on the existing training scripts. [Transition-protected fitting decision](/eval/fine-tuning-suite/sophon-voice/receipts/emitted-cadence-boundaries.uCew6R/calibration.json) · [Matched onset audit](/eval/fine-tuning-suite/sophon-voice/receipts/emitted-cadence-boundaries.uCew6R/matched-onset-comparison.json) · [Original-level listening report](/eval/fine-tuning-suite/sophon-voice/receipts/emitted-cadence-boundaries.uCew6R/presentation/index.html)

The 60 ms causal recovery taper kept voicing transitions at stock speed and restored timing changes over three E2 mel frames. The grid rendered all 84 fitting takes and reproduced seven exact zero controls. The leading faster and slower schedules ordered 32/42 and 30/42 steps with three and six additional word checks. Both leading schedules had zero added excessive tails across 42 supported measurements. At the same grid ratios, the new runs have different output durations. On 2,517 shared word starts the high-band burst prominence P95 fell from 27.96 to 23.80 dB and the sample step ratio P95 fell from 2.31 to 2.11 relative to abrupt voicing boundaries. Neither schedule advanced. [Fit decision](/eval/fine-tuning-suite/sophon-voice/receipts/continuous-emitted-cadence-3.o4OO4p/calibration.json) · [Onset comparison](/eval/fine-tuning-suite/sophon-voice/receipts/continuous-emitted-cadence-3.o4OO4p/matched-onset-comparison.json)

### Locate the periodic thumps heard during laughter and breaths

The operator rated 20 clips blind through the workstation speaker at the unchanged system volume and original PCM gain. Several clips with recognizable laughter also had reported glitches, thumps, or repeated sounds after speech. One implicit take had 4.96 s of active sound after both word clocks ended and an additional 250 ms elapsed. Several tails had low-frequency peaks about 320 ms apart in the original PCM. Preserve isolated closing laughs, including the three after-sock arms that the listener rated positively and both word clocks recognized without edits. The listener's approximate rate estimates are kept with the original descriptions. [Playback and tone audit](/eval/fine-tuning-suite/sophon-voice/receipts/live-laughter-check.YAqubZ/operator-listening/original-tail-band-events.json)

All 20 original E2 mel sequences were observed on byte-exact scheduled replays, then passed unchanged through one invocation of the original HiFT. The long implicit tail had a 19.0 dB peak-to-trough 320 ms component in the 25–110 Hz PCM envelope under both HiFT schedules. The same interval had a 21.28 dB component in the low E2 mel channels. For six clips, the original Talker and adapter frames, E2 noise table and acoustic history limit were held fixed while E2 packet lengths changed to 8, 16 and 32 frames. On the long implicit tail the 640 ms low-mel component grew from 6.30 to 16.60 dB when packets grew from 16 to 32 frames. On the final closing laugh the 320 ms component fell from 11.53 to 1.58 dB when packets shrank from 16 to 8 frames. This implicates E2 packet generation. Selection of a streaming correction still requires independent word, cue and latency checks. The first variable-width probe reused a CUDA graph built for 16 frames and failed at 8 frames. The retry used separate graph pools and completed all 18 renders. [Identical-mel HiFT comparison](/eval/fine-tuning-suite/sophon-voice/receipts/laughter-packet-isolation.upC3DC/pulse-comparison.json) · [E2 packet-width comparison](/eval/fine-tuning-suite/sophon-voice/receipts/laughter-packet-isolation.upC3DC/packet-width-comparison.json)

### Evaluate preview context while preserving the E2 output clock

The 80 ms and 160 ms candidates condition the E2 sampler on extra right-side frames during all denoising steps. Each block keeps only its original 16 emitted frames and their corresponding cache entries. The next block regenerates its preview frames from the same absolute noise positions. The original HiFT phase and overlap schedule produces the audio. The comparison includes a bitwise original zero and an eager zero-right-context control.

Ten fresh development scripts supplied two cases per cue class for opening, on-word and closing laughter, an inhale, and plain speech. Ten additional scripts are held separately. The full-band and low-band grids each have 50 verified original-level WAVs, ten byte-identical zero checks, and 40 distinct arms measured by both independent word clocks. Only three cue windows had both clocks and enough duration to compare energy. Two of those windows covered at least two packets and supported the pulse measure. The policy required four such windows before a candidate could advance.

| Context arm | Median cue pulse change, dB | Loudness regressions, out of 3 measurable cues | Additional word checks with edits | Lost supported words | Full-clip pulse regressions |
| --- | ---: | ---: | ---: | ---: | ---: |
| 80 ms, full band | −5.93 | 2 | 1 | 2 | 1 |
| 160 ms, full band | −6.66 | 2 | 0 | 1 | 2 |
| 80 ms, low bands | −5.61 | 0 | 1 | 2 | 1 |
| 160 ms, low bands | −7.79 | 0 | 1 | 3 | 2 |

Restricting the preview residual to the low bands preserved measured cue energy within the guard. For the 160 ms arm the paired closing-laugh and inhale loudness changes were −0.23 and +0.89 dB in the 400–4,000 Hz band. The extra word-check regression came from the same in-word-laugh script in both low-band arms. The next fit needs broader independently bounded cues, with word anchors preserved during residual training. Keep the held scripts outside selection and measure physical streaming and blind listening after the fitting gates pass. [Full-band report](/eval/fine-tuning-suite/sophon-voice/receipts/e2-causal-lookahead.iTxNt5/presentation/index.html) · [Low-band report](/eval/fine-tuning-suite/sophon-voice/receipts/e2-lookahead-low-band.C0dPMf/presentation/index.html)

### Distill packet correction with word anchors

The registered development corpus captured 40 fresh native Talker scripts across five cue classes. All 40 original WAVs replayed exactly and both independent recognizers scored them. Thirty scripts were eligible for optimization and ten were set aside for calibration. An independent ten-script held set stayed outside both. Each stock mel sequence was paired with the 160 ms preview mel target at the same frame clock. The optimizer used 536 teacher frames in 11 of the 30 fitting scripts, covering opening, on-word and closing laughter and inhalation. The frame policy penalized changes near either independent clock's word boundaries. Both bounded causal models completed 140 updates.

The calibration replay retained upper mel channels exactly and used the original HiFT schedule. The original and zero strength matched on all ten scripts. Four candidate settings plus both controls produced 60 original-level WAVs, which were all decoded and hash-checked in Chromium. The CPU FP32 head passed both packet and full-sequence checks for all 40 nonzero candidate replays. Earlier GPU comparisons of the small head differed by about 0.00011 mel units across input geometries. Using the CPU training arithmetic preserved the same numerical equivalence guard and the same GPU vocoder.

All tested settings passed the four-window coverage requirement and had zero cue loudness or full-clip modulation regressions. The balanced model at full strength reduced median cue modulation by 2.64 dB with two added word checks and three lost supported spans. The guarded full-strength arm reduced modulation by 2.13 dB and added one word-check regression and one lost span. Word-clock changes appeared in three scripts, and changes in the PCM occurred inside the corresponding original timed word windows. These candidates kept the cue-level gain and missed lexical qualification. [Calibration report](/eval/fine-tuning-suite/sophon-voice/receipts/e2-packet-anchored-fit.tYjvcu/calibration/presentation/index.html) · [Local word-change audit](/eval/fine-tuning-suite/sophon-voice/receipts/e2-packet-anchored-fit.tYjvcu/calibration/lexical-attribution.json)

The source diagnostic replayed the same four variants with the exact stock HiFT pitch and excitation windows. On calibration, the guarded full-strength residual passed the registered checks. Median modulation fell 1.40 dB across four usable cue windows. All five bounded cue levels passed the energy guard. The independent clocks added zero word checks with edits and lost zero supported spans. Over the original timed “card” window, stock-relative signal-to-error ratio rose from −3.08 to 21.95 dB when excitation was kept fixed for that arm. The correction head alone took 0.17 ms at P95 over 158 resident CPU mel packets for the guarded model, measured from resident input tensor to resident output tensor. This measurement omits all acoustic rendering and device transfers. [Fixed-excitation calibration report](/eval/fine-tuning-suite/sophon-voice/receipts/e2-packet-anchored-fit.tYjvcu/frozen-excitation/presentation/index.html) · [PCM word-window comparison](/eval/fine-tuning-suite/sophon-voice/receipts/e2-packet-anchored-fit.tYjvcu/frozen-excitation/phase-word-windows.json) · [CPU head timing](/eval/fine-tuning-suite/sophon-voice/receipts/e2-packet-anchored-fit.tYjvcu/cpu-head-performance.json)

The held capture opened only after the calibration decision pinned the guarded 100% model and the exact original excitation path. All ten held captures replayed exactly, the ten zero controls matched stock, and Chromium verified all 30 original-level tracks. Only three held cues covered two full packet periods. The candidate reduced the median pulse by 0.02 dB, below the 1.00 dB requirement. The closing laugh with the strongest baseline modulation improved by 1.95 dB. Both speech-laughter clips changed by less than 0.12 dB. One held CTC check worsened on “relay” and lost its jointly timed span. Whisper retained the stock transcription. All four measurable cue loudness checks passed. The held outcome requires broader waveform-level training with preserved excitation and lexical margins before another held comparison. [Held report](/eval/fine-tuning-suite/sophon-voice/receipts/e2-packet-anchored-fit.tYjvcu/held/presentation/index.html)

### Supervise the rendered waveform and compare a decoder-side edge blend

Capture 45 new development scripts and keep 15 additional scripts sealed. The PCM fit used 30 new optimization scripts and 30 archived fitting scripts, with 15 new calibration scripts outside training. The original Talker output and HiFT excitation remained fixed. The waveform loss penalized the low-band packet-rate component in independently bounded cue windows, changes to the cue energy, and sample error in protected word regions. The optimizer completed 120 updates. Twenty-five of the 60 fitting scripts supplied pulse supervision across opening, in-word and closing laughter and inhalation. The other 35 supplied waveform preservation examples. Neither prior held speech nor the new calibration speech entered optimizer updates.

On the same 15 calibration scripts, a decoder-side comparison blended an additional 160 ms of E2 context around only the interior packet edges. The taper was active within four frames on either side, with the utterance boundaries and middle of each packet preserved. Both variants used the original pitch and excitation. On the six supported cues the low-band edge blend reduced median modulation by 3.15 dB and the full-band blend by 2.54 dB. Each added one CTC edit and increased the full-clip pulse on one script. Full-band blending also exceeded the cue loudness guard once and lost one supported word span. The two waveform-trained strengths reduced median modulation by 2.11 and 4.18 dB, with zero added word checks, zero lost spans and zero acoustic guard regressions on this calibration set. The 50% waveform setting was locked by the predeclared rule to choose the lowest passing strength. [Waveform calibration report](/eval/fine-tuning-suite/sophon-voice/receipts/e2-packet-waveform-fit.97MxXv/calibration/presentation/index.html) · [Decoder-only report](/eval/fine-tuning-suite/sophon-voice/receipts/e2-packet-waveform-fit.97MxXv/decoder-edges/presentation/index.html) · [Paired waveform figure](/eval/fine-tuning-suite/sophon-voice/receipts/e2-packet-waveform-fit.97MxXv/packet-context-comparison.png)

On the 15 sealed held scripts, the locked waveform model reduced median modulation by 1.71 dB across six scorable cue windows. The six cue-loudness checks and all full-clip pulse guards passed. Neither independent recognizer added any word edit. One article retained the same transcription on both clocks and lost a supported interval. The CTC start moved 20 ms later while Whisper's interval and the CTC end stayed fixed, reducing their overlap from 40 ms to 20 ms. The registered minimum is 40 ms. This remains a failed timing-support decision. Chromium verified all 45 original-level tracks. Test native E2 consistency across staggered packet origins to pursue the mechanism in the decoder. Keep the waveform residual as a measured comparator. [Held report](/eval/fine-tuning-suite/sophon-voice/receipts/e2-packet-waveform-fit.97MxXv/held/presentation/index.html) · [Lost word anchor audit](/eval/fine-tuning-suite/sophon-voice/receipts/e2-packet-waveform-fit.97MxXv/held/lost-anchor-audit.json)

### Fit native E2 to be consistent across packet origins

On 30 optimization scripts, shift the E2 packet origin by eight frames and hold the original Talker features, the 192-frame history limit, denoising schedule and absolute noise IDs fixed. Fourteen of 15 independently bounded cue windows carried at least 3 dB of low-mel periodic modulation at both origins. In those 14 windows the median phase displacement was 140 ms for a 160 ms schedule change. This is an E2 feature measurement before the waveform decoder. [Paired packet-origin trace](/eval/fine-tuning-suite/sophon-voice/receipts/e2-native-origin-fit.WYsfdp/origin-phase.png) · [Phase audit](/eval/fine-tuning-suite/sophon-voice/receipts/e2-native-origin-fit.WYsfdp/origin-phase-audit.json)

Fit an eight-row weight and bias change in E2's existing velocity projection. Frames near one schedule's edge take their teacher from the same absolute frame inside the other schedule. Preserve independently aligned word edges and keep unmodified frames in the loss. The 1,378 supervised velocity rows reduced their fitted mean absolute error from 0.494 to 0.343. Replay folded weights through the stock E2 packet schedule and original HiFT excitation. The zero arm reproduced all original calibration PCM exactly. Selecting 50% strength on 15 calibration scripts reduced the median pulse by 1.32 dB over six supported cue windows with zero added word errors and zero lost spans. On those same calibration scripts, rerunning the two origins through the folded projection reduced the median low-eight-mel difference from 1.028 to 0.901 over four supported two-packet cue windows. The native linear layer and the frame schedule are unchanged in shape. [Calibration report](/eval/fine-tuning-suite/sophon-voice/receipts/e2-native-origin-fit.WYsfdp/calibration/presentation/index.html) · [Paired mechanism check](/eval/fine-tuning-suite/sophon-voice/receipts/e2-native-origin-fit.WYsfdp/mechanism-check/paired-origin-score.json)

On 15 newly registered held scripts the locked projection reduced the median pulse by 1.20 dB across eight supported cue windows. All cue-energy and full-clip modulation checks passed. The content check missed with two added recognition errors and one lost independently supported span. CTC merged the beginning of “the lost,” and Whisper used “labelling” for “labeling.” The report preserves both counted misses. Browser verification checked all 45 original-level held tracks. Train the decoder projection with a rendered lexical guard and the original excitation before another independent held comparison. [Held report and PCM](/eval/fine-tuning-suite/sophon-voice/receipts/e2-native-origin-fit.WYsfdp/held/presentation/index.html) · [Held word audit](/eval/fine-tuning-suite/sophon-voice/receipts/e2-native-origin-fit.WYsfdp/held/lexical-attribution.json)

### Train the native projection with a rendered word guard

Warm-start the native projection at the previously passing 50% calibration setting. Use the two existing optimization partitions of 30 scripts each. Keep the 15 calibration scripts outside the optimizer and seal 20 new held scripts. The native two-step E2 path uses its actual updated left context and stops the backward graph at each committed packet. During training, subtract the zero-weight eager E2 output and add the exact scheduled stock mel before rendering. The mean eager-to-scheduled stock difference across fitting takes was 0.0195 mel units. Original HiFT excitation fixes the waveform source for all arms.

The objective measures the 320 ms component on rendered PCM, protects cue energy, and penalizes the largest changes within up to three independently aligned word intervals on each update. Each interval includes the margins from both word clocks. Twenty-five scripts supplied pulse targets across four cue classes, and 35 supplied preservation examples. The GPU fit completed 100 updates with a peak PyTorch reservation of 8,064 MiB. Calibration folds the update into the native velocity projection and replays the original packet schedule. [Frozen policy and fitting evidence](/eval/fine-tuning-suite/sophon-voice/receipts/e2-native-rendered-guard.TAG6Wp/fit/fit.json) · [Training and word-anchor inventory](/eval/fine-tuning-suite/sophon-voice/receipts/e2-native-rendered-guard.TAG6Wp/fit/anchor-audit.json)

On 15 calibration scripts with stock excitation, the half- and full-strength updates reduced median pulse modulation by 0.95 and 1.80 dB across six supported cue windows. Both preserved the registered word and cue measures. The full update was the only one to clear the 1 dB minimum. On 20 newly registered held scripts, the locked update reduced the median pulse by 1.92 dB across eight supported cue windows. It passed the full-clip modulation and cue loudness checks. Both recognizers got words wrong in stock on some scripts. The update added one Whisper regression on the “fan grille” phrase and lost the CTC support for “sign” on a separate script. Both misses remain in the held decision. [Calibration and original PCM](/eval/fine-tuning-suite/sophon-voice/receipts/e2-native-rendered-guard.TAG6Wp/calibration/presentation/index.html) · [Held results and original PCM](/eval/fine-tuning-suite/sophon-voice/receipts/e2-native-rendered-guard.TAG6Wp/held/presentation/index.html) · [Held word timing audit](/eval/fine-tuning-suite/sophon-voice/receipts/e2-native-rendered-guard.TAG6Wp/held/lost-anchor-audit.json)

With the same locked E2 weights and the normal HiFT source, pulse modulation fell by 1.62 dB across the same six calibration cue windows. CTC emitted a weak extra “e” at 3.80 s during a closing laugh whose last spoken word ended at 3.22 s. Whisper retained the original transcription. Stock and the fixed-excitation update gave CTC the expected transcript on that take. The native source route missed the registered lexical gate. Chromium verified the original-level PCM for all 60 calibration, 60 held and 45 native-source tracks. [Native-source comparison](/eval/fine-tuning-suite/sophon-voice/receipts/e2-native-rendered-guard.TAG6Wp/candidate-excitation/presentation/index.html) · [Source-route word audit](/eval/fine-tuning-suite/sophon-voice/receipts/e2-native-rendered-guard.TAG6Wp/candidate-excitation/lexical-attribution.json)

The packet-origin trace supports targeting E2's boundary behavior. It cannot distinguish the effects of conditioning context and the acoustic state handed across packet boundaries. Trace those state differences at the same absolute frames before choosing another update. Evaluate any learned candidate through its own HiFT pitch and excitation, keep the original PCM clock, and protect both spoken regions and the silence or cue immediately after speech. Reserve new scripts for held checks and preserve the current decisions as comparators.

### Separate context in the current E2 packet from inherited state

Freeze 15 calibration utterances, 16-frame commits, absolute noise and the native HiFT schedule. Give the current packet eight real preview frames under three conditions. The current-context branch uses the unmodified prior packets. The carried-state branch inherits prior packets generated with preview and uses the original current input length. The combined branch uses both. Discard preview frames from committed waveform features and state. Use the paired eager mel difference on top of the exact scheduled stock mel, then let HiFT generate each branch's own pitch and excitation.

Across six supported cue windows, the median 320 ms pulse fell 5.05 dB with current context, 0.19 dB with carried state and 4.68 dB with both. The strongest change occurred before HiFT at the right edge of the current packet. For the current-context arm the median absolute low-band mel difference was 1.075 in the last four frames and 0.103 in the first four. In the carried-state arm it was 0.115 and 0.273 respectively. The corresponding pre-HiFT pulse coefficient fell by 1.06 mel units with current context and changed by less than 0.01 with carried state. This supports a correction focused on how E2 handles the end of the current packet.

Current context and the combined option missed six cue-loudness checks each. Two inhales and one closing laugh were about 8.5–9.2 dB quieter with current context. That branch also added one word-check regression and lost two supported spans. The carried-state branch preserved loudness and missed the pulse improvement floor, added two word-check regressions and lost three spans. The combined arm preserved edit counts and lost one supported span. All 15 zero controls matched stock and Chromium verified all 75 original-level tracks. Use end-of-packet context as a training comparison while preserving the cue envelope and using the candidate's own excitation. [Acoustic and word checks](/eval/fine-tuning-suite/sophon-voice/receipts/e2-boundary-state.4JfcVL/presentation/index.html) · [Measured packet and cue effects](/eval/fine-tuning-suite/sophon-voice/receipts/e2-boundary-state.4JfcVL/packet-context-effects.png)

### Train through the native HiFT source

The normal HiFT source recovers pitch and phase from the candidate mel. Backpropagate through the original predictor, source and waveform modules while carrying the actual absolute phase across windows by value. Prepare the FP64 pitch predictor before the first replay so its weights remain usable for gradients. The preflight produced bit-exact PCM on four archived optimizer takes, with finite nonzero gradients through the source on all four. Peak PyTorch reservation was 5,204 MiB. [Preflight receipt](/eval/fine-tuning-suite/sophon-voice/receipts/e2-boundary-state.4JfcVL/source-preflight-r1/context/preflight.json)

Warm-start from the full-strength waveform projection admitted on fixed-excitation calibration. Register 100 updates at 4×10⁻⁵ and increase the existing cue-energy and envelope weights from 0.4 and 0.25 to 0.7 and 0.45. Check exact own-source zeros for every optimization waveform and preserve the whole-word guard. Evaluate both original strengths with normal source generation and the same independent clocks and acoustic gates. Freeze 20 additional scripts before calibration and use only the native-source setting selected there. [Training policy](/eval/fine-tuning-suite/sophon-voice/receipts/e2-native-source-fit.LvWdFy/wave-policy.json) · [Independent script exclusions](/eval/fine-tuning-suite/sophon-voice/receipts/e2-native-source-fit.LvWdFy/held/script-exclusion.json)

All 60 optimizer waveforms passed the exact control and the fit completed 100 updates at a peak reservation of 8,198 MiB. At 50% strength the median cue pulse fell 0.74 dB, below the frozen 1 dB requirement. At full strength it fell 1.61 dB across six supported cues. Both strengths kept the original word edit counts and passed the cue-level and full-clip guards. Full strength retained 157 of 158 jointly supported stock word intervals. On “the,” CTC moved its start from 1.72 to 1.74 seconds and kept its end at 1.80 seconds. Whisper kept its original 1.62–1.76 interval. The two clocks' overlap shrank from 40 to 20 ms and missed the registered minimum. The median overlap change across the measurable original words was zero. The earlier native-source replay had one extra recognized vowel and retained all 158 intervals. Keep the held split sealed. Chromium verified all 60 original-level WAVs. [Fit receipt](/eval/fine-tuning-suite/sophon-voice/receipts/e2-native-source-fit.LvWdFy/fit/fit.json) · [Calibration comparisons](/eval/fine-tuning-suite/sophon-voice/receipts/e2-native-source-fit.LvWdFy/calibration/presentation/index.html) · [Paired word margins](/eval/fine-tuning-suite/sophon-voice/receipts/e2-native-source-fit.LvWdFy/calibration/paired-word-margins.json)

### Protect word onset envelopes through the native source

Repeat the native-source fit with the same weights at initialization, 60 optimizer recordings, update order and 100-step schedule. Add a phase-insensitive onset envelope loss with weight 0.8. Use magnitude over four bands between 80 Hz and 8 kHz, measured in 20 ms windows every 5 ms. Compare the log band levels and their changes over time near every independently timed word onset. The protected interval begins 25 ms before the earlier clock and ends 55 ms after the later one. The cue and whole-word losses remain active. Verify that the guard responds to a 20 ms delayed onset and gives zero loss to a polarity reversal. Keep both strengths and the pulse, cue level and word timing gates fixed. The previously sealed 20-script panel stays behind the calibration gate. [Locked fit policy](/eval/fine-tuning-suite/sophon-voice/receipts/e2-native-onset-fit.tk7ndv/wave-policy.json) · [Frozen script inventory](/eval/fine-tuning-suite/sophon-voice/receipts/e2-native-onset-fit.tk7ndv/held/script-exclusion.json)

All 60 training replays remained exact and provided 24,345 protected spectral frames. The optimizer completed 100 updates. Full strength reduced the median 320 ms modulation by 1.60 dB across six supported calibration cues and passed the cue-level and independent word-edit checks. The same short article lost timing support from a 20 ms CTC onset shift. Half strength reduced the median pulse by 0.74 dB, added a word-edit regression and lost one independently timed word. Both arms missed their gates, and the held panel remained sealed. Chromium verified all 60 original-level calibration tracks. [Fit receipt](/eval/fine-tuning-suite/sophon-voice/receipts/e2-native-onset-fit.tk7ndv/fit/fit.json) · [Calibration report](/eval/fine-tuning-suite/sophon-voice/receipts/e2-native-onset-fit.tk7ndv/calibration/presentation/index.html) · [Timing audit](/eval/fine-tuning-suite/sophon-voice/receipts/e2-native-onset-fit.tk7ndv/calibration/lost-anchor-audit.json)

The listener selected B as having less thump on the blinded compost-bin closing laugh after one replay and still heard the residual. B was the full-strength update. The 320 ms component dropped from 10.86 to 9.15 dB, cue level rose 0.30 dB, and the component's fitted phase moved by 4.34 ms. Across all six supported cues the median absolute phase movement was 4.89 ms. The thump stayed close to the same packet phase. Give the next decoder correction explicit relative packet position so it can target the trailing edge while preserving speech and the rest of the cue. Keep the remaining pulse in all review comparisons. [Original-level listening packet](/eval/fine-tuning-suite/sophon-voice/receipts/e2-native-onset-fit.tk7ndv/calibration/diagnostic-listening/index.html) · [Waveform envelope](/eval/fine-tuning-suite/sophon-voice/receipts/e2-native-onset-fit.tk7ndv/calibration/compost-bin-pulse.png) · [All six phase measurements](/eval/fine-tuning-suite/sophon-voice/receipts/e2-native-onset-fit.tk7ndv/calibration/residual-grid.json)

### Learn a correction specific to the trailing packet edge

Retain the shared low-band E2 projection and train a separate low-band term with a smooth rise over the last six frames of each full 16-frame E2 query. Short queries use the shared correction. The native replay verifies that the pinned prompt is longer than a full query so the trailing-edge term only runs on the intended query geometry. The new term starts at zero and uses the same original-schedule waveform loss and onset guard as the previous fit. No future audio frames enter the computation. Replay the exact native packet graph and the candidate's own HiFT source at both registered strengths before running the held panel. [Pinned policy](/eval/fine-tuning-suite/sophon-voice/receipts/e2-position-fit.d1K0uK/wave-policy.json)

The optimizer panel has 593 independently supported word starts across all 16 packet positions. There are 222 starts in the final six frames, including 32 with at most 60 ms of agreement between the clocks. The two recognizers and the pulse, level and timing thresholds remain the same. [Optimizer anchor coverage](/eval/fine-tuning-suite/sophon-voice/receipts/e2-position-fit.d1K0uK/anchor-position-coverage.json)

The first run reached 100 updates and released its GPU. The pulse logger overwrote the name used by the checkpoint writer and the process exited before saving weights. The retry uses the same frozen inputs, initialization and policy. The original failure and lease receipt remain available. [First attempt log](/eval/fine-tuning-suite/sophon-voice/receipts/e2-position-fit.d1K0uK/first-attempt/fit.log)

The retry saved both learned projections after 100 updates and released its scope. Both strengths passed the 15-script calibration through candidate-produced HiFT. The median pulse fell 1.10 dB at half strength and 1.96 dB at full strength across six supported cues. Both arms retained all 158 jointly supported original word intervals, added zero word-check regressions and met all eight cue-level checks. The predeclared rule picked half strength for the independent panel. Chromium verified the 60 calibration control and candidate tracks at the original PCM level. [Fit receipt](/eval/fine-tuning-suite/sophon-voice/receipts/e2-position-fit.d1K0uK/fit/fit.json) · [Calibration report](/eval/fine-tuning-suite/sophon-voice/receipts/e2-position-fit.d1K0uK/calibration/presentation/index.html)

Re-render the full-strength fit with its trailing-edge tensors zeroed, preserving the shared weights and graph arithmetic. Across six calibration cues, the paired median contribution of the trailing-edge term was 0.23 dB of additional suppression. It improved four cues and increased the pulse in two. On the compost-bin line, the stock, shared-only and full pulse measurements were 10.86, 9.39 and 8.44 dB. The previous onset-guarded fit measured 9.15 dB. [Paired ablation](/eval/fine-tuning-suite/sophon-voice/receipts/e2-position-fit.d1K0uK/edge-ablation/calibration/paired-edge-decision.json) · [Compare the earlier and current full-strength audio](/eval/fine-tuning-suite/sophon-voice/receipts/e2-position-fit.d1K0uK/calibration/diagnostic-listening/index.html)

On 20 independent scripts the locked half-strength fit preserved the word and cue checks. Median reduction was 0.74 dB across ten scorable laugh windows, below the 1 dB requirement. Those windows covered four closing laughs, four laughs on words and two opening laughs. The shorter inhalation intervals supplied no two-period score. Chromium verified all 60 original-level tracks. [Independent half-strength comparison](/eval/fine-tuning-suite/sophon-voice/receipts/e2-position-fit.d1K0uK/held/presentation/index.html)

### Expand the development cue panel

Register 40 distinct utterances covering opening laughter, laughter on words, closing laughter, inhalation and plain speech. Preserve six optimization and two calibration scripts per category. The native default-voice capture reproduced all 40 original WAVs sample for sample. Archive their exact stock and 160 ms preview mel pairs with both word clocks. The 30 fitting recordings supplied 353 independently timed words and 11 cue windows with two complete packets and at least 3 dB of stock modulation. The ten calibration recordings contained 118 timed words and four such cue windows. They remain outside fitting, along with the original 20 held scripts. [Verified training data](/eval/fine-tuning-suite/sophon-voice/receipts/e2-expanded-cues.CHJVJu/training-readiness.json) · [Label inventory and exclusions](/eval/fine-tuning-suite/sophon-voice/receipts/e2-expanded-cues.CHJVJu/script-exclusion.json)

### Verify the stronger setting with exact word-clock comparisons

Apply the original full-strength fit to the ten fresh development calibration scripts. The first score marked one word anchor as missing because subtraction of its 0.38 s and 0.42 s endpoints fell below 0.04 in binary floating point. Compare both frozen thresholds using integer timestamps, with the same inclusive 40 ms and 40% requirements. Re-score the original and candidate recordings on all three position-conditioned panels and both earlier calibration panels. The original 20 ms misses and half-strength held pulse miss remain. Full strength passed the new development comparison with a median 1.42 dB reduction across four supported cues, unchanged word-edit counts, no lost word anchors and no cue-level misses. The corrected browser report contains all 30 matched WAVs. [Corrected development transfer report](/eval/fine-tuning-suite/sophon-voice/receipts/e2-position-fit.d1K0uK/development-transfer/presentation-exact-clock/index.html) · [Earlier timing arithmetic audit](/eval/fine-tuning-suite/sophon-voice/receipts/e2-position-fit.d1K0uK/development-transfer/lost-anchor-audit.json)

The exact-clock pass also verified the expanded archive again. It admitted four additional optimizer timing anchors and two development anchors, yielding 357 and 120 respectively. The 11 optimizer and four calibration modulation windows are unchanged. Both archive versions retain their receipts. [Exact-clock training readiness](/eval/fine-tuning-suite/sophon-voice/receipts/e2-expanded-cues.CHJVJu/training-readiness-exact-clock.json)

The fixed full-strength checkpoint opened a separate 20-script held panel after the passing transfer. All original waveforms replayed exactly. Median pulse reduction reached 2.25 dB across four scorable laugh windows, and all six supported cue-level checks passed. Three CTC word checks worsened and three timing anchors were lost. Whisper edit counts held. The anchor misses affect the starts of “Maya” and “Check that,” with unchanged Whisper clocks. These misses reject the checkpoint. Chromium verified all 60 original-level tracks. Use the expanded optimizer data to protect word attacks and preserve the independently measured suppression. [Independent full-strength report](/eval/fine-tuning-suite/sophon-voice/receipts/e2-position-fit.d1K0uK/full-held/presentation/index.html) · [Word and timing audit](/eval/fine-tuning-suite/sophon-voice/receipts/e2-position-fit.d1K0uK/full-held/lost-anchor-audit.json)

### Preserve phonetic features across a broader fitting corpus

Train the same trailing-edge parameterization on 90 recordings across the three fitting archives. Keep the shared initializer, waveform losses, original HiFT excitation and phase-insensitive onset envelope guard. Add cosine loss on layers 8 and 16 of a frozen W2V-BERT encoder, at 20 ms frames around independently timed word starts. Use the exact original PCM as the feature target. CTC and Whisper supply timing and the final checks. The speech encoder is used during training. The first epoch visits all 90 recordings, including 36 pulse-supervised and 54 preservation recordings, with 120 total updates. All original recordings replayed exactly and supplied 9,528 protected embedding frames. [Waveform policy](/eval/fine-tuning-suite/sophon-voice/receipts/e2-content-onset-fit.thj5mG/wave-policy.json) · [Optimizer anchor coverage](/eval/fine-tuning-suite/sophon-voice/receipts/e2-content-onset-fit.thj5mG/fit/anchor-audit.json)

Hold amplitude and sample count fixed and delay one original optimizer utterance by 20 ms. The masked encoder distance rose from approximately zero to 0.334 and produced finite, nonzero PCM gradients through the frozen encoder. Reversing sample polarity left the distance unchanged. The pinned differentiable frontend matched the supplied encoder frontend with a maximum absolute difference of 0.00000072 on that CPU check. Register 30 distinct held scripts across the five cue categories before scoring calibration. The evaluation rejects training transcripts even if their punctuation differs. [Gradient check](/eval/fine-tuning-suite/sophon-voice/receipts/e2-content-onset-fit.thj5mG/content-gradient.json) · [Held script registration](/eval/fine-tuning-suite/sophon-voice/receipts/e2-content-onset-fit.thj5mG/held/script-exclusion.json)

The fit completed 120 updates with a peak reservation of 14,844 MiB. The registered schedule covered all 90 original optimizer recordings in the first epoch, followed by 30 updates. There were 60 pulse-supervised and 60 preservation updates. Full strength reduced median pulse by 2.28 dB across six calibration cues with all word edits, word timing and cue-level checks preserved. Half strength reduced modulation by 1.03 dB and missed one word-edit and one timing check. The original decision selected full strength. Chromium verified all 60 original-level calibration tracks. [Optimizer schedule](/eval/fine-tuning-suite/sophon-voice/receipts/e2-content-onset-fit.thj5mG/optimizer-schedule.json) · [Calibration report](/eval/fine-tuning-suite/sophon-voice/receipts/e2-content-onset-fit.thj5mG/calibration/presentation/index.html)

On 30 independently registered clips, median pulse reduction was 1.31 dB across eight measurable laugh windows. The model preserved all nine assessable cue levels and the full-clip modulation guard. Four CTC and one Whisper word checks worsened, and seven stock timing anchors were lost. The changed recognition includes “reset” losing its initial consonant in CTC and one article substitution per recognizer on different lines. These are recognizer observations. All 90 original-level tracks passed browser verification. The gate remains failed. [Independent held report](/eval/fine-tuning-suite/sophon-voice/receipts/e2-content-onset-fit.thj5mG/held/presentation/index.html) · [Word attribution](/eval/fine-tuning-suite/sophon-voice/receipts/e2-content-onset-fit.thj5mG/held/lexical-attribution.json)

### Isolate the training forward from the scheduled decoder

Reproduce the scheduled candidate byte for byte on the completed 30-script panel. Compare with the anchored eager residual used during fitting, using the same weights, normal HiFT source and original waveform clock. The repeated stock and scheduled audio yielded all 60 original word-clock decisions exactly. Both paths worsened the same five per-script word checks. The anchored path lost six timing anchors and the scheduled path lost seven. Median pulse reductions were 1.47 and 1.31 dB respectively. The scheduled route therefore kept the lexical failure pattern seen in the fitting forward. Chromium verified all 120 diagnostic WAVs. [Paired forward report](/eval/fine-tuning-suite/sophon-voice/receipts/e2-content-onset-fit.thj5mG/schedule-diagnostic/presentation/index.html) · [Word-clock attribution](/eval/fine-tuning-suite/sophon-voice/receipts/e2-content-onset-fit.thj5mG/schedule-diagnostic/schedule-attribution.json)

The median per-script mel difference between candidate forwards was 0.00076. With independent HiFT excitation the median agreement between the two raw waveforms was 2.42 dB SNR. Using the same scheduled candidate excitation for both acoustic paths raised it to 36.15 dB, improving all 30 cases. This isolates the sensitivity of raw PCM differences to HiFT excitation. It leaves the effect of stock versus learned excitation on word recognition to a separate comparison. [Common-excitation diagnostic](/eval/fine-tuning-suite/sophon-voice/receipts/e2-content-onset-fit.thj5mG/source-isolation/source-comparison.json)

### Exchange acoustic features and excitation independently

Cross the original and learned E2 features with the original and learned excitation on the 30 completed held scripts. Run the pinned default-voice Talker and native HiFT on A100 GPU 2. Preserve the absolute sample positions and every emitted span at 24 kHz. Both original PCM conditions and the zero controls reproduce byte for byte. Both recognizers reproduce the 60 original decisions, including their timed word spans. Chromium verifies all 150 original-level WAVs.

| E2 features | HiFT excitation | Median 320 ms cue pulse change across 8 cues | CTC checks with more edits | Whisper checks with more edits | Lost timing anchors |
| --- | --- | ---: | ---: | ---: | ---: |
| Learned | Learned | −1.31 dB | 4 | 1 | 7 |
| Learned | Original | −1.45 dB | 2 | 0 | 1 |
| Original | Learned | +0.01 dB | 4 | 1 | 7 |

Learned excitation alone reproduces the same five word-check regressions. With original excitation retained, all five recover, two different CTC checks regress, and one timing anchor is lost. The learned features retain their pulse reduction. All three arms pass the nine supported cue-level checks and the full-clip pulse guard. The crossed variants are forensic comparisons on the already evaluated recordings. The original held result still fails. [Original-level audio report](/eval/fine-tuning-suite/sophon-voice/receipts/e2-content-onset-fit.thj5mG/recognition-source-isolation/presentation/index.html) · [Exact word-clock attribution](/eval/fine-tuning-suite/sophon-voice/receipts/e2-content-onset-fit.thj5mG/recognition-source-isolation/source-attribution.json)

Keep the stock excitation as a training target on the existing optimizer recordings. Compare each regenerated source window with its recorded reference at the original sample positions. Count only samples actually emitted by that window, including the union of the two word clocks and their existing 60 ms margins. Keep the waveform, cue and speech-encoder losses. The source objective adds no processing to rendering. A sample-clock check reproduces zero error with the original excitation and places finite gradients on exactly the 40 protected samples in its phase inversion probe. [Source-loss clock check](/eval/fine-tuning-suite/sophon-voice/receipts/e2-content-onset-fit.thj5mG/recognition-source-isolation/source-loss-clock-check.json)

The 120-update fit used a source weight of 0.35 and covered 7,716,480 protected samples over all 90 optimizer recordings. On the same 15 calibration scripts, full strength reduced median pulse by 1.53 dB across six usable cues, down from the previous fit's 2.28 dB reduction. Half strength reduced it by 0.54 dB. Both strengths passed all eight cue-level checks. Each added one word-check regression and lost one timing anchor. The 30 independent scripts stayed sealed. Chromium verified all 60 original-level tracks. The workstation audition used the same compost-bin sentence at stock and full strength with unity client gain. Its measured pulse fell from 10.86 to 9.27 dB. [Calibration report](/eval/fine-tuning-suite/sophon-voice/receipts/e2-source-preservation-fit.qNMY4E/calibration/presentation/index.html) · [Matched comparison with the previous fit](/eval/fine-tuning-suite/sophon-voice/receipts/e2-source-preservation-fit.qNMY4E/calibration/paired-source-loss-comparison.json)

Trace the original and both fitted routes on the same 15 scored calibration clips. Verify continuous PCM against each archived waveform before reading its native HiFT pitch and excitation. Compare samples on the unchanged original word clock. Median relative excitation error fell from 1.86 to 1.73 with the source loss, while the median absolute error over voiced protected speech rose from 4.02 to 4.18 Hz. The percentage of protected samples that changed voicing rose from 1.19% to 1.24%. The raw source loss improved waveform agreement slightly and left pitch protection unresolved. [Matched pitch and excitation measurements](/eval/fine-tuning-suite/sophon-voice/receipts/e2-source-preservation-fit.qNMY4E/pitch-diagnostic/context/summary.json)

### Protect pitch around independently timed speech

Replace the source waveform term with a direct pitch and voicing term. Keep the original 90 optimizer recordings and regenerate their exact continuous PCM. Weight each pitch frame by how many protected samples it contributes after overlap trimming. Preserve the stock value in voiced regions and penalize crossings of the native 10 Hz threshold in unvoiced regions. The 120-update fit used a pitch-loss weight of 0.75. Its first update measured a finite gradient through the native projection on 102,720 protected samples. [Gradient receipt](/eval/fine-tuning-suite/sophon-voice/receipts/e2-pitch-preservation-fit.wzZKQI/fit/pitch-gradient.json) · [Fit receipt](/eval/fine-tuning-suite/sophon-voice/receipts/e2-pitch-preservation-fit.wzZKQI/fit/fit.json)

Full strength reduced the median pulse by 1.51 dB across six scorable cues on 15 calibration scripts. It passed the two word checks, timing-anchor retention, all eight cue-level checks and the whole-clip pulse guard. Half strength reduced it by 0.62 dB and lost one anchor. The registered decision selected full strength and opened the previously sealed 30-script panel. Chromium verified all 60 calibration WAVs. [Original-level calibration](/eval/fine-tuning-suite/sophon-voice/receipts/e2-pitch-preservation-fit.wzZKQI/calibration/presentation/index.html)

The fresh 30-script capture was retained when the first replay stopped at a stale calibration path. The same-fit guard caught the mismatch before any candidate audio. Replay against the correct bound fit reduced the median pulse by 1.16 dB across ten measurable cues. All 11 supported cue-level checks and the full-clip pulse guard passed. Three CTC checks and one Whisper check worsened, and five jointly supported word spans were lost. CTC recognized “shop” as “shock” on one clip and merged “empty aquarium” on another. Chromium verified all 90 original-level tracks. [Held replay and score](/eval/fine-tuning-suite/sophon-voice/receipts/e2-pitch-preservation-fit.wzZKQI/held/presentation/index.html) · [Held word attribution](/eval/fine-tuning-suite/sophon-voice/receipts/e2-pitch-preservation-fit.wzZKQI/held/lexical-attribution.json)

On the same calibrated clips, direct pitch supervision reduced median voicing changes in protected speech from 1.19% to 0.76%. Median voiced pitch error increased from 4.02 to 5.04 Hz and relative excitation error increased from 1.86 to 1.93. The retained source effects and the held recognition errors point to separate tests for voicing retention and phonetic fidelity. [Exact native pitch trace](/eval/fine-tuning-suite/sophon-voice/receipts/e2-pitch-preservation-fit.wzZKQI/pitch-diagnostic/context/summary.json)

### Protect phone identity on the original word clock

The independent phone audit of the pitch fit covered 390 supported words. Seven tokens fell within regions with added recognition edits. Six retained the same greedy phone sequence, including the “shop” and “shock” substitution. Median posterior divergence was 0.00309 in those seven words and 0.00394 elsewhere. Keep both lexical gates for selection. [Held phone audit](/eval/fine-tuning-suite/sophon-voice/receipts/e2-phonetic-preservation-fit.VIs1Ze/previous-held-phones/phone-audit.json)

The next projection fit uses the original HiFT excitation path, 90 verified optimizer clips and the frozen OpenPronounce acoustic phone model at revision `2e12ec2f203c8bf6019647add921482fa593da21`. Match the complete original phone distribution, including blank, within word spans supported by both independent clocks. The fit uses a phone KL weight of 1.0. Its first update measured a finite projection gradient on 214 protected frames. [Phone gradient](/eval/fine-tuning-suite/sophon-voice/receipts/e2-phonetic-preservation-fit.VIs1Ze/fit/phone-gradient.json)

The run completed all 120 updates and saved the projection before a variable name collision stopped its manifest writer. The CPU recovery verified the tensor shapes, pinned training inputs, cohort roles, original gradient and saved weight digest, then ran the original manifest writer. The trainer now keeps the phone distribution and the registration in separate variables. The two registered strengths go through the existing speech, timing and pulse checks on 15 calibration scripts. The 30 new held scripts were sealed before calibration. [Fit recovery](/eval/fine-tuning-suite/sophon-voice/receipts/e2-phonetic-preservation-fit.VIs1Ze/recovery.json) · [Fit receipt](/eval/fine-tuning-suite/sophon-voice/receipts/e2-phonetic-preservation-fit.VIs1Ze/fit/fit.json) · [Held script exclusion](/eval/fine-tuning-suite/sophon-voice/receipts/e2-phonetic-preservation-fit.VIs1Ze/held/script-exclusion.json)

Full strength passed the 15-script calibration with 1.03 dB median pulse reduction across six two-packet cues, zero additional word errors and zero lost common word anchors. Half strength achieved 0.69 dB of reduction and missed the pulse gate. Chromium decoded and verified all 60 original-level WAVs. The locked full-strength candidate advanced to the 30-script test. [Calibration score](/eval/fine-tuning-suite/sophon-voice/receipts/e2-phonetic-preservation-fit.VIs1Ze/calibration/selection.json) · [Original-level report](/eval/fine-tuning-suite/sophon-voice/receipts/e2-phonetic-preservation-fit.VIs1Ze/calibration/presentation/index.html)

The locked fit reduced median pulse by 0.91 dB across nine measurable cues on the 30 held scripts. All measurable cue levels and whole-clip pulse checks passed. Five CTC checks worsened, with regressions during laughter, after an inhale and in plain speech. Six common word timing anchors were lost. Chromium verified all 90 original-level tracks. The independent comparison locates substitutions such as “cups” to “cuffs” and “line” to “light.” Their aligned PCM windows differ substantially. The phone-supervised projection failed the held gate. [Held score](/eval/fine-tuning-suite/sophon-voice/receipts/e2-phonetic-preservation-fit.VIs1Ze/held/selection.json) · [Affected word windows](/eval/fine-tuning-suite/sophon-voice/receipts/e2-phonetic-preservation-fit.VIs1Ze/held/lexical-attribution.json) · [Original-level report](/eval/fine-tuning-suite/sophon-voice/receipts/e2-phonetic-preservation-fit.VIs1Ze/held/presentation/index.html)

At the same 369 stock-supported word starts, the 95th-percentile sample-step ratio rose from 2.14 to 2.31. High-band burst prominence P95 stayed near 29.46 dB. The six anchors lost under the candidate remain in the fixed-time comparison. Their 95th-percentile absolute sample step fell from 0.248 to 0.188 at the stock positions. The two measurements provide separate evidence for sharp attacks and lexical stability. [Paired onset audit](/eval/fine-tuning-suite/sophon-voice/receipts/e2-phonetic-preservation-fit.VIs1Ze/held/paired-onset-audit.json)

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
| `e2-startup-response.pcuDw3` | `response-plan.json`, `training-audit.json`, `response/windows.npz`, `response/summary.json`, summary SHA-256 `db893a34e8c7e3441569eacbef823edcc1123522a640546e900aa3103f0ebe8f` |
| `e2-learned-rise.JJu0dk` | `eleven-v4-rise.tar.gz`, SHA-256 `e39fb2140ea37241d07ad4e5d7d014c8e2f07243e521671dbcc48c5617def35d` |
| `e2-learned-rise.JJu0dk` | `registration.sha256`, `report/index.html`, `report-check.json`, `listening.json`, `decision.json`, decision SHA-256 `ffacf52977ec7bb2d50675cb61a48d6e9657c77cf9d69b5e67a9aa9b4f632606` |
| `e2-learned-rise.JJu0dk` | `timing-spectrum.json`, SHA-256 `f765c8c5c03c79bda2e948216fb4acc701e2015dbbaf8266414ccf7fd617d17b` |
| `e2-opening-motion.eu17Om` | `attempt1/`, `trainer.py` from commit `ba8cc8a`, `motion.json`, `plan.json`, `fit/fit.json`, fit SHA-256 `a8b2177a305a47d5282fcde82eb25dda08e3b88b00869b6abe7083e2d3158471` |
| `e2-opening-timbre.eyMBUy` | `parent-fit/`, `motion.json`, `plan.json`, `fit/fit.json`, fit SHA-256 `80d1e677ecd9229292a60959511145f6f01cb43d943a68747949a36b1cac186b` |
| `e2-opening-flow.9EsojF` | `flow/renders.json`, SHA-256 `bc9811969992247242b84390877cb7f7bdacb3544655e45656e76162171ec88a` |
| `e2-context-variation.9wXfcd` | `eleven-v4-pauses.tar.gz`, SHA-256 `57b3545d65a5d4830906d3d891b4a675daa8d76a8b17c2b5201bff04cc6823cf`. Both builds matched. New request design in `contrasts/summary.json`. |
| `e2-pause-events.iNPw2u` | `events/audit.json`, `flags.json`, `phase-plan.json`, `phase/fit.json` SHA-256 `38262106907e5bc5176551bc33d5b37eba37b491027bc7f3dbdaaf8ccc1c321c`. Isolated validation summary SHA-256 `52305d092d328d213a1394542e23c772111b34d73431b55bf844ba0a2576565e`. |
| `e2-pause-events.iNPw2u/joined` | Validation summary SHA-256 `81a6fcff336a02f8164c56a7efb6251635fe1dfd0bc3b65200bcd6aa2ee5e779`. Parent directory contains `transitions.json`, `edges.json` and `bands.json`. Each validation report has 96 tracks verified by Chromium. |
| `e2-pause-events.iNPw2u/residual` | `pause-plan.json`, `fit/fit.json` SHA-256 `da884377ebd291b5ff8dd45985cc780ec081972dfcce01768b40df556124b4b9`. `listening.json`, `validation-report/index.html` and validation summary SHA-256 `b2e9a0d6736c46f9db614ae9ec16ac08f39b3a1f2b246597d0fdc68636671210`. |
| `e2-pause-events.iNPw2u/residual` | `held-report/index.html`, `held-locality.json`, `held-listening.json` and `held-summary.json` SHA-256 `e3c4a5052f7a958fb1cd2763d2c73f3eef6d51e9de7dbb49c382c3ce689bf4de`. |
| `e2-pause-events.iNPw2u/burst` | `eleven-v4-bursts.tar.gz`, SHA-256 `9bbf698389786d9147cb27d2def34c012a61537623ffcb70ee786e0c0f6c8372`. Two identical packages. `pairs.json`, `levels.json`, `human.json`, `controls.json` and `clock.json` SHA-256 `623b883ee0628301317096920b2dfc4b4c6e80f26a3506fdc1caa5107802d907`. |
| `e2-context-variation.9wXfcd` | `pause-plan.json`, `fit/fit.json` SHA-256 `2c1d8e4c7a27deb53040e016ea9d5d79d78f357641021178fcca4bacd27491e4`, `listening.json`, `{validation,held}-locality.json` and `{validation,held}-report/index.html`. Chromium verified all 192 track hashes and durations. |
| `e2-pause-events.iNPw2u/burst/repro` | After parameterizing the two measures, the controls and clock comparisons reproduced all cases and decisions. Only the code and dependency hashes changed. Clock SHA-256 `0b9acb6e3ab3584a486d3467265eb63a9fe10c986bbef5e94370d00571e1ec8e`. |
| `e2-attack-clocks.F7ieFs` | `eleven-v4-phones.tar.gz` SHA-256 `a6ed5689fbcb3aa68b108cf9e2ca568a3b6a9bb3ed61063c1d3e0abcf4fb0e94`. Alignment and training evidence in `capture/summary.json`, `aligned.json`, `audit.json`, `native/summary.json`, `targets.json` and `extra/summary.json`. |
| `e2-attack-clocks.F7ieFs` | `initial-fit.log`, `fit/fit.json`, `transfer/fit.json`, `review.json` SHA-256 `0ff6c70574c84b03b71de02467d5b3ae6dc5baafc660039a528bf6508f9340e9` and `local/fit.json`. Each completed experiment retains the scores, fold cutoffs and numeric weights. |
| `e2-attack-clocks.F7ieFs/repro` | Repeated temporal fit with the final source revision. Both `weights.safetensors` and `predictions.npz` matched the first fit byte for byte. Fit receipt SHA-256 `19cb6a1ec323447c870526cdb0df2d8370f7c1e69e12cfa7750bd757c40e618d`. |
| `e2-attack-clocks.F7ieFs/within` | `eleven-v4-shape.tar.gz` SHA-256 `173ea6240104d77602bfeaa380c02748dfc72d13110752f42359a9092cec85a0`. Two matching builds and all inherited manifests verified. |
| `e2-attack-clocks.F7ieFs/within` | `context.json`, `duration.json`, `spectrum.json`, `peaks.json` and `repeat.json` reproduced byte for byte. Separate speech check SHA-256 `eb392fc15c975507863bbf3221d270ed067d714769a4afde400be6b4d81503e2`. |
| `e2-vowel-profile.BMZUbj` | `eleven-v4-mel.tar.gz` SHA-256 `877d20280e7ea2f9be8bca9b1a1b0e427296bfe0d574a4d085d274d866818f1e`. Read `MEL.md` for the spectral labels. |
| `e2-vowel-profile.BMZUbj` | `profile/summary.json`, `repro/`, `transfer.json`, `reserve/fit.json` SHA-256 `55b64c9c5760b9d7717791f02c92b892602a94446f8e3541087306b2df815f73`. |
| `e2-vowel-profile.BMZUbj` | `validation-report/index.html` and `held-report/index.html`. Summary hashes `a4db415110df81e80b66abaa21a918ffb7b4eb079dbd188d56e3602cd9095caf` and `6340a4dacff42f0d4fec0be9b7e4cd21a6271491fba6dda3ef6b3aaa7c4a2207`. See `validation-listening.json`, `residuals.json` and `coverage.json`. |
| `e2-vowel-profile.BMZUbj` | `articulation/summary.json` SHA-256 `79604f7f017e619451faac0afd96ed13cf7b1f8864b2c20c5294120d5e9bc27e`. All of `art-repro/` matched. The baseline transfer results also reproduced with the expanded loader in `transfer-reproduction.json`. Only the code digest changed. |
| `e2-vowel-profile.BMZUbj/protected-transfer` | `transfer.json` SHA-256 `7cf7c180f929d84190c391a97e2bdf5997c8529afc455204cbedba4cfaf849a8`. Full model SHA-256 `9613020ea269f6a51d01f9aa75c3c7f94e43e3d30cc5f8c93dc33005307bcbe0`. |
| `e2-vowel-profile.BMZUbj/protected-transfer` | `validation-report/index.html`, `validation-comparison.json`, `validation-listening.json`, `validation-ctc-pair.json` and `validation-ctc-listening.json`. Validation summary SHA-256 `9efb291143ac048e62c766a4b165e7c4da6d287759f2bed7d3258e2157402d66`. |
| `e2-vowel-preservation.cNoGCb` | `refined/`, `balanced/`, `robust/`, their repeats and `transfer.json`. Robust summary SHA-256 `d37733ff4ae77f015038ca9ec10c57923f1c92433dd616cb61089b6eb6f273cc` |
| `e2-vowel-preservation.cNoGCb` | `validation-report/index.html`, `validation-report-check.json`, `validation-summary.json` SHA-256 `fbe27d555ab98539ef9e30bb45257226d5607672cc1d32d7c6288fb482dbf431` |
| `e2-vowel-preservation.cNoGCb/stats` | `eleven-v4-onsets.tar.gz` SHA-256 `c03e436b12ab9c403d959b78cdae8ef7618077d66651af26a70b41657a613937`, `labels-plan.json`, `verify-onsets.log` |
| `e2-vowel-preservation.cNoGCb/stats` | `registration.sha256`, `fit/fit.json` SHA-256 `db91a53ba91f7086b16ab656845c79598fea8fa81c287f0ff0ed609524765843`, `replay/renders.json` SHA-256 `113d3ca47910f2157f6d65cc81a85e0d85afd96dc3b2a59be7916ecc216c498c` |
| `e2-vowel-preservation.cNoGCb/stats` | `report/index.html`, `report-check.json`, `blind-notes.json`, `error-notes.json`, `first-energy.json`, `decision.json` SHA-256 `f4745ba6050feb9938fac50aaec4f8c8b289527ecf51bedb8fbe7011a07f59fb` |
| `e2-vowel-preservation.cNoGCb/stats` | `tails-plan.json`, `tails-repeat.json`, `tails.json` SHA-256 `b8c7a7e4652c72a7ced66e3f82cfcda8269b9549134306b094911ea798c42afa` |
| `e2-onset-retention.UGxpN1` | First two-call fit and `attempt1/`, then `local/`, `weak/`, `bias/`, `transfer/`. The final `transfer/fit/fit.json` SHA-256 is `92c50502e8cdda73ea0ff9283e1cdcc0a09113b6f07c89c15560bc8ac608abaf`. |
| `e2-onset-retention.UGxpN1/transfer` | `decision.json` SHA-256 `ba441f35eb4a3c415ecd98734249bfd116fb1b56c92a206b44cc33882ff309ab`, `phones.json`, `blind-notes.json`, `error-notes.json`, `first-energy.json`, `report/index.html`, `report-check.json`. Use `review.sha256` for the corrected report. |
| `e2-onset-retention.UGxpN1/bridges` | `eleven-v4-consonants.tar.gz` SHA-256 `8cfda5ab1626d0a5ccd562f7113ae2ad8cd3295d3f54b4c6cdaf70a4af5e317e`, `verified.log`, `native.json` and `native.sh`. |
| `e2-onset-retention.UGxpN1/endings` | `plan.json`, `pairs.json`, `whisper.json`, `results.json` SHA-256 `5462cc5fb5e52231af3b1ecd4b927c954c2bb9f326079942ad9d327ae0e989b3`. |
| `e2-onset-retention.UGxpN1/duration` | `registration.json`, `trainer.py`, `fit.json`, `check/fit.json`, `score/endings.json` SHA-256 `042f1ffe9439b21d0febe0ccc4c466a0b9fc204c3f9cc19f7e253107e83870f9`, `tails.json`, `prefix.json`, `blind-notes.json`, `report/index.html`, `report-check.json`. |
| `e2-full-transition.BN2a5t` | `registration.json`, `capture/summary.json`, `phones.json`, `clocks.json` SHA-256 `34a59c3fee6bd1ae46577ce1c85ee25d0268425186496f4832f0595753455939`, `model/`, `light/` and `average/fit/fit.json` SHA-256 `85fb0df28342ba9a396dbb1379c18376a48e2098675ce7f2cfe84b94a60c8c7b`. |
| `e2-full-transition.BN2a5t/average` | `decision.json` SHA-256 `52b27417d450ec6264ca2286e85bf48dd93d3e28b327651700efa551096b5177`, `phones.json`, `complete-words.py`, `blind-notes.json`, `report/index.html` and `report-check.json`. |
| `e2-full-transition.BN2a5t/final-margin` | `audit-plan.json` and `lead.json` SHA-256 `7cd07b836fd77dac5c0594d2ebfdee367e889624badf17320ea64ff20b73d9a4`. |
| `e2-full-transition.BN2a5t/guard` | `guard.json`, `fit.json`, `score/endings.json` SHA-256 `29b06b8ccb693c2c36dc3f7844ec801e943214706c19a78ace3d8995405988c5`, `tails.json`, `equivalence.json`, `model-notes.json`, `report/index.html` and `report-check.json`. |
| `e2-full-transition.BN2a5t/provider-releases` | `eleven-v4-releases.tar.gz` SHA-256 `b63406417cb96126b636561bcc90f16dfc0c3265a78b9a8b42fafc6fe9056b95`, `verified.log`, `extracted/releases.jsonl`, `releases.json`, `eleven-v4-index.csv`, `index.py` and `files.sha256`. |
| `e2-speech-shape.jGqA2O` | `plan.json`, `replay/renders.json`, `start.json` SHA-256 `bd4959a70cd1dc885313d484dfb1d25a3bac51077fb98fd9525f872fc8a27801`, `end.json` SHA-256 `fa8fe7beefe8b8c7f597405badd209ce646cbb8ebd2f9d5491b95c4852210634`, `sum-start.py`, `sum-end.py` and `tests/test-full.log`. |
| `e2-speech-shape.jGqA2O/bands` and `gentle` | `plan.json`, `fit-pins.sha256` and `fit/fit.json` in each. SHA-256 of the respective fit receipts `11392bb096e914ac7ae90f33bcccf66f435dfef3b984956003b6959da1f7f1ef` and `0a21785cd9926ea7eb064dc87597ddb6cf0d951b14a955cfc9380399149a3b0b`. |
| `e2-speech-shape.jGqA2O/noise` and `step` | `guard.json`, `noise-plan.json` and `fit.json` in each. SHA-256 of the fits `a3bcfec8a9e58a5694a16ba87829eebdce9a4bf15d4278dee07d3730050c43e5` and `93358b77fd15ce489c9f1f4114b940b03a178ec37a844a129f4597a82507f9e9`. |
| `e2-speech-shape.jGqA2O/step` | `registration.sha256`, `render-evidence.sha256`, `score/endings.json` SHA-256 `86fc4417af8b48ecc8f42102415a1a2061c9b31080a7d9f71cd92643c86c3151`, `tails.json`, `report/index.html` and `report-check.json`. |
| `e2-speech-shape.jGqA2O/audition` | `playlist.json`, `evidence.sha256`, `play.log`, `compared.json`, `cue-plan.json`, `cue-notes.json`, `cue-audit.json` SHA-256 `7c6b9e0208c13db8e0746ff8e3854344adbd5bdd7f2e9dceacd79d5e351e3b96` and `cue-repeat.json`. |
| `e2-speech-shape.jGqA2O/gap` | `plan.json`, `labels.json`, `anchored.json` SHA-256 `8f059d3259e5e2fa832c60e62fac73a6c1f8440da1c4aa8073824fd25c6a73e0`, `anchored-repeat.json` and `tests/test-full.log`. |
| `laugh-return.DVVtoS/contrasts` | `expression-returns.tar.gz`, 29,175,456 bytes, SHA-256 `4b7ce6b095c9afd998d503fed12cb27a5c119beba45397b9a5becc4af9a632d5`, `expression-returns-pins.json`, `readback.json`. The earlier 144-take `trial.tar.gz` overlaps this archive. Never sum the two. |
| `laugh-return.DVVtoS/affect-followup` | `affect-followup.tar.gz`, 21,282,829 bytes, SHA-256 `9fcd8a110f5acf9451254ba70e409196ddbbb7846db0cae082aa738bca273178`, `readback.json`, `event-screen.json`, all Scribe and YAMNet evidence. |
| `laugh-return.DVVtoS/native-expression` | `scored.json`, `native/audio-index.json`, `native/clock-evidence.sha256`, `native/event-screen.json`. Training-script stock baselines, with the original default voice. |
| `laugh-return.DVVtoS/{phonetic,phonetic-reset,peak-selection}` | Two speech-return fits, independent clock comparison on the 12 validation clips, and three peak selection fits. |
| `speech-laugh-targets.gnUeTN` | `speech-laugh-references.tar.gz` includes 49 unique original waveforms and 51 audio entries. SHA-256 `d0e3bc798ea9c0043a512adfb6806b85ee0b4bda56c584b7f050b117e164b5c7`. Supporting reports include `humans/manifest.json`, `evidence-fit/results.json`, `explicit-targets/word-support.json`, `native-tag-diagnostic/comparison.json` and `prefix/comparison.json`. |
| `laugh-return.DVVtoS` | `eleven-short.tar.gz`, `register-check.json`, `icsi-plan.json`, `audio/labels.json` (SHA-256 `32673b1587b5db93fbb494785e547e9415a05408f4b657bedb974b766d19f942`), `training-review.json`, `validation-listening.json`, `return/fit.json`, `reference/fit.json`, `augmented/fit.json` |
| `laugh-return.DVVtoS/{paired,energy,upper}` | `pause-plan.json`, `fit/fit.json`, `validation-summary.json` and `validation-report/index.html`. The upper quartile trial also has `held-summary.json`, `held-report/index.html`, both peak audits, `heard.json` and `peak-context.json`. |
| `terminal-readiness.ZAi7PG` | Binary fit, `pinned/`, `score/endings.json`, `confirmed/report/index.html` |
| `terminal-duration.DbAf87` | Signed duration fit, `pinned/`, `score/endings.json`, `confirmed/report/index.html` |
| `punctuation-advance.g7oIl2` | Prior stock and candidate timing, archived token traces and full 68-take comparison |

The provider archive and combined 86-entry checksum manifest reproduced byte for byte. Both completion decisions reproduced byte for byte. Chromium 151 checked 172 WAV hashes and durations per confirmed report. Resolve the remaining noise against independently timed speech and late-token evidence. Preserve intentional closing sounds and protect complete final words. Evaluate the opening separately from internal pulse suppression. Keep enrolled voice, held text, blinded ratings and physical microphone-to-speaker checks separate from archived-frame replay.
