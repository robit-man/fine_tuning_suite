# FT-VOICE-001 corpus intake

The P0 human-audio preparation is at `/eval/fine-tuning-suite/sophon-voice/receipts/corpus-p0.wf3XMh`. The selected clips, source bytes, original metadata, license texts, preparation script and verification receipts are retained on the NVMe. All selected audio is 24 kHz mono PCM16. The two use lanes have separate directories and manifests.

| Source and role | Admitted scope | Identifying evidence |
| --- | --- | --- |
| LibriTTS-R English narration for multispeaker ingestion and reconstruction diagnostics | 512 official-train utterances, 3,515.81 seconds. 225 official-dev utterances, 1,605.69 seconds. The 24 provider speaker IDs and 51 chapter groups are disjoint across splits. The original 24 kHz WAV bytes were preserved. | Hugging Face Parquet revision `0d1718db351207d5a493135a62d5ed8cc4733830`. Both local shards match their published LFS hashes. CC BY 4.0. [OpenSLR publication](https://www.openslr.org/141/) · [Parquet mirror](https://huggingface.co/datasets/mythicinfinity/libritts_r) |
| EARS English human oracle development | 230 transcribed takes from two official speaker archives, 2,855.82 seconds. Includes 46 emotion-labeled reads across 23 publisher emotion labels, plus matched words across neutral, loud, low-pitched, high-pitched, fast, slow and whispered deliveries. Untranscribed audio stays in the source archives. A dozen nonverbal controls are indexed separately. | Official release `dataset` at `57259704f24a97447fffcbcec281c52f44886d1c`. Archive lengths were compared against release metadata, then local SHA-256 recorded. Transcripts and terms pinned at `613935413a2eac115d191fffc5c74b34ca7cc884`. CC BY-NC 4.0. [EARS source and terms](https://github.com/facebookresearch/ears_dataset) |
| RAVDESS acted intensity controls | 1,039 oracle-development clips from 24 actors, 3,841.41 seconds. Includes 464 normal-to-strong pairs matched by actor, emotion, exact words, and repetition. Complete anger pairs number 96, fear 94, happiness 94, sadness 91, and calm 89. The selected classes lost 12 takes to low signal, four to incompatible input channels or rate, and one to duplicate PCM. | Zenodo record 1188976 version 1.0.0. The original speech archive matched its publisher MD5 and has a local SHA-256. CC BY-NC-SA 4.0. [Original archive and intensity labels](https://zenodo.org/records/1188976) |

The 225 LibriTTS-R development clips can support a first English human reconstruction oracle once a compatible encoder or inversion can accept waveform inputs. EARS and RAVDESS give separate research-only delivery diagnostics using real licensed takes. Labels describe the publishers' prompted categories. Listening still determines the audible realization. The two EARS speakers provide narrow per-emotion coverage. RAVDESS increases actor diversity while using just two phrases. All three human sets are development material and remain outside the independent 500-case release evaluation.

The original LibriTTS-R set is restored audiobook speech. Chapter grouping is a conservative session proxy. The EARS and RAVDESS manifests have zero fitting samples. The three authorized Phosphor voice clips remain enrollment conditioning. This intake yields zero verified hours of same-voice supervised fixed-voice audio and no native Talker target latents.

The released E2 frontend has been run on all 638 clips of 2–12 seconds in the verified LibriTTS-R manifest. The CPU cache contains 447 training recordings from 15 speakers (0.695 h) and 191 development recordings from nine other speakers (0.305 h). All cached feature files matched their receipts. The duration screen held out 99 clips and the codec timing check excluded zero eligible clips. Use the preserved labels, chapter groups and attribution for speaker-probe and acoustic-alignment experiments. These assets consist of codes, measured mels and speaker vectors. [Cache verification and source pins](</eval/fine-tuning-suite/sophon-voice/receipts/e2-licensed-frontend-cache.5durTJ/evidence.sha256>)

The matched RAVDESS takes show different intensity effects by emotion. The median change from normal to strong active-window RMS was +13.65 dB for anger and +11.01 dB for fear, while strong calm was 0.69 dB quieter at the median. Median time above the clip-relative activity floor fell 50 ms for anger and 100 ms for fear and rose 130 ms for calm. These observations support separate targets for strength, pacing and gain, with blind listening for appropriateness. They describe this acted cohort. The full pair data and method are in `research-only/ravdess/human-intensity-controls.json`.

## Existing conversation and expression sets

- The verified local DataHive sample includes 36 stereo conversations totaling 5.025 wall-clock hours, with 225 speaker-disjoint review windows. Keep its original speaker partitions and retain the stereo originals. It is a source of spontaneous behavior controls and a candidate for future independently screened clean speech segments. [Existing intake and review results](../phosphor-prism/NATURAL_CONVERSATION.md) · [DataHive card](https://huggingface.co/datasets/datahiveai/en-us-conversations-sample)
- Basis public previews cover 53 conversation clips and 59 Global Emotions clips. The available preview metadata is sufficient for matched human listening. An admissible speaker/session split and scope of the preview grant still need verification before fitting. The full publisher waveform downloads remain access-gated. The local Voxtral, mel, and Mimi derivatives support representation diagnostics. A compatible Talker target requires its own alignment and reconstruction evidence. [Existing intake](../phosphor-prism/CURRICULA.md) · [Basis preview](https://withbasis.co/open/global-emotions)
- The holdout index preserves the reserved CANDOR and public benchmark families and exact text hashes from ten existing authored panel files. It does not assert an exhaustive near-duplicate or cross-corpus speaker audit. The initial sources are separate from those benchmark corpora. Build and pin the complete release exclusion index, include canonical waveform digests where permitted, and check speaker/phrase near duplicates before broader fitting.

## Verification and handoff

The admission check binds each 24 kHz excerpt to an immutable source artifact, its license text and transformation version. It measures WAV frames and waveform identity from bytes, rejects duplicate recordings and cross-split exact transcripts, and keeps a target speaker's sessions separate across fixed-voice splits. Multispeaker admission also checks provider speaker IDs for split overlap. Any supplied conditioning reference must use the same speaker in a distinct session with different words and remain in its target split. Dataset-wide recording and speaker identity resolution across unrelated publishers is a separate enrollment and provenance task.

```bash
corpus=/eval/fine-tuning-suite/sophon-voice/receipts/corpus-p0.wf3XMh
python3 -m training_suite.training.sophon_voice.data \
  "$corpus/deployable/libritts-r/manifest.json" --lane deployable \
  --held-out "$corpus/prior-holdouts.json"
python3 -m training_suite.training.sophon_voice.data \
  "$corpus/research-only/ears/manifest.json" --lane research-only \
  --held-out "$corpus/prior-holdouts.json"
python3 -m training_suite.training.sophon_voice.data \
  "$corpus/research-only/ravdess/manifest.json" --lane research-only \
  --held-out "$corpus/prior-holdouts.json"
```

Run target extraction or bounded inversion on an independent 200-recording oracle only after the native graph gates permit it. Use the LibriTTS-R development partition for the first license-cleared oracle. Keep the EARS and RAVDESS runs outside deployable training ancestry and checkpoint selection. Begin the first 16–32-clip same-voice overfit test once obtained authorized recordings have transcript alignment and a verified latent target path. Scale to 5–20 hours only after that short test preserves words, identity, and output stability. The two evidence indices are `p0-evidence.sha256` and `affect-evidence.sha256`.
