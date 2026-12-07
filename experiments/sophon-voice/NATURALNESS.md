# Spontaneous voice listening calibration

The operator heard expressive output in the two-step and four-step joy comparison and described both takes as far from natural. This reference set anchors a separate listening comparison for conversational timing, casual emphasis, breath and speech-laugh. It contains real spoken examples, preserved in context, with separate evidence for a source label and the portion of the waveform available to a listener.

Open the [local listening page](</eval/fine-tuning-suite/sophon-voice/receipts/naturalness-calibration.PyEsMF/index.html>) or use the [102.09-second WAV](</eval/fine-tuning-suite/sophon-voice/receipts/naturalness-calibration.PyEsMF/naturalness-reel.wav>). It contains 95.79 seconds of source audio across ten examples and nine 700 ms separators. The additional 30-second OtoSpeech player clip sits outside the reel. Each source is cut to its recorded window and converted to 24 kHz PCM16. Source stereo is preserved and source mono is duplicated into the two output channels. Gain, pacing, and silence inside the clips are preserved by the edit. All generated files remain private under `/eval`.

| Reel time | What to listen for | Evidence |
| --- | --- | --- |
| 0:00–0:10.50 | A short agreement while the other caller is still speaking | The stereo DataHive source preserves both speakers. Its automatic transcript places the listener's response at 4.212–5.212 seconds into the excerpt. |
| 0:11.20–0:27.00 | Sympathy delivered through brief interjections, leaving the original turn intact | Basis publisher window with three human sympathy votes. |
| 0:27.70–0:38.60 | A pause while the speaker searches, then resumes the same thought | The Basis event at reel time 30.50–35.60 seconds received three holding votes and one normal-gap vote. |
| 0:39.30–0:48.15 | A social laugh within a handoff | Basis human-voted event at reel time 42.65–45.35 seconds. |
| 0:48.85–0:55.29 | Quiet inbreath between repeated words in one turn | ICSI manual `inbreath` marker between words at reel time 51.85–52.17 seconds. |
| 0:55.99–1:02.49 | A breath-laugh as the same speaker moves into the next phrase | ICSI manual `breath-laugh` marker between words at reel time 58.66–58.89 seconds. |
| 1:03.19–1:10.19 | How speech continues around laughter | ICSI `while laughing` comment bracketed by words at reel time 66.133–66.633 seconds. |
| 1:10.89–1:18.49 | The word “only” in ordinary speech after a brief inbreath | ICSI manually timed word at reel time 74.47–74.64 seconds. Its prominence is a listening cue. |
| 1:19.19–1:28.29 | Changes in cadence across casually repeated words | Basis transcript timing and overlapping context. The publisher's source category is machine-generated. |
| 1:28.99–1:42.09 | An abandoned start and the recovery into a new phrase | Basis self-repair label with three votes for an abandonment and two other votes. |

The ICSI reports preserve the source annotation IDs and time brackets. The vocal annotations have no timestamps of their own, so the measured bracket is the gap between the closest timed words, with surrounding speech preserved. The data does not assign precise onset or duration to the vocalization. The DataHive proposal comes from the publisher's automatic transcript. Both sets can support human listening without promoting an automatic label to a rating.

## What can enter fitting

| Source | Speaker/session information and rights | Use after this panel |
| --- | --- | --- |
| DataHive public sample | CC BY 4.0 with provider speaker IDs and separate caller/callee channels. The repository's sample intake has speaker-disjoint train, calibration, and holdout partitions. | Other sessions in the existing training partition can enter an attributed candidate manifest after content, isolation, and consent-scope checks. This excerpt came from the calibration split and stays reserved. [Publisher card](https://huggingface.co/datasets/datahiveai/en-us-conversations-sample) |
| ICSI | CC BY 4.0 for the released signals and core transcription. Manual words and dialogue acts identify the source meeting, speaker, and headset. | Use different meetings and speaker groups for eventual generic prosody or turn-taking work. Preserve the existing held-out and calibration groups. Keep this listening panel's speakers and sessions excluded from fitting for any experiment evaluated here. The present panel grants no named-voice enrollment. [Official download and license](https://groups.inf.ed.ac.uk/ami/icsi/download/) |
| Basis public clips | Public publisher previews with dialogue-local speaker letters. Those letters do not establish speaker or session identity across previews. Access approval for the full source was still absent in the recorded intake. | Private listening only. Verify the applicable grant and full recording/speaker metadata before considering any training clips. [Publisher preview and access](https://withbasis.co/open/conversations-1500) |
| OtoSpeech public player and DualTurn | The optional 30-second player clip is a public listening sample. The local DualTurn data supplies features and event labels from a separate derived corpus with pinned session splits. | Keep the player excerpt for listening and the frozen validation frames for research-only timing diagnostics. No pairing between the clip and the feature sessions was demonstrated. [OtoSpeech preview](https://www.oto.earth/store/otospeech-turn-104h) · [DualTurn feature card](https://huggingface.co/datasets/anyreach-ai/dualturn-otospeech-turn-taking) |

The source-pinned DualTurn validation shard contains 17 verified sessions at an 80 ms frame step. Of 6,580 coded backchannel frames, 3,339 coincide with other-channel VAD on the same grid. This describes event placement in the feature data. It does not estimate perceived response latency or the duration of a natural breath. The packet retains exact session and frame intervals for the first examples of each event type.

## Use in the next comparison

Play the human reel once to calibrate what counts as a brief supportive acknowledgment, an unfilled held pause, a short breath joined to speech, and an ordinary change in emphasis. Then score original Talker baseline and candidate audio with the same assigned words, voice, device, and playback gain. Record three judgments separately: whether the delivery belongs in the preceding turn, whether timing and transitions sound conversational, and whether the words and speaker remain clear. Keep the longer OtoSpeech player separate. Use this panel for development and reserve the independent end-to-end release panel for the final measurement.

An initial render stopped when an automatic Basis category lacked human-vote metadata. The recreated packet preserves that category with a null vote field. The original source editions, playlist, audio hashes, executable preparation and timing evidence are recorded in the [private source manifest](</eval/fine-tuning-suite/sophon-voice/receipts/naturalness-calibration.PyEsMF/references.json>) and [checksum ledger](</eval/fine-tuning-suite/sophon-voice/receipts/naturalness-calibration.PyEsMF/evidence.sha256>). No fitting, live playback, or preference evaluation was performed.
