# Exact English numbers in native speech

The 0.4.156 workstation replay exposed two distinct errors. Prism substituted operands before synthesis on one turn. On another turn the response text contained the correct arithmetic result, but the speaker recording contained a different numeric expression. A fixed-text renderer evaluation isolates the speech problem. It cannot establish that the conversational backplane understood the incoming number.

## Reproduction

Use the original Talker and the deployed conditioning voice. Run the evaluator against the already admitted local worker only when the live listener is idle. The evaluator submits text directly to the Talker. Its clocks run from that request to the first generated PCM and to synthesis completion. No microphone or speaker is inside those clocks.

```bash
export PYTHONPATH=/work/fine_tuning_suite
export CUDA_VISIBLE_DEVICES=
voice_python=/eval/fine-tuning-suite/phosphor-harness-runtime/voice/bin/python
driver=experiments/phosphor-prism/evaluate_spoken_numbers.py
receipt="$(mktemp -d /eval/fine-tuning-suite/phosphor-prism/receipts/number-check.XXXXXX)"

"$voice_python" "$driver" freeze --directory "$receipt"
"$voice_python" "$driver" render installed --directory "$receipt"
"$voice_python" "$driver" render segmented --directory "$receipt"
"$voice_python" "$driver" render dictation --directory "$receipt"
"$voice_python" "$driver" recognize base --directory "$receipt"
"$voice_python" "$driver" recognize small --directory "$receipt"
```

The default manifest has 31 English values with six to 24 integer digits, including sparse zeros, runs of repeated digits, signs and decimal places. Its SHA-256 is `b41155722c6173ba735c1f804a89c60e660e50abaebd67e4b4823d3c8205102b`. Use a different seed and directory for confirmation after choosing a candidate. An explicit plus and an unsigned positive value compare equal. A minus sign and decimal digits, including trailing fractional zeros, must survive. The comparison receives the model transcript only after unprompted recognition. It never supplies the target number to the recognizer.

## Recorded qualification

The retained receipts are under `/eval/fine-tuning-suite/phosphor-prism/receipts/large-numbers-20261229.2snTVS`. The 0.4.156 and 0.4.157 packages both use the same speech runtime revision `57d45e7f23c6a04d1895ed63d33312ea3643107a`. The initial panel used the resident GPU1 Talker on port 19694 and CPU faster-whisper base and small. A separate cross-check used the local Parakeet TDT 0.6B v2 file with SHA-256 `d99e39955c9d3d0350d8fb7c75e40c64a2b2eaeb003883d7c941fd2e8747b28c`.

| Rendering and independent readback | Exact values |
| --- | ---: |
| Installed formatting, Whisper base | 12/31 |
| Installed formatting, Whisper small | 13/31 |
| Spoken digits in independent short groups, Whisper base | 18/31 |
| Spoken digits in independent short groups, Whisper small | 21/31 |
| Grouped digits with double and triple wording, Whisper base | 14/31 |
| Concatenated word spans from the original Talker, Whisper small | 25/31 |
| The same word spans with 320 ms leading and trailing silence, Whisper small | 29/31 |
| Concatenated word spans from the original Talker, Parakeet | 28/31 |
| Word spans with explicit spoken counts for runs of four or more digits, Whisper small | 30/31 |

The six-case development trial had passed on all three recognizers with short groups and surrounding words. That result did not survive the separate 31-case panel. On the long-zero example `700000000000200200600`, the Whisper readbacks variously dropped a run, emitted hundreds of zeros, or returned no valid value. The retained raw recognition outputs show the failures before numeric normalization. The padded word spans also missed `300100600300800400700600` in Whisper small.

Workstation playback used the configured Bluetooth sink at unity input gain and its existing system volume. Two of three segmented utterances were exact in the independent speaker-monitor readback. Two of three padded word-span utterances were exact. Both playback panels retained a long-zero or repeated-digit failure. These clocks and recordings cover the speaker stream. They do not include an acoustic microphone capture.

The strongest experimental treatment spells ordinary digits and uses wording such as “the digit zero, repeated eleven times” for a long run. That wording preserved the 21-digit long-zero value in the dry readback. The 24-digit value with multiple separated zero groups still lost digits. On the next 31 values, both Whisper small and Parakeet decoded 30 exactly. Both omitted the initial four from the same value. An explicit opening phrase for a leading digit followed by a long run then yielded 30 of 31 exact readbacks on a third set. A separate normalization pass resolved the remaining plural “digits” in a run marker without regenerating or recognizing the waveform again.

The marked-run device check played three recordings through the workstation Bluetooth sink and recorded the sink monitor and physical USB microphone simultaneously. Two of three monitor recordings passed. The first microphone readback passed zero of three. The expanded run syntax recovered one of the three from its raw transcript. The microphone captures averaged approximately −43 dBFS, compared with −21 dBFS on the monitor. Digital gain and a separate noise-filtering diagnostic did not restore all three. The workspace has dry evidence of an improvement and a failed acoustic playback-and-recapture gate.

## Independent recognition fits

The first CPU CTC fit used one recorded Talker context per symbol and 320 updates. It reached near-zero training loss and decoded zero of the 31 strings exactly when the symbol audio came from a different recording context. A CPU linear probe on frozen Whisper base features recognized 10 of 13 isolated held symbols.

The second CPU fit added 28 new Talker utterances admitted by both stock Whisper checkpoints. Those utterances were snapshotted before fitting. The larger collection finished with 53 of 60 utterances admitted. The registered terminal step 560 decoded 10 of 31 strings built from held-context word audio, 17 of 31 padded word-span waveforms and two of three Bluetooth monitor recordings. The holdout results did not select the checkpoint. Broker preflight found insufficient GPU1 headroom for a separate CUDA fit while the deployed services held their leases.

The [CTC probe](train_spoken_digit_probe.py) reproduces the two CPU fits using the retained admission records and labeled word spans. The optional corpus argument names the training snapshot. The containing voices and acoustics are limited to the recorded cases, so the probes do not qualify a general voice recognizer.

```bash
source_receipt=/eval/fine-tuning-suite/phosphor-prism/receipts/large-numbers-20261229.2snTVS
asr_python=/eval/speech-to-speech/environments/cascade-parakeet/.venv/bin/python
driver=experiments/phosphor-prism/train_spoken_digit_probe.py
fixed_cases="$source_receipt/holdout/cases.json"
units="$source_receipt/contextual-bank"
receipt="$(mktemp -d /eval/fine-tuning-suite/phosphor-prism/receipts/number-ctc.XXXXXX)"

CUDA_VISIBLE_DEVICES= "$asr_python" "$driver" --input "$units" --cases "$fixed_cases" \
    --output "$receipt/isolated" --steps 320
CUDA_VISIBLE_DEVICES= "$asr_python" "$driver" --input "$units" --cases "$fixed_cases" \
    --corpus "$source_receipt/ctc-fit-corpus" --output "$receipt/contextual" --steps 560
```

## Release gates

- Freeze the next panel before adapting the renderer or recognizer. Preserve natural cardinal readings, digit-by-digit readings, zeros, signs, decimal places and multiple numeric spans. Test the exact number independently of the surrounding lexical fidelity.
- Require every registered value to survive unprompted recognition by the primary target ASR. Check the same waveforms with an independent recognizer and inspect failures, extra speech and truncated segments. Keep raw readbacks and reuse them only for identical PCM, recognizer and decoding settings.
- Exercise the installed speaker and microphone on the workstation and both Eggs, using their selected voice and original system volume. Report first audible PCM, speech continuity and complete numerical readback separately. The standalone evaluator does not qualify the physical path.
- Qualify the native model's interpretation of spoken operands separately from speech rendering. Compare the recognized input, the model's generated text and the delivered audio for the same committed turn.
- Promote a harness package or publish a weights revision only after the candidate passes the applicable gates. 0.4.157 carries the tray personality changes. The numeric treatments remain experimental.
