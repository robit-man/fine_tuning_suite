# Pinned independent scoring assets shared by both original Talker affect evaluations.
asr=/eval/speech-to-speech/cache/huggingface/hub/models--mobiuslabsgmbh--faster-whisper-large-v3-turbo/snapshots/0a363e9161cbc7ed1431c9597a8ceaf0c4f78fcf
asr_sha=e76620f83d5f5b69efd3d87e3dc180c1bd21df9fbebacfd4335e5e1efcc018da
speaker=/eval/fine-tuning-suite/sophon-omni-native/receipts/egg-skill-breadth.8mxbwI/voice-update/frontend/campplus.onnx
speaker_sha=a6ac6a63997761ae2997373e2ee1c47040854b4b759ea41ec48e4e42df0f4d73
aligner=/eval/fine-tuning-suite/sophon-voice/receipts/expresso-opening-evidence.D0uMXT
aligner_sha=cf2a49507a0effadb85ab3559bb862bc5f26cd7c950c649b0955bbe121cb2b76

verify_affect_scoring_assets() {
    printf '%s  %s\n' "$asr_sha" "$asr/model.bin" "$speaker_sha" "$speaker" "$aligner_sha" "$aligner/aligner.json" |
        sha256sum --strict -c -
}
