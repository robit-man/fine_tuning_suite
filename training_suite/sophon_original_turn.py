"""Original DuplexJev-4B four-way acoustic decision shared by capture and evaluation."""

from __future__ import annotations

import random
import hashlib
import sys
from time import monotonic

import numpy as np


OPTIONS = ("finished, the assistant can reply", "not finished, still talking",
           "just a backchannel, not taking the turn", "hesitating or asking to wait")
LABELS = ("finished", "continuing", "backchannel", "waiting")
LETTERS = "ABCD"
RATE = 16000


def original_question(marker, tokens, previous_reply=''):
    key = "\x1f".join(["turn", "\x1e".join(OPTIONS), "0"])
    order = list(range(len(OPTIONS)))
    random.Random(int.from_bytes(hashlib.blake2b(key.encode(), digest_size=8).digest(), "big")).shuffle(order)
    said = " ".join(previous_reply.split())[-300:]
    question = f'The assistant had just said: "{said}"\n\n' if said else ""
    question += "The user said: " + marker * tokens + "\n\nQuestion: Has the user finished speaking?\n\nOptions:\n"
    question += "\n".join(f"{letter}. {OPTIONS[index]}" for letter, index in zip(LETTERS, order))
    return question + "\n\nAnswer with only the letter of the correct option.", order


def load_teacher(model_dir, source, threads, device="cpu"):
    import torch

    torch.set_num_threads(threads)
    sys.path.insert(0, str(source.resolve(strict=True)))
    from sophon_swift.modeling_duplexjev import DuplexJevForConditionalGeneration
    from sophon_swift.processing import SophonRealtimeProcessor

    model, loading = DuplexJevForConditionalGeneration.from_pretrained(
        model_dir, local_files_only=True, dtype=torch.bfloat16, device_map={"": device},
        attn_implementation="eager", output_loading_info=True,
    )
    missing = set(loading.get("missing_keys", ()))
    if "language_model.lm_head.weight" in missing and model.language_model.config.tie_word_embeddings:
        if model.get_output_embeddings().weight is not model.get_input_embeddings().weight:
            raise RuntimeError("native language head was not tied to the loaded embedding")
        missing.remove("language_model.lm_head.weight")
    if missing or any(loading.get(key) for key in ("unexpected_keys", "mismatched_keys", "error_msgs")):
        raise RuntimeError(f"incompatible original teacher checkpoint: {loading}")
    if not model.config.audio_full_length:
        raise RuntimeError("this collector expects the full-length 4B native acoustic encoder")
    model.eval()
    return model, SophonRealtimeProcessor.from_pretrained(str(model_dir), config=model.config, local_files_only=True)


def acoustic_features(model, processor, pcm):
    from sophon_swift.modeling_qwen3_asr_encoder import _get_feat_extract_output_lengths

    features = processor.audio_features([np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768])
    features.pop("tokens_per_clip")
    # Match the full-length path in Sophon's native MLX and vLLM engines:
    # ceil(real encoder frames / stack_factor), including the partial chunk.
    lengths = _get_feat_extract_output_lengths(features["audio_lens"], model.audio_tower.n_window)
    stack = model.config.stack_factor
    features["audio_token_len"] = (lengths + stack - 1) // stack
    return features, lengths


def distribution(model, processor, pcm, *, previous_reply='', capture_features=False, projected_capture=None,
                 semantic_capture=None):
    import torch

    with torch.inference_mode():
        features, lengths = acoustic_features(model, processor, pcm)
        count = int(features["audio_token_len"].sum())
        tokenizer = processor.tokenizer
        marker = tokenizer.convert_ids_to_tokens(model.config.audio_token_index)
        question, order = original_question(marker, count, previous_reply)
        prompt = tokenizer.apply_chat_template([{"role": "user", "content": question}], tokenize=False,
                                               add_generation_prompt=True, enable_thinking=False)
        ids = tokenizer.encode(prompt, return_tensors="pt", add_special_tokens=False)
        if int((ids == model.config.audio_token_index).sum()) != count:
            raise RuntimeError("teacher prompt lost its audio embeddings")
        device = model.get_input_embeddings().weight.device
        ids = ids.to(device)
        features = {key: value.to(device) for key, value in features.items()}
        captured = []
        def capture_encoder(_module, _inputs, output):
            captured.append(output.last_hidden_state[0, :int(lengths[0])].to(torch.float16).cpu().numpy())
        hook = model.audio_tower.register_forward_hook(capture_encoder) if capture_features else None
        projector_hook = None
        if projected_capture is not None:
            def capture_projector(_module, _inputs, output):
                projected_capture.append(output[0, :count].detach().cpu())
            projector_hook = model.multi_modal_projector.register_forward_hook(capture_projector)
        semantic_hook = None
        if semantic_capture is not None:
            def capture_semantics(_module, inputs):
                # Capture the exact final native language representation that
                # the original four-way turn question's output head reads.
                semantic_capture.append(inputs[0][0, -1].detach().float().cpu().numpy())
            semantic_hook = model.get_output_embeddings().register_forward_pre_hook(capture_semantics)
        try:
            logits = model(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False,
                           logits_to_keep=1, **features).logits[0, -1].float()
        finally:
            if hook is not None:
                hook.remove()
            if projector_hook is not None:
                projector_hook.remove()
            if semantic_hook is not None:
                semantic_hook.remove()
        # The original server takes the highest log-probability token for each
        # option after stripping leading whitespace, then renormalizes.
        values = []
        for letter in LETTERS:
            candidates = {encoded[0] for spelling in (letter, " " + letter, "\n" + letter)
                          if len(encoded := tokenizer.encode(spelling, add_special_tokens=False)) == 1}
            if not candidates:
                raise RuntimeError(f"teacher tokenizer lacks letter {letter}")
            values.append(logits[list(candidates)].max())
        probabilities = torch.softmax(torch.stack(values), dim=0).tolist()
        return ({LABELS[index]: probability for index, probability in zip(order, probabilities)},
                count, tokenizer.decode([int(logits.argmax())]), captured[0] if captured else None)


class NativeTeacherPolicy:
    """Original native 4B full-length turn decision with the pinned Sophon release schedule."""

    checkpoints = (200, 350, 500, 800, 1300, 2000)
    thresholds = (.95, .85, .7, .5, .35, .25)
    threshold = thresholds[0]

    def __init__(self, model, source, threads, device):
        self.model, self.processor = load_teacher(model, source, threads, device)

    def warmup(self, log):
        # The stock duplex server primes the four-way question on one second
        # of silence three times before the first real session.
        for attempt in range(1, 4):
            started = monotonic()
            self(bytes(RATE * 2))
            log(event="duplex_turn_warmup", attempt=attempt, elapsed_s=monotonic() - started)

    def __call__(self, pcm, *, previous_reply=""):
        return distribution(self.model, self.processor, pcm, previous_reply=previous_reply)[0]

    def threshold_at(self, silence_ms):
        return next((threshold for delay, threshold in reversed(tuple(zip(self.checkpoints, self.thresholds)))
                     if silence_ms >= delay), self.threshold)
