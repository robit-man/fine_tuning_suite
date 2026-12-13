"""Admit screened caller pairs and verify native acoustic preference supervision."""

from collections import Counter, defaultdict
from hashlib import sha256
from inspect import getfile
import json
from pathlib import Path
import re
from threading import Event

from fit_ornith_speech_acts import read_rows
from score_tool_horizon import load_audio_inventory
from tool_horizon_recording import file_sha
from training_suite.models.qwen4_audio_backplane import expand_audio_tokens


def number_normalized_tokens(text, normalize_numbers):
    hyphenated_words = re.sub(r"(?<=[a-z])[-‐‑](?=[a-z])", " ", text.casefold())
    phrase = re.sub(r"[.,!?;:](?!\d)", " ", hyphenated_words)
    return re.findall(r"[a-z]+|[+-]?\d+(?:[.,]\d+)*", normalize_numbers(phrase))


def admit_callers(pairs, manifest, audio, screen):
    from transformers.models.whisper.english_normalizer import EnglishNumberNormalizer

    audio_path = audio / "manifest.json"
    audio_manifest = json.loads(audio_path.read_text())
    seal_path = screen / "sealed.json"
    seal = json.loads(seal_path.read_text())
    if (audio_manifest["sample_rate_hz"] != 16000
            or audio_manifest["source_sha256"] != manifest["caller_prompts_sha256"]
            or seal["cases_sha256"] != manifest["caller_screen_cases_sha256"]
            or seal["audio_manifest_sha256"] != file_sha(audio_path)
            or seal["attempted"] != len(pairs) or seal.get("lexical_only") is not True):
        raise ValueError("caller audio and word observations must match the sealed preference pack")

    cases = [{"id": row["id"], "turns": [{"prompt": row["caller_request"]}]} for row in pairs]
    inventory = load_audio_inventory(cases, audio_path)
    observations = {row["id"]: row for row in read_rows(screen / "observations.jsonl", seal["observations_sha256"])}
    if observations.keys() != inventory.keys():
        raise ValueError("caller word observations must cover every registered preference")

    groups = defaultdict(list)
    counts = Counter()
    clips = {}
    numbers = EnglishNumberNormalizer()
    for pair in pairs:
        identity = pair["id"]
        clip, = inventory[identity]["utterances"]
        observation = observations[identity]
        if any(observation[key] != clip[key] for key in ("prompt_sha256", "pcm_sha256")):
            raise ValueError(f"caller word screen observed the wrong audio: {identity}")
        groups[pair["group"]].append(pair)
        counts["registered"] += 1
        if clip["pcm_sha256"]:
            counts["rendered"] += 1
            if observation["strict_tokens_match"] is True:
                counts["strict_words"] += 1
            if number_normalized_tokens(observation["transcript"], numbers) == number_normalized_tokens(pair["caller_request"], numbers):
                clips[identity] = clip
                counts["number_normalized_words"] += 1

    admitted = []
    for group, members in groups.items():
        if len(members) != 2 or {row["preferred_intent"] for row in members} != {"action", "non_action"}:
            raise ValueError(f"expected two opposite caller intents for {group}")
        if len({row["split"] for row in members}) != 1:
            raise ValueError(f"caller intents cross partitions: {group}")
        if all(row["id"] in clips for row in members):
            admitted.extend({**row, "caller_recording": clips[row["id"]]} for row in members)
    if len({row["caller_recording"]["pcm_sha256"] for row in admitted}) != len(admitted):
        raise ValueError("admitted caller audio is reused across intent cases")
    counts["admitted"] = len(admitted)
    return admitted, {"audio_manifest_sha256": file_sha(audio_path), "screen_sha256": file_sha(seal_path),
                      "number_normalizer_sha256": file_sha(Path(getfile(EnglishNumberNormalizer))),
                      "word_screen_counts": dict(counts),
                      "admitted_by_split": dict(Counter(row["split"] for row in admitted))}


def acoustic_targets(backplane, embed_pcm, audio, pairs, targets, max_samples):
    import torch

    from fit_prism_receipt_adapter import cache_acoustic_target

    prepared = {}
    for done, pair in enumerate(pairs, 1):
        recording = pair["caller_recording"]
        pcm = (audio / f"{recording['prompt_sha256']}.pcm").read_bytes()
        if (len(pcm) != 2 * recording["samples"] or not 0 < recording["samples"] <= max_samples
                or sha256(pcm).hexdigest() != recording["pcm_sha256"]):
            raise ValueError(f"caller PCM changed or exceeds the native microphone limit: {pair['id']}")
        media = embed_pcm(pcm, Event())
        if media is None:
            raise ValueError(f"native audio encoder returned no projected rows: {pair['id']}")
        with torch.no_grad():
            for side, row in zip(("chosen", "rejected"), targets[pair["id"]], strict=True):
                packed = backplane.pack(pair["acoustic_history"], media, tools=pair["tools"], response=pair[side]["message"])
                prepared[row["id"]] = cache_acoustic_target(public_acoustic_target(backplane.audio_token_id, packed, row))
        print(json.dumps({"phase": "acoustic_pack", "done": done, "total": len(pairs)}), flush=True)
    return prepared


def public_acoustic_target(marker, packed, row):
    """Check the live codec's IDs and keep labels on the same public tokens as text."""
    from dataclasses import replace

    expected = row["input_ids"]
    labels = packed.labels[0].tolist()
    ids = packed.input_ids[0].tolist()
    marker_count = ids.count(marker)
    expanded, positions = expand_audio_tokens(expected, marker, [range(marker_count)])
    public_start = row["assistant_target_start"] + len(positions) - 1
    if (not positions or ids[:len(expanded)] != expanded or labels[public_start:len(expanded)] != expanded[public_start:]
            or any(label != -100 for label in labels[len(expanded):])):
        raise ValueError(f"live acoustic packing changed the public preference target: {row['id']}")
    masked = packed.labels[:, :len(expanded)].clone()
    masked[:, :public_start] = -100
    return replace(packed, input_ids=packed.input_ids[:, :len(expanded)], labels=masked,
                   inputs_embeds=packed.inputs_embeds[:, :len(expanded)])
