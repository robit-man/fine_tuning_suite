"""Merge independently qualified fitting-only contextual pronunciation teachers."""

from argparse import ArgumentParser
from pathlib import Path

from audit_opening_breath import digest, read_pinned, words, write_json


def load(path):
    return read_pinned(path, digest(path))


def link(source, target, expected):
    source = Path(source)
    if digest(source) != expected:
        raise ValueError(f"Changed training source: {source}")
    target.hardlink_to(source)


def register(root, prior, expanded):
    previous = load(prior / "registration.json")
    capture = load(expanded / "capture/summary.json")
    decision = load(expanded / "lexical/decision.json")
    absolute = load(expanded / "lexical/absolute-audibility.json")
    identity = load(expanded / "speaker.json")
    plan_sha = digest(expanded / "lexical/plan.json")
    if decision["plan_sha256"] != plan_sha or identity["plan_sha256"] != plan_sha:
        raise ValueError("Expanded recognition and voice evidence refer to different PCM plans")
    decisions = {(row["id"], row["arm"]): row for row in decision["rows"]}
    audio = {row["id"]: row for row in absolute["rows"]}
    speaker = {(row["id"], row["arm"]): row for row in identity["rows"]}
    excluded = {tuple(words(row["text"])) for row in previous["rows"]}
    rows = list(previous["rows"])
    data = root / "expanded-source"
    target = root / "expanded-target"
    (data / "mels").mkdir(parents=True, mode=0o700)
    (data / "capture").mkdir(mode=0o700)
    (target / "mels").mkdir(parents=True, mode=0o700)
    voice = load(Path(rows[0]["causal_root"]) / "capture/source.json")
    write_json(data / "capture/source.json", {**voice, "scope": "Actual newly captured causal fitting-only contextual mel and PCM, independent original levels and word evidence.",
               "contextual_rehearsal_capture_sha256": digest(expanded / "capture/summary.json")})
    repairs = 0
    for case in capture["rows"]:
        name = case["id"]
        text = tuple(words(case["text"]))
        if case["partition"] != "fit" or text in excluded:
            raise ValueError("Expanded fit-only corpus overlaps an existing family or held script")
        excluded.add(text)
        base = case["takes"]["causal-both"]
        candidate = case["takes"]["hift-serial"]
        outcome = decisions[name, "hift-serial"]
        candidate_audio = audio[outcome["target"]["name"]]
        voice_score = speaker[name, "hift-serial"]
        if (outcome["source"]["sha256"] != base["sha256"] or outcome["target"]["sha256"] != candidate["sha256"]
                or candidate_audio["sha256"] != candidate["sha256"] or voice_score["target_sha256"] != candidate["sha256"]):
            raise ValueError("Expanded fitting teacher evidence does not match emitted PCM")
        improved = (outcome["word_retained"] and (any(value < 0 for value in outcome["added_edits"])
                    or outcome["final_word_supported"] and not outcome["source_final_word_supported"]))
        clean = candidate_audio["full_scale_samples"] == 0 and candidate_audio["oversampled_peak_dbfs"] <= 0.
        use_teacher = improved and clean and min(voice_score["cam"], voice_score["ecapa"]) >= .99
        chosen = candidate if use_teacher else base
        repairs += int(use_teacher)
        link(base["file"], data / "capture" / f"{name}.wav", base["sha256"])
        link(base["mel"], data / "mels" / f"{name}.npy", base["mel_sha256"])
        link(chosen["mel"], target / "mels" / f"{name}.npy", chosen["mel_sha256"])
        rows.append({"id": name, "name": name, "family": case["family"], "partition": "fit", "text": case["text"],
                     "causal_root": str(data), "causal": {**base, "id": name}, "target_root": str(target),
                     "target": {**chosen, "id": name}, "repair_target": use_teacher,
                     "source_pcm": base["sha256"], "target_pcm": chosen["sha256"],
                     "source_edits": outcome["source_edits"], "target_edits": outcome["target_edits"] if use_teacher else outcome["source_edits"]})
    counts = {part: sum(row["partition"] == part for row in rows) for part in sorted({row["partition"] for row in rows})}
    write_json(root / "registration.json", {"scope": "Existing verified contextual terminal mel training plus additional fitting-only native source pairs. Causal identity rehearsal for all nonadmitted teachers. Preserve original internal and separate families.",
               "previous_registration_sha256": digest(prior / "registration.json"),
               "expanded_words_sha256": digest(expanded / "lexical/evidence.sha256"),
               "expanded_speaker_sha256": digest(expanded / "speaker-evidence.sha256"), "counts": counts,
               "new_repair_targets": repairs, "repair_targets": sum(row["repair_target"] for row in rows), "rows": rows})


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for name in ("root", "prior", "expanded"):
        parser.add_argument("--" + name, required=True, type=Path)
    args = parser.parse_args()
    register(args.root, args.prior, args.expanded)
