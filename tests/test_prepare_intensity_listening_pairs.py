import csv
from hashlib import sha256
import json
from pathlib import Path

import pytest


EXPERIMENT = Path(__file__).resolve().parents[1] / "experiments" / "phosphor-prism"


def test_blind_adjacent_scores_keep_missing_audio_and_unreturned_ratings(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(EXPERIMENT))
    from prepare_intensity_listening_pairs import prepare, score

    panel = tmp_path / "panel.json"
    lines = {"garden": "I heard the birds.", "library": "I opened the book.", "hallway": "I heard a step."}
    groups = [
        {"id": name, "line": line, "variants": [line, f"[breath] {line}", f"[gasp] {line}"]}
        for name, line in lines.items()
    ]
    panel.write_text(json.dumps(groups))
    renders = tmp_path / "renders.json"
    cases = []
    for group in groups:
        for level, text in zip(("plain", "restrained", "strong"), group["variants"], strict=True):
            identifier = f"{group['id']}-{level}"
            case = {"id": identifier, "line": group["line"], "text": text}
            if identifier == "hallway-strong":
                case["error"] = "render timed out"
            else:
                wav = tmp_path / f"{identifier}.wav"
                wav.write_bytes(("garden-plain" if identifier == "garden-restrained" else identifier).encode())
                case.update(file=wav.name, waveform_sha256=sha256(wav.read_bytes()).hexdigest())
            cases.append(case)
    renders.write_text(json.dumps({"manifest_sha256": sha256(panel.read_bytes()).hexdigest(),
                                  "voice_sha256": "fixture", "cases": cases}))
    output = tmp_path / "review"
    prepare(panel, renders, output, seed=469)
    key_path = output / "private-key.json"
    key = json.loads(key_path.read_text())
    assert key["available_clips"] == 8
    pairs = {pair["pair"]: pair for pair in key["pairs"]}
    sheet = output / "listening/ratings.csv"
    with sheet.open(newline="") as file:
        reader = csv.DictReader(file)
        headers = reader.fieldnames
        rows = list(reader)
    for row in rows:
        assert "stronger" in row and not row["stronger"]
        assert all(not clip or clip.startswith("clip-") for clip in (row["left_clip"], row["right_clip"]))
        pair = pairs[row["pair"]]
        if pair["group"] == "garden":
            row["stronger"] = pair["stronger"] if pair["levels"][0] == "plain" else "tie"
        elif pair["group"] == "hallway" and pair["levels"][0] == "plain":
            row["stronger"] = "right" if pair["stronger"] == "left" else "left"
    with sheet.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=headers)
        writer.writeheader()
        writer.writerows(rows)
    report = score(key_path, [sheet])
    assert report["assigned_comparisons"] == 6
    assert report["counts"] == {"correct": 1, "wrong": 1, "tie": 1, "missing_audio": 1, "missing_rating": 2}
    assert report["accuracy"] == pytest.approx(1 / 6)
    assert not (output / "listening/private-key.json").exists()

    gates = tmp_path / "gates.json"
    gates.write_text(json.dumps({"gates": {"expressiveness": {
        "intensity_levels": 3, "matched_intensity_items_min": 3, "blind_adjacent_ordering_accuracy_min": .5,
    }}}))
    qualification = {"panel": panel, "renders": renders, "gates": gates}
    pending = score(key_path, [], **qualification)
    assert pending["qualification"] == {
        "registered_adjacent_comparisons": 6, "identical_waveform_adjacent_pairs": 1, "ratings_received": 0,
        "possible_final_accuracy": [0, 4 / 6], "threshold": .5, "result": "pending",
    }
    verified = score(key_path, [sheet], **qualification)
    assert verified["counts"]["correct"] == 0
    assert verified["qualification"]["ratings_received"] == 3
    assert verified["qualification"]["possible_final_accuracy"] == [0, 2 / 6]
    assert verified["qualification"]["result"] == "failed"

    clip = next((output / "listening" / "audio").glob("*.wav"))
    original_audio = clip.read_bytes()
    clip.write_bytes(b"substituted audio")
    with pytest.raises(ValueError, match="review audio differs"):
        score(key_path, [sheet], **qualification)
    clip.write_bytes(original_audio)

    original_key = key_path.read_text()
    key["pairs"][0]["stronger"] = "left" if key["pairs"][0]["stronger"] == "right" else "right"
    key_path.write_text(json.dumps(key))
    with pytest.raises(ValueError, match="private key differs"):
        score(key_path, [sheet], **qualification)
    key_path.write_text(original_key)

    rows[0]["left_clip"] = "clip-swapped.wav"
    with sheet.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=headers)
        writer.writeheader()
        writer.writerows(rows)
    with pytest.raises(ValueError, match="clip identity differs"):
        score(key_path, [sheet])
