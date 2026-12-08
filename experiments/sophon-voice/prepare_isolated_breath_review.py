"""Stage blinded native cue and word boundaries for human listening."""

import argparse
import csv
from pathlib import Path
from random import Random
from shutil import copyfile

from audit_opening_breath import digest, read_pinned, write_json
from replay_isolated_breath import DELAYED, ISOLATED, PLAIN, SHORT, STOCK


ARMS = (STOCK, SHORT, PLAIN, DELAYED, ISOLATED)


def prepare(source, expected, out, key, seed):
    manifest = read_pinned(source, expected)
    if key.resolve().is_relative_to(out.resolve()):
        raise ValueError("keep the arm identity outside the listening directory")
    out.mkdir(mode=0o700)
    (out / "audio").mkdir()
    rng = Random(seed)
    rows = list(manifest["rows"])
    rng.shuffle(rows)
    bindings = []

    page = [
        '<!doctype html><html lang="en"><meta charset="utf-8"><title>Opening sound review</title>',
        '<style>body{max-width:48em;margin:auto;padding:1rem;font:1rem system-ui}'
        'article{border-top:1px solid #999;padding:1rem 0}audio{display:block;width:100%;margin:.4rem 0}'
        'button{margin:.2rem}.time{font-variant-numeric:tabular-nums}</style>',
        '<h1>Opening sound review</h1>',
        '<p>Keep the same playback volume. Record the first word you actually hear, or mark it as missing '
        'or unclear. Mark any audible inhale, gasp, voiced sound, or uncertain opening separately. '
        'Use the audio cursor to read times and save your findings in the <a href="review.csv">worksheet</a>.</p>',
    ]
    fieldnames = ("case", "take", "first_word_status", "first_word_heard", "word_start_s", "word_end_s",
                  "opening_event", "event_start_s", "event_end_s", "naturalness_1_to_5", "notes")
    with (out / "review.csv").open("x", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=fieldnames)
        writer.writeheader()
        for index, row in enumerate(rows, 1):
            case = f"C{index:02d}"
            order = list(ARMS)
            rng.shuffle(order)
            page.append(f'<article><h2>{case}</h2>')
            for slot, arm in enumerate(order, 1):
                entry = row["arms"][arm]
                track = source.parent / entry["file"]
                if digest(track) != entry["sha256"]:
                    raise ValueError(f"changed native review waveform {track.name}")
                take = chr(ord("A") + slot - 1)
                file = f"audio/{case}-{take}.wav"
                copyfile(track, out / file)
                if digest(out / file) != entry["sha256"]:
                    raise ValueError("review file differs from verified source")
                page.append(f'<div><label for="{case}-{take}">Take {take}</label>'
                            f'<audio id="{case}-{take}" controls preload="none" src="{file}"></audio>'
                            f'<output class="time" data-audio="{case}-{take}">0.000 s</output>'
                            f'<button type="button" data-audio="{case}-{take}">Read playback time</button></div>')
                writer.writerow({"case": case, "take": take})
                bindings.append({"case": case, "take": take, "file": file, "sha256": entry["sha256"],
                                 "samples": entry["samples"], "arm": arm, "original_case": row["id"],
                                 "intended_words": row["reference"]})
            page.append("</article>")
    page.append("""<script>
for (const button of document.querySelectorAll("button[data-audio]")) {
    const id = button.dataset.audio;
    const audio = document.getElementById(id);
    const time = button.parentElement.querySelector("output");
    button.addEventListener("click", () => {
        time.textContent = audio.currentTime.toFixed(3) + " s";
    });
}
</script></html>""")
    (out / "index.html").write_text("\n".join(page) + "\n", encoding="utf-8")
    public = [{field: value for field, value in item.items() if field in {"case", "take", "file", "sha256", "samples"}}
              for item in bindings]
    write_json(out / "audio.json", {"recordings": public})
    write_json(key, {"source_sha256": expected, "audio_sha256": digest(out / "audio.json"), "seed": seed, "key": bindings})
    key.chmod(0o600)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "out", "key"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    parser.add_argument("--source-sha256", required=True)
    parser.add_argument("--seed", type=int, default=20261207)
    args = parser.parse_args()
    prepare(args.source, args.source_sha256, args.out, args.key, args.seed)
