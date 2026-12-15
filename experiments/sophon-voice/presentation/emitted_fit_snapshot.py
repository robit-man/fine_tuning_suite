"""Publish fixed fitting examples while the original Talker sweep is running."""

from argparse import ArgumentParser
from datetime import datetime, timezone
from pathlib import Path

from audit_opening_breath import digest, read_pinned, write_json
from build_report import build
from native_effort_preview import evidence_source, track_take
from search_native_effort import BASELINE, STRENGTHS, read_asset


def snapshot(run, plan_pin, output):
    if output.exists():
        raise FileExistsError(output)
    root = run.parent
    plan_path = run / "search.json"
    source_path = run / "render/source.json"
    plan = read_pinned(plan_path, plan_pin)
    source_pin = digest(source_path)
    source = read_pinned(source_path, source_pin)
    audit = read_asset(plan["inputs"]["audit"])
    fractions = plan["condition_mixture_fractions"]
    if (plan.get("phase") is not None or plan.get("fitting_duration_guard") is not True
            or plan["optimizer_validation_audio_opened"] is not False or list(STRENGTHS) != plan["strengths"]
            or set(fractions) != set(plan["proposals"]) or fractions[BASELINE] != 0
            or source["search_sha256"] != plan_pin or source["panel_sha256"] != plan["panel_sha256"]
            or source["delivery_panel_sha256"] != plan["delivery_panel_sha256"]
            or source["audit_sha256"] != plan["inputs"]["audit"]["sha256"]
            or source["voice_sha256"] != audit["conditioning"]["sha256"]
            or source["independent_render_phase"] is not True or source["sample_rate_hz"] != 24_000):
        raise ValueError("The fitting snapshot requires the registered default-voice render")

    panel = {key: (language, text) for key, language, text in read_pinned(run / "panel.json", plan["panel_sha256"])}
    chosen = [min((case for case in plan["cases"] if case["style"] == style), key=lambda case: case["id"])
              for style in plan["styles"]]
    ids = {take for case in chosen for arms in case["arms"].values() for take in arms.values()}
    ids.update(case[kind] for case in chosen for kind in ("stock", "zero"))
    captures = {}
    for index, take in enumerate(sorted(ids)):
        path = run / "render" / f"{take}.json"
        row = read_pinned(path, digest(path))
        if (row["id"] != take or (row["language"], row["tagged_text"]) != panel[take]
                or row["native_replay_exact"] is not True or row["replay_sha256"] != row["waveform_sha256"]):
            raise ValueError(f"The original exact replay is required for {take}")
        captures[take] = index, row

    examples = []
    for case in chosen:
        text = panel[case["stock"]][1]
        tracks = [track_take(run, root, captures, case["stock"], "Neutral", text)]
        for arm in plan["proposals"]:
            label = "Prior condition" if arm == BASELINE else f"{fractions[arm]:.0%} mixture"
            for grade in STRENGTHS:
                tracks.append(track_take(run, root, captures, case["arms"][arm][str(grade)],
                                         f"{label} · {grade}% strength", text))
        examples.append({"id": case["style"], "reference": text, "tracks": tracks})
    render_path = root / f"{output.name}-captures.json"
    write_json(render_path, {"rows": [row for _, row in captures.values()], "clips": len(captures),
                             "search_sha256": plan_pin, "renderer_sha256": source_pin})
    neutral_matches = sum(captures[case["stock"]][1]["waveform_sha256"] == captures[case["zero"]][1]["waveform_sha256"]
                          for case in chosen)
    manifest = {
        "schema": 1, "title": "Phosphor graded affect fitting preview", "date": datetime.now(timezone.utc).date().isoformat(),
        "scope": "Original Sophon Talker speech with the pinned default clone on fitting scripts.",
        "summary": f"Listen to {sum(len(example['tracks']) for example in examples)} original-level takes across {len(examples)} directions.",
        "arms": {"baseline": "Prior condition", "candidate": "Fitting mixtures"},
        "setup": [{"label": "Measured route", "value": "Original Talker, E2 and HiFT to 24 kHz PCM"},
                  {"label": "Default voice digest", "value": source["voice_sha256"]}],
        "sources": {"plan": evidence_source(root, plan_path, plan_pin, "Fitting registration"),
                    "render": evidence_source(root, render_path, digest(render_path), "Snapshot capture rows"),
                    "renderer": evidence_source(root, source_path, source_pin, "Original Talker runtime")},
        "metrics": [{"group": "Original PCM", "name": "Exact neutral matches",
                     "detail": "Stock and zero-strength captures in the four preview examples",
                     "candidate": {"value": neutral_matches, "denominator": len(chosen)},
                     "gate": {"operator": "=", "target": 1, "display": "Every preview pair"}},
                    {"group": "Fitting", "name": "Fitting decision",
                     "detail": "Effort, paired human duration, CTC words and Whisper words",
                     "gate": {"operator": "=", "target": 1, "display": "Every registered fitting check"}}],
        "audio": {"selection": "First registered fitting script per direction, with all mixtures and strengths.",
                  "examples": examples},
        "method": ["Each take keeps the original waveform, voice and per-script seed.",
                   "Mixture describes the weight of the expanded condition. Strength describes the requested affect level."],
        "qualifications": [{"name": "Fitting", "detail": "The full fitting decision is pending."},
                           {"name": "Independent qualification", "detail": "Optimizer, development, reserve and provider gates remain open."}],
    }
    manifest_path = root / f"{output.name}-manifest.json"
    write_json(manifest_path, manifest)
    build(manifest_path, output, root)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=lambda value: Path(value).resolve(), required=True)
    parser.add_argument("--plan-pin", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    snapshot(args.run, args.plan_pin, args.out)
