"""Transfer frozen phrase-ending diagnostics to matched Talker recordings."""

from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
from pathlib import Path

import numpy as np
import soundfile
from audit_opening_breath import digest, read_pinned, words, write_json
from fit_ami_terminal_laughter import trailing_features
from fit_native_endpoint_readout import lexical_end, native_history
from scipy.special import expit
from score_native_endpoint_readout import test_prediction

from training_suite.sophon_speech import MARKUP

EVENTS = {"plain": "none", "terminal-laugh": "laughter", "terminal-sigh": "sigh"}


def index(rows, field):
    result = {row[field]: row for row in rows}
    if len(result) != len(rows):
        raise ValueError(f"Duplicate {field} in sealed inventory")
    return result


def load_source(reference):
    return read_pinned(Path(reference["path"]), reference["sha256"])


def load_weights(reference, receipt, filename):
    path = Path(reference["path"]).with_name(filename)
    if digest(path) != receipt["checkpoint_sha256"]:
        raise ValueError(f"The frozen weights changed: {path.name}")
    with np.load(path, allow_pickle=False) as archive:
        return dict(archive)


def clocks(expected, ctc, whisper, duration):
    timings = {}
    for name, transcript, spans in (
        ("ctc", ctc["decoded"], ctc["word_spans"]),
        ("whisper", whisper["transcript"], whisper["words"]),
    ):
        exact = words(transcript) == expected
        last = lexical_end({"word_spans": spans}, expected) if exact else None
        timings[name] = {
            "exact": exact,
            "end_s": last if last is not None and 0 < last <= duration else None,
        }
    return timings


def contextual_laughter(signal, rate, end, spec, weights):
    if end is None:
        return None
    window, hop = (round(rate * spec[key]) for key in ("window_s", "hop_s"))
    ticks = np.arange(window, len(signal) + 1, hop)
    ticks = ticks[ticks / rate >= end]
    if not ticks.size:
        return None
    inputs = trailing_features(signal, rate, ticks, spec)
    inputs = (inputs - weights["mean"]) / weights["scale"]
    values = expit(inputs @ weights["coef"].T + weights["bias"]).ravel()
    spotted = ticks[values >= weights["threshold"].item()]
    return {
        "maximum": float(values.max()),
        "flagged": bool(len(spotted)),
        "first_crossing_s": float(spotted[0] / rate) if len(spotted) else None,
    }


def score(registration, pin, out):
    plan = read_pinned(registration, pin)
    sources = plan["sources"]
    definition, panel, stock, identity, ctc, whisper, laugh_fit, laugh_spec = (
        load_source(sources[name])
        for name in (
            "definition",
            "panel",
            "stock",
            "identity",
            "ctc",
            "whisper",
            "laugh_fit",
            "laugh_spec",
        )
    )
    if (
        identity["panel_sha256"] != sources["panel"]["sha256"]
        or identity["arm"] != "stock"
        or ctc["input_sha256"] != sources["ctc_catalog"]["sha256"]
        or whisper["catalog_sha256"] != sources["whisper_catalog"]["sha256"]
        or laugh_fit["registration_sha256"] != sources["laugh_spec"]["sha256"]
    ):
        raise ValueError(
            "The readings, word clocks and fitted configuration must match their frozen inputs"
        )
    scripts = index(definition["scripts"], "id")
    if not scripts or set(definition["conditions"]) != EVENTS.keys():
        raise ValueError(
            "The terminal panel must contain matched plain, laughter and sigh readings"
        )
    expected = {
        f"{script['id']}-{condition}": (script, condition, script["text"] + suffix)
        for script in scripts.values()
        for condition, suffix in definition["conditions"].items()
    }
    if panel != [[key, "en", tagged] for key, (_, _, tagged) in expected.items()]:
        raise ValueError("Captured prompts do not match the prospective terminal panel")
    native = index(stock["rows"], "id")
    clock_a, clock_b = index(ctc["rows"], "parent"), index(whisper["rows"], "id")
    if (
        expected.keys() != native.keys()
        or native.keys() != clock_a.keys()
        or native.keys() != clock_b.keys()
    ):
        raise ValueError(
            "The frozen panel and both word clocks must cover the same complete inventory"
        )

    endpoint_modes = {}
    for mode, reference in plan["endpoints"].items():
        report = load_source(reference)
        if report["voice_sha256"] != identity["voice_sha256"]:
            raise ValueError(
                "Endpoint and terminal panel use different Talker conditioning"
            )
        endpoint_modes[mode] = (
            report,
            load_weights(reference, report, "endpoint-readouts.npz"),
        )
    lookaheads = {report["lookahead"] for report, _ in endpoint_modes.values()}
    if len(lookaheads) != 1:
        raise ValueError("Endpoint readouts must use one native lookahead")
    lookahead = lookaheads.pop()
    laughter = load_weights(
        sources["laugh_fit"], laugh_fit, "terminal-laugh-readout.npz"
    )
    if laughter["threshold"].item() != laugh_fit["threshold"]:
        raise ValueError("The laughter threshold no longer matches the calibrated fit")

    rows = []
    directory = Path(sources["stock"]["path"]).parent
    for key, (script, condition, tagged) in expected.items():
        row, a, b = native[key], clock_a[key], clock_b[key]
        path = directory / f"{key}.wav"
        checksum = digest(path)
        if (
            not row["native_replay_exact"]
            or row["tagged_text"] != tagged
            or {
                row["waveform_sha256"],
                row["replay_sha256"],
                a["hash"],
                b["input_sha256"],
            }
            != {checksum}
        ):
            raise ValueError(f"Talker audio or clock bindings disagree for {key}")
        audio, rate = soundfile.read(path, dtype="float32")
        if rate != 24_000 or audio.ndim != 1 or len(audio) != row["replay_samples"]:
            raise ValueError(
                f"Expected the unchanged 24 kHz mono Talker output for {key}"
            )
        duration = len(audio) / rate
        timing = clocks(words(MARKUP.sub("", tagged)), a, b, duration)
        ends = [item["end_s"] for item in timing.values()]
        difference = max(ends) - min(ends) if None not in ends else None
        end = (
            max(ends)
            if difference is not None and difference <= plan["maximum_word_clock_gap_s"]
            else None
        )
        history = native_history(row, path.with_suffix(".safetensors"), lookahead)
        decisions = {
            mode: {
                view: test_prediction(
                    history,
                    duration,
                    end,
                    condition != "plain",
                    weight,
                    view,
                    details["threshold"],
                )
                for view, details in report["views"].items()
            }
            for mode, (report, weight) in endpoint_modes.items()
        }
        rows.append(
            {
                "id": key,
                "condition": condition,
                "text": script["text"],
                "file": str(path),
                "sha256": checksum,
                "duration_s": duration,
                "word_clocks": timing,
                "word_clock_gap_s": difference,
                "guarded_last_word_s": end,
                "guarded_tail_s": duration - end if end is not None else None,
                "endpoint": decisions,
                "contextual_laughter": contextual_laughter(
                    audio, rate, end, laugh_spec, laughter
                ),
            }
        )

    summary = {}
    for condition in EVENTS:
        matched = [row for row in rows if row["condition"] == condition]
        flags = [
            row["contextual_laughter"]
            for row in matched
            if row["contextual_laughter"] is not None
        ]
        summary[condition] = {
            "cases": len(matched),
            "joint_word_clocks": sum(
                row["guarded_last_word_s"] is not None for row in matched
            ),
            "ctc_exact": sum(row["word_clocks"]["ctc"]["exact"] for row in matched),
            "whisper_exact": sum(
                row["word_clocks"]["whisper"]["exact"] for row in matched
            ),
            "laughter_readout_scored": len(flags),
            "laughter_readout_flagged": sum(item["flagged"] for item in flags),
        }
    endpoint_counts = {}
    for mode, (report, _) in endpoint_modes.items():
        endpoint_counts[mode] = {}
        for view in report["views"]:
            counts = Counter()
            for row in rows:
                item = row["endpoint"][mode][view]
                counts["shortened"] += item["shortening_s"] > 0
                for name in (
                    "before_last_word",
                    "unverified_earlier",
                    "terminal_cue_earlier",
                ):
                    counts[name] += item[name]
            endpoint_counts[mode][view] = dict(counts)

    out.mkdir(mode=0o700)
    write_json(
        out / "score.json",
        {
            "scope": "Frozen diagnostic readouts on unmodified Talker audio and latents. Cue intent is registered. Audible identity requires independent review.",
            "registration_sha256": pin,
            "sample_rate_hz": 24_000,
            "voice_sha256": identity["voice_sha256"],
            "cases": len(rows),
            "conditions": summary,
            "endpoint": endpoint_counts,
            "rows": rows,
        },
    )
    ordered = sorted(
        rows, key=lambda row: sha256(f"{pin}/{row['id']}".encode()).digest()
    )
    audio = out / "review-registration.json"
    write_json(
        audio,
        {
            "review": [
                {
                    "parent": row["id"],
                    "speaker": "original-pinned-talker",
                    "fold": "heldout",
                    "annotation": row["text"],
                    "playback": {"file": row["file"], "sha256": row["sha256"]},
                }
                for row in ordered
            ]
        },
    )
    write_json(
        out / "review-proposals.json",
        {
            "registration_sha256": digest(audio),
            "rows": [
                {
                    "recording": row["id"],
                    "fold": "heldout",
                    "status": "listening_candidate",
                    "cue": EVENTS[row["condition"]],
                    "audio_sha256": row["sha256"],
                    "word_protected_gap_s": None,
                    "word_index": None,
                }
                for row in ordered
            ],
        },
    )


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--registration", type=Path, required=True)
    parser.add_argument("--registration-sha256", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    score(args.registration, args.registration_sha256, args.out)
