"""Select acoustic repair checkpoints using complete actual PCM and held-in calibration."""

from argparse import ArgumentParser
from pathlib import Path
from statistics import median

from audit_opening_breath import digest, read_pinned, write_json
from score_native_audibility import evaluate


def load(path):
    return read_pinned(path, digest(path))


def select(root):
    plan = load(root / "lexical/plan.json")
    decision = load(root / "lexical/decision.json")
    speaker = load(root / "speaker.json")
    if speaker["plan_sha256"] != digest(root / "lexical/plan.json"):
        raise ValueError("Changed native acoustic speaker evidence")
    abs_by_archive = {}
    for key, item in plan["archives"].items():
        archive = Path(item["root"])
        if digest(archive / "clock-evidence.sha256") != item["pin"]:
            raise ValueError("Original causal archive clocks changed")
        abs_by_archive[key] = {row["id"]: row for row in evaluate(archive)["rows"]}
    absolute = load(root / "lexical/absolute-audibility.json")
    abs_by_archive["new"] = {row["id"]: row for row in absolute["rows"]}
    identity = {(row["id"], row["arm"]): row for row in speaker["rows"]}
    candidates = []
    for arm in sorted({row["arm"] for row in decision["rows"]}):
        scores = {}
        for part in ("fit", "internal-calibration"):
            group = [row for row in decision["rows"] if row["arm"] == arm and row["partition"] == part]
            if not group:
                raise ValueError("Calibration must account for both frozen fitting and internal families")
            valid, improves, repairs, peak_misses, changed = 0, 0, 0, 0, 0
            cams, ecaps = [], []
            for row in group:
                target = row["target"]
                audio = abs_by_archive[target["archive"]][target["name"]]
                voice = identity[row["id"], arm]
                if audio["sha256"] != target["sha256"] or voice["target_sha256"] != target["sha256"]:
                    raise ValueError("Independent audibility or clone decision does not match emitted PCM")
                valid += int(row["word_retained"])
                improved = row["word_retained"] and (any(value < 0 for value in row["added_edits"])
                            or row["final_word_supported"] and not row["source_final_word_supported"])
                improves += int(improved)
                repairs += int(improved and row["repair_target"])
                peak_misses += int(audio["full_scale_samples"] > 0 or audio["oversampled_peak_dbfs"] > 0.)
                changed += int(row["source"]["sha256"] != target["sha256"])
                cams.append(voice["cam"])
                ecaps.append(voice["ecapa"])
            scores[part] = {"count": len(group), "word_retained": valid, "improved": improves, "repair_improved": repairs,
                            "changed": changed, "peak_misses": peak_misses, "median_cam": median(cams), "median_ecapa": median(ecaps)}
        fit, calibration = scores["fit"], scores["internal-calibration"]
        eligible = (all(s["word_retained"] == s["count"] and s["peak_misses"] == 0 and min(s["median_cam"], s["median_ecapa"]) >= .99 for s in scores.values())
                    and fit["repair_improved"] > 0 and calibration["improved"] > 0)
        candidates.append({"epoch": int(arm.removeprefix("epoch-")), "qualified": eligible, "scores": scores})
    admitted = [row for row in candidates if row["qualified"]]
    chosen = min(admitted, key=lambda row: (-row["scores"]["internal-calibration"]["improved"], row["epoch"])) if admitted else None
    write_json(root / "selection.json", {"scope": "Predeclared feasibility gate on actual causal decoded fitting and internal calibration PCM. Preserve absolute independent words, anchors, clipping and clone identity, require an actual fitting repair and at least one independent calibration improvement before separate held review.",
               "fit_sha256": digest(root / "fit.json"), "word_sha256": digest(root / "lexical/evidence.sha256"),
               "speaker_sha256": digest(root / "speaker-evidence.sha256"), "candidates": candidates,
               "selected_epoch": chosen["epoch"] if chosen else None})


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    select(parser.parse_args().root)
