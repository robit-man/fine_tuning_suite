"""Present the prompted whisper development comparison and its original audio."""

from argparse import ArgumentParser
from datetime import date
from hashlib import sha256
import json
from pathlib import Path

from build_report import pinned


LABELS = {
    "stock": "Original neutral Talker",
    "existing_half": "Existing whisper at half strength",
    "existing_full": "Existing whisper at full strength",
    "student_half": "Existing whisper with correction at half strength",
    "student_full": "Existing whisper with correction at full strength",
    "projected_half": "Speaker projection at half strength",
    "projected_full": "Speaker projection at full strength",
    "projected_norm_half": "Norm-matched speaker projection at half strength",
    "projected_norm_full": "Norm-matched speaker projection at full strength",
}
GROUPS = {"existing": "Existing whisper", "student": "Distilled correction",
          "projected": "Speaker projection", "projected_norm": "Norm-matched speaker projection"}


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def write_json(path, document):
    path.write_text(json.dumps(document, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def read_manifest(path, checksums):
    for entry in checksums.read_text(encoding="utf-8").splitlines():
        expected, original = entry.split(maxsplit=1)
        if Path(original).resolve() == path.resolve():
            return json.loads(pinned(path, expected))
    raise ValueError(f"Missing sealed receipt for {path}")


def pointer(path):
    return {"source": "score", "pointer": path}


def measured(path, denominator):
    return {"value": pointer(path), "denominator": pointer(denominator)}


def metrics(score):
    margin = score["gates"]["maximum_added_wer_each_clock_at_each_strength"]
    for profile in score["decisions"]:
        group = GROUPS[profile]
        field = f"/decisions/{profile}"
        for level in ("half", "full"):
            for clock, label in (("ctc", "CTC"), ("whisper", "Whisper ASR")):
                yield {"name": f"{label} word edits at {level} strength", "group": group,
                       "detail": "Insertions, deletions and substitutions across all matched prompts.",
                       "baseline": measured(f"/totals/stock/{clock}", "/words"),
                       "candidate": measured(f"/totals/{profile}_{level}/{clock}", "/words"),
                       "gate": {"operator": "<=", "target": score["totals"]["stock"][clock] / score["words"] + margin,
                                "display": "Neutral stock plus at most 1.5 percentage points"}}
        yield {"name": "Ordered voicing across the three strengths", "group": group,
               "detail": "Voiced fraction must decrease from neutral to half strength and again at full strength.",
               "candidate": measured(f"{field}/ordered", "/prompts"),
               "gate": {"operator": ">=", "target": score["gates"]["minimum_ordered_case_fraction"],
                        "display": "At least 75% ordered"}}
        yield {"name": "Mean absolute voicing error at full strength", "group": group,
               "detail": "Difference between the native change and the paired human change in voiced fraction.",
               "baseline": {"value": pointer(f"{field}/voicing_error/stock")},
               "candidate": {"value": pointer(f"{field}/voicing_error/full")},
               "gate": {"operator": "<", "target": score["decisions"][profile]["voicing_error"]["stock"],
                        "display": "Lower error than neutral stock"}}


def build(work, manifest, *, transcription_plan=None, transcription_plan_sha256=None):
    result = work / "prompted-decision.json"
    score = read_manifest(result, work / "score-evidence.sha256")
    rendered = read_manifest(work / "rendered.json", work / "native-evidence.sha256")
    if score["render_sha256"] != digest(work / "rendered.json") or manifest.parent != work:
        raise ValueError("Use the sealed evaluation directory for the portable report manifest")
    projection = "projected_norm" in score["decisions"]
    independent = score.get("cohort") == "independent"
    supplemental = projection and independent
    labels = {arm: LABELS[arm] for arm in score["totals"]}
    order = sorted(rendered["rows"], key=lambda row: (row["arms"]["stock"]["samples"], row["id"]))
    indices = [index * (len(order) - 1) // 5 for index in range(6)]
    clips = []
    for index in indices:
        row = order[index]
        tracks = []
        for arm, label in labels.items():
            take = row["arms"][arm]
            audio = (work / take["file"]).resolve(strict=True)
            if not audio.is_relative_to(work.resolve()):
                raise ValueError("Listening audio must stay inside the sealed receipt")
            pinned(audio, take["sha256"])
            tracks.append({"label": label, "path": take["file"], "sha256": take["sha256"]})
        clips.append({"id": row["id"], "reference": row["text"], "tracks": tracks})
    gate = work / "report-decision.json"
    passed = [key for key, value in score["decisions"].items() if value.get("waveform_pass", value.get("development_pass"))]
    decision = {"score_sha256": digest(result), "passed": passed, "any_passed": bool(passed)}
    cohort = "independent" if independent else "development"
    title = ("Phosphor speaker-preserving whisper comparison" if projection
             else f"Phosphor prompted whisper {cohort} comparison")
    if independent:
        recognition = f"Both frozen CPU recognizers independently scored all {len(labels) * score['prompts']} waveforms."
        qualification = (f"Source screening retained {score['source_pairs']} of {score['prescreen_registered_pairs']} paired scripts. "
                         f"Frozen recognition admitted {score['prompts']} across two held readers. "
                         "The waveform decision covers word retention and graded voicing. Blind listening and deployed voice gates require their own results.")
        if supplemental:
            qualification = (f"Frozen recognition admitted {score['prompts']} of {score['source_pairs']} source pairs "
                             "across two held readers. The candidate decision covers word retention, graded voicing and paired "
                             "clone identity at both strengths. Independent listening and live voice need separate evidence.")
    else:
        recognition = (f"Both frozen CPU recognizers scored {(len(labels) - 1) * score['prompts']} additional waveforms "
                       f"and reused the {score['prompts']} bit-exact neutral controls.")
        origin = ("The projection directions come from fitting voices and scripts. " if projection else
                  "Every source script is outside its assigned student fold. ")
        qualification = origin + ("The prompts come from the development inventory. Independent prompted, provider, "
                                  "listening and physical gates are separate.")
    document = {
        "schema": 1, "date": date.today().isoformat(), "title": title,
        "scope": (score["scope"] if projection else
                  "Native Talker generation from text with the pinned default voice and graded whisper controls."),
        "summary": f"The comparison covers {score['prompts']} matched prompts and {score['words']} reference words per arm.",
        "arms": {"baseline": "Original neutral Talker", "candidate": "Graded whisper profiles"},
        "setup": [{"label": "Synthesis", "value": "Original Sophon Talker and HiFT on A100 GPU 1"},
                  {"label": "Waveforms", "value": "Original 24 kHz mono PCM at unity gain"}],
        "method": ["Each arm starts from the same complete text-generated native frames and sample clock.",
                   ("The projection removes the fitted speaker directions from the whispered spectral change. "
                    "The norm-matched profile matches the residual norm within a fixed bound."
                    if projection else "The student uses the native E2 condition and warped mel with causal history. The human recordings contribute only paired voicing references for scoring."),
                   recognition],
        "qualifications": [{"name": f"{cohort.capitalize()} cohort", "detail": qualification}],
        "sources": {"score": {"path": result.name, "sha256": digest(result), "label": "Prompted native score"}},
        "registered_decision": {"source": "decision", "pointer": "/any_passed", "gate_aggregation": "any_group"},
        "metrics": list(metrics(score)),
        "audio": {"selection": "Six evenly spaced original durations, including the shortest and longest prompts. Each example has every arm.", "examples": clips},
    }
    if independent and (supplemental or (work / "identity-evidence.sha256").is_file()):
        path = work / "identity.json"
        identity = read_manifest(path, work / "identity-evidence.sha256")
        if identity["comparison_sha256"] != score["render_sha256"] or identity["case_count"] != score["prompts"]:
            raise ValueError("Identity diagnostic must measure the same independent clips")
        document["sources"]["identity"] = {"path": path.name, "sha256": digest(path), "label": "Paired CPU speaker identity"}
        for profile in score["decisions"]:
            group = GROUPS[profile]
            document["metrics"].append({"name": "Median enrollment similarity at full strength", "group": group,
                "detail": "CAM++ cosine similarity to the pinned clone enrollment.",
                "baseline": {"value": {"source": "identity", "pointer": "/strengths/stock/median_enrollment_cosine"}},
                "candidate": {"value": {"source": "identity", "pointer": f"/strengths/{profile}_full/median_enrollment_cosine"}}})
        if supplemental:
            minimum = identity["clone_gate"]["minimum_median_delta"]
            for metric in document["metrics"]:
                if metric["group"] == GROUPS["existing"]:
                    metric.pop("gate", None)
            for level in ("half", "full"):
                document["metrics"].append({"name": f"Median paired clone similarity change at {level} strength",
                    "group": GROUPS["projected_norm"], "detail": "CAM++ enrollment cosine change from matched neutral stock.",
                    "baseline": {"value": {"source": "identity", "pointer":
                        f"/strengths/existing_{level}/enrollment_change_from_stock/median_delta"}},
                    "candidate": {"value": {"source": "identity", "pointer": f"/clone_gate/from_stock/projected_norm_{level}"}},
                    "gate": {"operator": ">=", "target": minimum, "display": "Registered minimum paired similarity change"}})
            decision["identity_sha256"] = digest(path)
            decision["candidate_pass"] = "projected_norm" in passed and identity["clone_gate"]["pass"]
            document["registered_decision"].update(pointer="/candidate_pass", gate_aggregation="all")
    if projection and not independent and (work / "identity-development.sha256").is_file():
        path = work / "identity-development.json"
        identity = read_manifest(path, work / "identity-development.sha256")
        if identity["render_sha256"] != score["render_sha256"] or identity["score_sha256"] != digest(result):
            raise ValueError("The development identity diagnostic must cover the same projection comparison")
        document["sources"]["identity"] = {"path": path.name, "sha256": digest(path), "label": "Paired CPU speaker identity"}
        for profile in score["decisions"]:
            for level in ("half", "full"):
                document["metrics"].append({"name": f"Median enrollment change at {level} strength", "group": GROUPS[profile],
                    "detail": "Paired CAM++ cosine difference from the original neutral waveform.",
                    "candidate": {"value": {"source": "identity", "pointer": f"/summary/{profile}_{level}/median_delta"}}})
    diagnostic_dir = work / "independent-word-diagnostic"
    if (diagnostic_dir / "evidence.sha256").is_file():
        diagnostic_path = diagnostic_dir / "word-attribution.json"
        diagnostic = read_manifest(diagnostic_path, diagnostic_dir / "evidence.sha256")
        if (diagnostic["comparison_sha256"] != digest(result) or diagnostic["cases"] != score["prompts"]
                or diagnostic["tracks"] != score["prompts"] * len(labels)
                or diagnostic["edits"].keys() != labels.keys()
                or any(entry["words"] != score["words"] for entry in diagnostic["edits"].values())):
            raise ValueError("The diagnostic recognizer must cover the complete scored native comparison")
        document["sources"]["diagnostic"] = {"path": str(diagnostic_path.relative_to(work)),
                                              "sha256": digest(diagnostic_path), "label": "Parakeet word diagnostic"}
        document["method"].append("Parakeet independently decoded every original waveform after 16 kHz resampling. "
                                  "The registered word gate uses CTC and Whisper ASR.")

        def parakeet(arm):
            return {"value": {"source": "diagnostic", "pointer": f"/edits/{arm}/parakeet_edits"},
                    "denominator": pointer("/words")}

        for profile in score["decisions"]:
            for level in ("half", "full"):
                document["metrics"].append({"name": f"Parakeet word edits at {level} strength",
                    "group": GROUPS[profile], "detail": "Independent diagnostic on the same pinned PCM.",
                    "baseline": parakeet("stock"), "candidate": parakeet(f"{profile}_{level}")})
    if independent and (work / "blind-review-receipt.json").is_file():
        review = work / "blind-review-receipt.json"
        document["listening_reviews"] = [{"id": "prompted-whisper-blind", "title": "Blind whisper comparison",
            "description": "Compare the two profiles for naturalness and requested strength at the original playback level.",
            "directory": "reviewers", "receipt": {"path": review.name, "sha256": digest(review)}}]
    if transcription_plan is not None:
        plan = json.loads(pinned(transcription_plan, transcription_plan_sha256))
        if (plan["score_sha256"] != digest(result) or plan["cases"] != score["prompts"]
                or plan["tracks"] != score["prompts"] * len(labels) or len(plan["reviews"]) != len(labels)):
            raise ValueError("Use the transcription plan for the complete prompted comparison")
        document.setdefault("listening_reviews", []).extend(plan["reviews"])
    write_json(gate, decision)
    document["sources"]["decision"] = {"path": gate.name, "sha256": digest(gate), "label": "Registered component decision"}
    write_json(manifest, document)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--transcription-plan", type=Path)
    parser.add_argument("--transcription-plan-sha256")
    arguments = parser.parse_args()
    if bool(arguments.transcription_plan) != bool(arguments.transcription_plan_sha256):
        parser.error("provide the transcription plan and its SHA-256 together")
    build(arguments.run, arguments.out, transcription_plan=arguments.transcription_plan,
          transcription_plan_sha256=arguments.transcription_plan_sha256)
