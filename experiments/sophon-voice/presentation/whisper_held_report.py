"""Build a presentation manifest for the sealed held whisper comparison."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path


def prepare(run, out, *, capture_date, parakeet=None, identity=None, title="Phosphor held whisper evaluation",
            baseline_label="Previous guarded fit", candidate_label="Expanded guarded fit", compare_guards=False):
    baseline, candidate = ("previous-guard", "balanced-guard") if compare_guards else ("previous", "expanded")
    registration_file = f"{candidate}-registration.json"
    registration_raw = (run / registration_file).read_bytes()
    registration = json.loads(registration_raw)
    source = registration.get("source_inventory")
    human_file = source["path"] if source else "source.json"
    sources, values = {}, {}
    for name, filename in (("comparison", "pilot-decision.json"), ("human", human_file),
                           ("whisper", "native-whisper-score.json")):
        raw = (run / filename).read_bytes()
        sources[name] = {"label": name.capitalize(), "path": filename, "sha256": sha256(raw).hexdigest()}
        values[name] = json.loads(raw)
    if source and sources["human"]["sha256"] != source["sha256"]:
        raise ValueError("The human reference inventory must match the sealed native registration")
    sources["registration"] = {"label": "Registration", "path": registration_file, "sha256": sha256(registration_raw).hexdigest()}
    decision, human, whisper = (values[key] for key in ("comparison", "human", "whisper"))
    enrolled = "voice_transfer" in registration
    voice_label = "reproduced English enrollment" if enrolled else "pinned default clone"
    voice_group = "Held enrolled voice" if enrolled else "Held default clone"
    if compare_guards:
        voice_group = "Development enrolled voice" if enrolled else "Development default clone"
    count = decision["cases"]
    if len(human["rows"]) != count or len(decision["rows"]) != 5 * count or decision["audio_tracks"] != 5 * count:
        raise ValueError("The report requires every selected script and all five unique recordings")
    by_id = {row["id"]: (row, index) for index, row in enumerate(whisper["rows"])}
    if len(by_id) != len(decision["rows"]) or by_id.keys() != {row["id"] for row in decision["rows"]}:
        raise ValueError("The independent transcript receipt must cover every recorded take")

    names = {"stock": "Original neutral", f"{baseline}-half": f"{baseline_label}, half strength",
             f"{baseline}-unit": f"{baseline_label}, strongest setting", f"{candidate}-half": f"{candidate_label}, half strength",
             f"{candidate}-unit": f"{candidate_label}, strongest setting"}
    examples = {}
    for row in decision["rows"]:
        word_row, index = by_id[row["id"]]
        if word_row["input_sha256"] != row["sha256"]:
            raise ValueError("The displayed transcript was decoded from a different recording")
        item = examples.setdefault(row["case"], {"id": row["case"], "reference": row["text"], "tracks": []})
        if item["reference"] != row["text"]:
            raise ValueError("A matched take changed the registered wording")
        item["tracks"].append({"label": names[row["level"]], "path": row["file"], "sha256": row["sha256"],
                               "transcript": {"source": "whisper", "pointer": f"/rows/{index}/transcript"},
                               "transcript_source": "Automatic Whisper transcript"})
    if set(examples) != {row["id"] for row in human["rows"]} or any(len(item["tracks"]) != 5 for item in examples.values()):
        raise ValueError("Each held prompt must preserve its matched stock and four directed takes")

    def pointer(path):
        return {"source": "comparison", "pointer": path}

    def metric(name, detail, baseline, candidate, *, denominator=None, gate=None):
        row = {"group": voice_group, "name": name, "detail": detail,
               "baseline": {"value": pointer(baseline)}, "candidate": {"value": pointer(candidate)}}
        if denominator:
            for arm in ("baseline", "candidate"):
                row[arm]["denominator"] = pointer(denominator)
        if gate:
            row["gate"] = gate
        return row

    inventory = decision["word_totals"]["stock"]
    gates = registration["gates"]
    metrics = [
        metric("Exact neutral audio", "Zero-strength output must preserve the original PCM", "/neutral_exact",
               "/neutral_exact", denominator="/cases", gate={"operator": "=", "target": 1, "display": "Every case"}),
        metric("Ordered strengths", "Voiced fraction falls at both steps", f"/decisions/{baseline}/ordered",
               f"/decisions/{candidate}/ordered", denominator="/cases",
               gate={"operator": ">=", "target": gates["minimum_ordered_case_fraction"], "display": "At least 75%"}),
        metric("Voicing error at the strongest setting", "Distance from the matched human whisper change",
               f"/decisions/{baseline}/voicing_error/unit", f"/decisions/{candidate}/voicing_error/unit",
               gate={"operator": "<", "target": pointer(f"/decisions/{candidate}/voicing_error/stock"), "display": "Below neutral"}),
    ]
    for level, label in (("half", "half strength"), ("unit", "strongest setting")):
        for clock in ("ctc", "whisper"):
            key = f"{clock}_edits"
            target = inventory[key] / inventory["words"] + gates["maximum_added_wer_each_clock_at_each_strength"]
            metrics.append(metric(f"{clock.upper() if clock == 'ctc' else 'Whisper'} word edits at {label}",
                                  f"Neutral has {inventory[key]} edits over {inventory['words']} words",
                                  f"/word_totals/{baseline}-{level}/{key}", f"/word_totals/{candidate}-{level}/{key}",
                                  denominator="/word_totals/stock/words",
                                  gate={"operator": "<=", "target": target, "display": "Within 1.5 points of neutral"}))

    constant = "spectral fit" if compare_guards else "guard"
    methods = [f"Both arms use the same original Talker, {constant}, {voice_label} and scheduled vocoder.",
               "Independent CTC and Whisper word clocks score each synthesized waveform."]
    if parakeet is not None:
        relative = parakeet.resolve(strict=True).relative_to(run.resolve())
        raw = parakeet.read_bytes()
        diagnostic = json.loads(raw)
        expected = {row["id"]: (row["sha256"], row["level"], row["words"]) for row in decision["rows"]}
        observed = {row["id"]: (row["sha256"], row["level"], row["words"]) for row in diagnostic["rows"]}
        if (diagnostic["comparison_sha256"] != sources["comparison"]["sha256"] or observed != expected
                or len(diagnostic["rows"]) != len(expected)):
            raise ValueError("The third recognizer must cover the identical sealed native cohort")
        for level, totals in diagnostic["edits"].items():
            rows = [row for row in diagnostic["rows"] if row["level"] == level]
            if totals["words"] != inventory["words"] or totals["parakeet_edits"] != sum(row["parakeet_edits"] for row in rows):
                raise ValueError("The third recognizer totals disagree with the original denominator or saved transcripts")
        sources["parakeet"] = {"label": "Parakeet diagnostic", "path": str(relative), "sha256": sha256(raw).hexdigest()}

        def parakeet_measure(level):
            return {"value": {"source": "parakeet", "pointer": f"/edits/{level}/parakeet_edits"},
                    "denominator": pointer("/word_totals/stock/words")}

        neutral = diagnostic["edits"]["stock"]["parakeet_edits"]
        for level, label in (("half", "half strength"), ("unit", "strongest setting")):
            metrics.append({"group": "Independent diagnostic", "name": f"Parakeet word edits at {label}",
                            "detail": f"Neutral has {neutral} edits over {inventory['words']} words",
                            "baseline": parakeet_measure(f"{baseline}-{level}"),
                            "candidate": parakeet_measure(f"{candidate}-{level}")})
        methods.append("Parakeet scored the same waveforms after 16 kHz resampling. The registered decision uses the original two recognizers.")

    registered = human["registered_source_pairs"]
    qualifications = [{"name": "Held source coverage", "detail": f"The lexical agreement rule excluded {registered - count} human pairs before synthesis."},
                      {"name": "Release evaluation", "detail": "Cross-provider preference, other voice profiles and calibrated physical interruptions require separate evidence."}]
    if (reuse := whisper.get("reused_identical_inputs")) is not None:
        raw = (run / "native-ctc/summary.json").read_bytes()
        ctc = json.loads(raw)
        ctc_reuse = ctc["reused_identical_inputs"]
        reused = reuse["count"]
        if (ctc_reuse["plan_sha256"] != reuse["plan_sha256"] or ctc_reuse["count"] != reused
                or not 0 <= reused <= decision["audio_tracks"]):
            raise ValueError("Both word clocks must report the same exact-waveform reuse coverage")
        sources["ctc"] = {"label": "CTC word receipt", "path": "native-ctc/summary.json", "sha256": sha256(raw).hexdigest()}
        for clock, label in (("ctc", "CTC"), ("whisper", "Whisper")):
            metrics.append({"name": f"{label} identical inputs reused", "group": voice_group,
                            "detail": "The prior and current word-clock catalogs and original WAV digests matched",
                            "candidate": {"value": {"source": clock, "pointer": "/reused_identical_inputs/count"},
                                          "denominator": pointer("/audio_tracks")}})
        methods.append(f"Both word clocks reused {reused} byte-identical inputs from a sealed comparison and decoded "
                       f"{decision['audio_tracks'] - reused} inputs in this run.")
    if identity is not None:
        relative = identity.resolve(strict=True).relative_to(run.resolve())
        raw = identity.read_bytes()
        speaker = json.loads(raw)
        if (speaker["comparison_sha256"] != sources["comparison"]["sha256"]
                or speaker["source_sha256"] != sources["human"]["sha256"]
                or speaker["native_waveforms"] != decision["audio_tracks"] or speaker["human_waveforms"] != 2 * count
                or len(speaker["rows"]) != count or {row["case"] for row in speaker["rows"]} != examples.keys()):
            raise ValueError("The identity diagnostic must cover the same held native and human recordings")
        sources["identity"] = {"label": "CAM++ speaker diagnostic", "path": str(relative), "sha256": sha256(raw).hexdigest()}
        fields = (("median_paired_stock_cosine", "Neutral match", "Median CAM++ cosine to the matched synthetic neutral take"),
                  ("enrollment_change_from_stock/median_delta", "Enrollment change",
                   "Median within-script CAM++ change from neutral against the baked enrollment"))
        metrics.extend({"group": f"{voice_group} diagnostic", "name": f"{label} at {strength}", "detail": detail,
                        "baseline": {"value": {"source": "identity", "pointer": f"/strengths/{baseline}-{level}/{field}"}},
                        "candidate": {"value": {"source": "identity", "pointer": f"/strengths/{candidate}-{level}/{field}"}}}
                       for level, strength in (("half", "half strength"), ("unit", "strongest setting"))
                       for field, label, detail in fields)
        for actor, calibration in sorted(speaker["human_calibration"].items()):
            qualifications.append({"name": f"Human whisper scorer calibration, {actor}",
                                   "detail": f"Median matched same-actor cosine {calibration['median_cosine']:.3f} over {calibration['pairs']} natural speech pairs."})
        methods.append(f"CAM++ compares the same {decision['audio_tracks']} native WAVs with their paired neutral audio and the baked enrollment. Matched human pairs show the scorer's response to natural whisper.")

    scored_candidate = decision["decisions"][candidate]
    scope = f"Held scripts and actors outside the optimizer. Recorded native Talker rendering with the {voice_label}."
    panel = "held"
    if compare_guards:
        scope = f"Opened scripts outside guard fitting. Recorded native Talker rendering with the {voice_label}."
        panel = "development"
    status = "passed" if scored_candidate["pilot_pass"] else "missed the gate"
    take_summary = f"Scored all {5 * count} native WAVs. {candidate_label} {status} on the {count} {panel} scripts."
    manifest = {"schema": 1, "title": title, "date": capture_date, "scope": scope,
                "summary": take_summary, "arms": {"baseline": baseline_label, "candidate": candidate_label},
                "sources": sources, "metrics": metrics,
                "setup": [{"label": "Source coverage", "value": f"{count} of {registered} human script pairs passed both word clocks"},
                          {"label": "Playback", "value": "Original mono 24 kHz PCM at the recorded level"},
                          {"label": "Strengths", "value": ", ".join(str(value) for value in registration["strengths"].values())}],
                "audio": {"selection": "Every script at every strength for both arms. Neutral is shown once.",
                          "examples": list(examples.values())},
                "method": methods,
                "qualifications": qualifications}
    with out.open("x") as handle:
        json.dump(manifest, handle, indent=2, allow_nan=False)
        handle.write("\n")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--date", required=True)
    parser.add_argument("--title", default="Phosphor held whisper evaluation")
    parser.add_argument("--baseline-label", default="Previous guarded fit")
    parser.add_argument("--candidate-label", default="Expanded guarded fit")
    parser.add_argument("--parakeet", type=Path, help="Verified diagnostic receipt inside the held replay directory")
    parser.add_argument("--identity", type=Path, help="Verified speaker diagnostic inside the held replay directory")
    parser.add_argument("--compare-guards", action="store_true", help="Report the prior and voice-balanced guard comparison")
    args = parser.parse_args()
    prepare(args.run, args.out, capture_date=args.date, parakeet=args.parakeet, identity=args.identity,
            title=args.title, baseline_label=args.baseline_label, candidate_label=args.candidate_label,
            compare_guards=args.compare_guards)
