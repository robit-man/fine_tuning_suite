import asyncio
from contextlib import asynccontextmanager
from hashlib import sha256
from importlib import util
import json
import os
from pathlib import Path
import sys
import tarfile
from types import SimpleNamespace
import wave

import pytest


def report_builder():
    script = Path(__file__).resolve().parents[1] / "experiments/sophon-voice/presentation/build_report.py"
    spec = util.spec_from_file_location("voice_evaluation_report", script)
    module = util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.build


def live_lab(monkeypatch):
    script = Path(__file__).resolve().parents[1] / "experiments/sophon-voice/presentation/serve_lab.py"
    monkeypatch.syspath_prepend(str(script.parent))
    spec = util.spec_from_file_location("voice_evaluation_lab", script)
    module = util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_fitting_effort_preview_binds_original_replay_and_keeps_waveform_gate_pending(tmp_path, monkeypatch):
    scripts = Path(__file__).resolve().parents[1] / "experiments/sophon-voice"
    monkeypatch.syspath_prepend(str(scripts))
    monkeypatch.syspath_prepend(str(scripts / "presentation"))
    from emitted_fit_snapshot import snapshot
    from native_effort_preview import add_scores, add_search_scores, preview, search_preview

    def store(path, value):
        data = json.dumps(value).encode()
        path.write_bytes(data)
        return sha256(data).hexdigest()

    run = tmp_path / "review"
    render = run / "render"
    render.mkdir(parents=True)
    fit = tmp_path / "fit.json"
    fit_pin = store(fit, {"best": {"styles": ["anger"], "condition_sha256": "condition"},
                          "optimizer_validation_audio_opened": False, "voice_sha256": "voice", "audit_sha256": "audit",
                          "fitting_envelope": {"anger": {"accepted": True}}})
    strengths = [50, 100, 150]
    arms = {arm: {str(level): f"{arm}-{level}" for level in strengths} for arm in ("guarded", "selected")}
    takes = ["stock", "zero", *(take for group in arms.values() for take in group.values())]
    cases = [{"id": "fitting-01", "style": "anger", "stock": "stock", "zero": "zero", "arms": arms}]
    plan_pin = store(run / "search.json", {"cases": cases, "trials": dict.fromkeys(takes), "batch_fit_sha256": fit_pin,
                                          "optimizer_validation_audio_opened": False, "declared_changed_styles": ["anger"],
                                          "proposals": list(arms), "strengths": strengths,
                                          "delivery_panel_sha256": "delivery", "panel_sha256": "panel"})
    source_pin = store(render / "source.json", {"search_sha256": plan_pin, "voice_sha256": "voice", "audit_sha256": "audit",
                                               "delivery_panel_sha256": "delivery", "panel_sha256": "panel",
                                               "independent_render_phase": True, "sample_rate_hz": 24000})
    rows = []
    for index, take in enumerate(takes):
        path = render / f"{take}.wav"
        with wave.open(str(path), "wb") as output:
            output.setparams((1, 2, 24000, 0, "NONE", "not compressed"))
            output.writeframes(bytes((index if index > 1 else 0, 0)) * 240)
        raw = path.read_bytes()
        checksum = sha256(raw).hexdigest()
        (render / f"{take}-replay.wav").write_bytes(raw)
        rows.append({"id": take, "tagged_text": "The fitting line.", "waveform_sha256": checksum,
                     "replay_sha256": checksum, "native_replay_exact": True})
    render_pin = store(render / "summary.json", {"rows": rows, **dict.fromkeys(("planned", "completed", "replay_exact"), len(rows))})

    spec = preview(run, tmp_path, fit, plan_pin, render_pin, source_pin)
    manifest = tmp_path / "manifest.json"
    store(manifest, spec)
    out = tmp_path / "report"
    report_builder()(manifest, out, tmp_path)
    report = json.loads((out / "results.json").read_text())
    assert report["verdict"] == "pending"
    assert [metric["status"] for metric in report["metrics"]] == ["pass", "pending"]
    assert len(report["examples"][0]["tracks"]) == 7
    acoustic = {"search_sha256": plan_pin, "render_sha256": render_pin, "candidate_clips_to_transcribe": 0,
                "by_style": {"anger": {"guarded": {"ordered": 2, "steps": 3, "unit_mae_db": 1.},
                                       "selected": {"ordered": 1, "steps": 3, "unit_mae_db": 1.5}}}}
    acoustic_pin = store(run / "acoustic.json", acoustic)
    decision_pin = store(run / "fitting-decision.json", {"search_sha256": plan_pin, "acoustic_sha256": acoustic_pin,
                                                         "updated_styles": [], "lexical": {"anger": {}}})
    add_scores(spec, run, tmp_path, plan_pin, render_pin, acoustic_pin, decision_pin)
    store(manifest, spec)
    scored = tmp_path / "scored"
    report_builder()(manifest, scored, tmp_path)
    scored_report = json.loads((scored / "results.json").read_text())
    assert scored_report["verdict"] == "miss"
    assert scored_report["metrics"][-1]["name"] == "Fitting waveform selection"
    assert "admitted no direction" in scored_report["qualifications"][0]["detail"]
    (render / "guarded-50-replay.wav").write_bytes(b"changed")
    with pytest.raises(ValueError, match="exact replay changed"):
        preview(run, tmp_path, fit, plan_pin, render_pin, source_pin)
    (render / "guarded-50-replay.wav").write_bytes((render / "guarded-50.wav").read_bytes())
    plan = json.loads((run / "search.json").read_text())
    plan.update(styles=["anger"], inputs={"audit": {"sha256": "audit"}})
    plan["proposals"].append("alternate")
    plan["cases"][0]["arms"]["alternate"] = {str(level): f"selected-{200 - level}" for level in strengths}
    plan_pin = store(run / "search.json", plan)
    renderer = json.loads((render / "source.json").read_text())
    source_pin = store(render / "source.json", renderer | {"search_sha256": plan_pin})
    spec, compared = search_preview(run, tmp_path, plan_pin, render_pin, source_pin)
    assert compared == {"anger": ["selected", "alternate"]}
    assert len(spec["audio"]["examples"][0]["tracks"]) == 10

    (run / "ctc").mkdir()
    word_files = {"ctc": run / "ctc/summary.json", "whisper": run / "whisper.json"}
    word_pins = {clock: store(path, {"rows": [{}]}) for clock, path in word_files.items()}
    lexical = {
        arm: {"word_clocks": {clock: {str(level): {
            "baseline_edits": 0, "trial_edits": int(arm == "alternate" and level == 150), "words": 4,
        } for level in strengths} for clock in word_files}}
        for arm in compared["anger"]
    }
    acoustic.update(search_sha256=plan_pin, shortlist=compared, candidate_clips_to_transcribe=1)
    acoustic["by_style"]["anger"].update({
        arm: {"ordered": 3, "steps": 3, "unit_mae_db": .9} for arm in compared["anger"]
    })
    acoustic_pin = store(run / "acoustic.json", acoustic)
    decision_pin = store(run / "fitting-decision.json", {
        "search_sha256": plan_pin, "acoustic_sha256": acoustic_pin, "updated_styles": ["anger"],
        "lexical": {"anger": lexical}, "word_receipts": word_pins,
    })
    add_search_scores(spec, compared, run, tmp_path, plan_pin, render_pin, acoustic_pin, decision_pin, tmp_path / "verdict.json")
    store(manifest, spec)
    search_out = tmp_path / "search-report"
    report_builder()(manifest, search_out, tmp_path)
    result = json.loads((search_out / "results.json").read_text())
    assert result["verdict"] == "pass"
    assert [(metric["group"], metric["name"]) for metric in result["metrics"] if metric["status"] == "miss"] == [
        ("Anger · alternate", "CTC word edits at 150%"), ("Anger · alternate", "WHISPER word edits at 150%")]

    audit = tmp_path / "audit.json"
    audit_pin = store(audit, {"conditioning": {"sha256": "voice"}})
    panel_pin = store(run / "panel.json", [[take, "en", "The fitting line."] for take in takes])
    plan.update(fitting_duration_guard=True, panel_sha256=panel_pin,
                condition_mixture_fractions={"guarded": 0, "selected": .25, "alternate": .5},
                inputs={"audit": {"path": str(audit), "sha256": audit_pin}})
    plan_pin = store(run / "search.json", plan)
    store(render / "source.json", renderer | {"search_sha256": plan_pin, "panel_sha256": panel_pin,
                                             "audit_sha256": audit_pin})
    for row in rows:
        store(render / f"{row['id']}.json", row | {"language": "en"})
    archived = tmp_path / "snapshot"
    snapshot(run, plan_pin, archived)
    report = json.loads((archived / "results.json").read_text())
    assert report["verdict"] == "pending"
    assert len(report["examples"][0]["tracks"]) == 10
    (render / "guarded-50-replay.wav").write_bytes(b"changed")
    with pytest.raises(ValueError, match="exact replay changed"):
        snapshot(run, plan_pin, tmp_path / "tampered")


def test_emitted_fit_report_keeps_duration_rejections_in_the_results(monkeypatch):
    scripts = Path(__file__).resolve().parents[1] / "experiments/sophon-voice"
    monkeypatch.syspath_prepend(str(scripts))
    monkeypatch.syspath_prepend(str(scripts / "presentation"))
    from emitted_fit_report import add_duration_gates
    from search_native_effort import SELECTION

    stats = {"guarded": {"ordered": 1, "steps": 3, "unit_mae_db": 2.},
             "half": {"ordered": 2, "steps": 3, "unit_mae_db": 1.}}
    acoustic = {"zero_misses": [], "by_style": {"sadness": stats}, "shortlist": {"sadness": []},
                "duration_misses": {"sadness": {"guarded": [], "half": [{"id": "line", "grade": 150}]}}}
    report = {"metrics": []}
    plan = {"selection": SELECTION}
    add_duration_gates(report, plan, acoustic, {"sadness": ["half"]})
    assert report["metrics"][0]["candidate"] == {"value": 1, "denominator": 3}
    acoustic["shortlist"]["sadness"].append("half")
    with pytest.raises(ValueError, match="registered effort and duration gates"):
        add_duration_gates(report, plan, acoustic, {"sadness": ["half"]})


def test_held_effort_report_preserves_word_results_when_acoustic_gate_fails(tmp_path, monkeypatch):
    scripts = Path(__file__).resolve().parents[1] / "experiments/sophon-voice"
    monkeypatch.syspath_prepend(str(scripts))
    monkeypatch.syspath_prepend(str(scripts / "presentation"))
    from native_effort_held_report import add_scores

    def store(path, value):
        data = json.dumps(value).encode()
        path.write_bytes(data)
        return sha256(data).hexdigest()

    held = tmp_path / "held"
    (held / "ctc").mkdir(parents=True)
    clocks = {name: {str(grade): {"baseline_edits": 1, "trial_edits": 1, "words": 5}
                     for grade in (50, 100, 150)}
              for name in ("ctc", "whisper")}
    receipts = {"ctc": store(held / "ctc/summary.json", {"rows": [{}]}),
                "whisper": store(held / "whisper.json", {"rows": [{}]})}
    acoustic_pin = store(held / "acoustic.json", {
        "search_sha256": "plan", "render_sha256": "render", "candidate_clips_to_transcribe": 1,
        "shortlist": {"happiness": []},
        "by_style": {"happiness": {"guarded": {"ordered": 2, "steps": 3, "unit_mae_db": 2.},
                                   "selected": {"ordered": 1, "steps": 3, "unit_mae_db": 2.}}},
    })
    decision_pin = store(held / "validation-decision.json", {
        "search_sha256": "plan", "acoustic_sha256": acoustic_pin, "changed_styles": ["happiness"],
        "gates": {"zero_pcm": True, "effort": False, "ctc_words": True, "whisper_words": True},
        "word_receipts": receipts, "lexical": {"happiness": {"selected": {"word_clocks": clocks}}},
        "passed_optimizer_validation": False,
    })
    report = {"schema": 1, "title": "Held", "date": "2026-12-14", "scope": "Held optimizer", "summary": "42 pairs.",
              "arms": {"baseline": "Guarded", "candidate": "Fixed"}, "setup": [], "method": [], "sources": {},
              "qualifications": [{"name": "Held", "detail": "Pending"}],
              "audio": {"selection": "Example", "examples": [{"id": "happiness", "reference": "Words", "tracks": []}]},
              "metrics": [{"group": "Held", "name": "Exact neutral", "detail": "Matched",
                           "candidate": {"value": 1}, "gate": {"operator": "=", "target": 1, "display": "Exact"}},
                          {"group": "Held", "name": "Pending", "detail": "Unscored"}]}
    add_scores(report, held, tmp_path, "plan", "render", acoustic_pin, decision_pin)
    manifest = tmp_path / "manifest.json"
    store(manifest, report)
    output = tmp_path / "report"
    report_builder()(manifest, output, tmp_path)
    result = json.loads((output / "results.json").read_text())
    assert result["verdict"] == "miss"
    assert result["registered_decision"]["passed"] is False
    assert [row["status"] for row in result["metrics"] if "word edits" in row["name"]] == ["pass"] * 6
    assert next(row for row in result["metrics"] if row["name"] == "Effort gate")["status"] == "miss"


def test_graded_recording_packet_assembles_only_complete_reader_groups(tmp_path, monkeypatch):
    voice_scripts = Path(__file__).resolve().parents[1] / "experiments/sophon-voice"
    monkeypatch.syspath_prepend(str(voice_scripts))
    monkeypatch.syspath_prepend(str(voice_scripts / "presentation"))
    from prepare_graded_affect_reads import register, stage
    from prepare_recording_packet import prepare
    from training_suite.training.sophon_voice.graded_readings import PROTOCOL, TAKES

    def digest(path):
        return sha256(path.read_bytes()).hexdigest()

    prompts = voice_scripts / "graded_affect_prompts.json"
    registration = tmp_path / "registration.json"
    register(SimpleNamespace(prompts=prompts, prompts_sha256=digest(prompts), out=registration))
    pin = digest(registration)
    packet = tmp_path / "packet"
    prepare(registration, pin, packet)
    spec = json.loads((packet / "registration.json").read_text())
    assert spec["protocol"] == PROTOCOL and tuple(spec["take_guidance"]) == TAKES
    assert len(spec["cases"]) == 32

    example = spec["cases"][0]["id"]
    held = next(row["id"] for row in spec["cases"] if row["split"] == "dev")
    recordings = []
    for index, (case, reader, take) in enumerate([
        *((example, "reader-one", take) for take in TAKES),
        (held, "reader-two", "neutral"),
    ], 1):
        clip = tmp_path / f"fixture-{index}.wav"
        with wave.open(str(clip), "wb") as output:
            output.setparams((1, 2, 24_000, 0, "NONE", "not compressed"))
            output.writeframes((index.to_bytes(2, "little") + b"\0\0") * 36_000)
        recordings.append({"case": case, "reader": reader, "take": take, "path": f"audio/{case}-{take}.wav",
                           "sample_rate_hz": 24_000, "sha256": digest(clip)})
    capture = tmp_path / "capture.json"
    archive = tmp_path / "readings.tar"

    def return_readings():
        capture.write_text(json.dumps({"protocol": PROTOCOL, "registration_sha256": pin, "recordings": recordings}))
        with tarfile.open(archive, "w") as tar:
            tar.add(capture, arcname="capture.json")
            for index, row in enumerate(recordings, 1):
                tar.add(tmp_path / f"fixture-{index}.wav", arcname=row["path"])

    return_readings()
    staged = tmp_path / "staged"
    stage(SimpleNamespace(registration=registration, registration_sha256=pin,
                          archive=[(archive, digest(archive))], out=staged))
    manifest = json.loads((staged / "manifest.json").read_text())
    assert list(manifest["groups"][0]["takes"]) == list(TAKES)
    assert manifest["complete_by_group_and_style"]["train/anger"] == 1
    assert len(manifest["review"]) == 4
    assert manifest["omissions"] == [{"case": held, "reader": "reader-two",
                                      "missing_or_invalid_takes": ["subtle", "clear", "strong"]}]
    assert all(digest(staged / row["playback"]["file"]) == row["playback"]["sha256"] for row in manifest["review"])
    assert all(digest(staged / row["original_playback"]["file"]) == row["source_sha256"] for row in manifest["review"])
    catalog = json.loads((staged / "whisper-catalog.json").read_text())
    assert [row["id"] for row in catalog["cases"]] == [row["parent"] for row in manifest["review"]]

    recordings[-1]["reader"] = "reader-one"
    return_readings()
    mixed = tmp_path / "mixed"
    with pytest.raises(ValueError, match="cannot appear in both groups"):
        stage(SimpleNamespace(registration=registration, registration_sha256=pin,
                              archive=[(archive, digest(archive))], out=mixed))
    assert not mixed.exists()


def test_mead_references_require_matching_words_across_archive_indices(tmp_path, monkeypatch):
    from io import BytesIO
    from zipfile import ZipFile

    voice_scripts = Path(__file__).resolve().parents[1] / "experiments/sophon-voice"
    monkeypatch.syspath_prepend(str(voice_scripts))
    from prepare_mead_affect_references import score, stage

    def digest(path):
        return sha256(path.read_bytes()).hexdigest()

    def receipt(name, data):
        path = tmp_path / name
        path.write_text(json.dumps(data))
        return path

    source = tmp_path / "fixture.zip"
    identities = ("M003_neu_1_034", "M003_ang_3_026", "M003_hap_3_024", "M003_hap_2_024")
    with ZipFile(source, "w") as archive:
        for index, identity in enumerate(identities, 1):
            raw = BytesIO()
            with wave.open(raw, "wb") as target:
                target.setparams((1, 2, 16_000, 0, "NONE", "not compressed"))
                target.writeframes(index.to_bytes(2, "little") * 160)
            archive.writestr(f"wav_16000/{identity}.wav", raw.getvalue())
    staged = tmp_path / "staged"
    stage(SimpleNamespace(archive=source, archive_sha256=digest(source), out=staged))
    takes = staged / "takes.json"
    rows = json.loads(takes.read_text())["rows"]
    assert [row["id"] for row in rows] == list(identities[:3])
    text = "The lamp is on."
    other_scripts = [f"Fixture sentence {word}" for word in "amber bridge cedar cloud dune fern gate hill lake reed stone wind".split()]
    scripts = receipt("scripts.json", {"sentences": [text, *other_scripts]})
    ctc = receipt("ctc.json", {
        "input_sha256": digest(staged / "ctc.json"),
        "rows": [{"parent": row["id"], "hash": row["sha256"], "decoded": text} for row in rows],
    })
    whisper = receipt("whisper.json", {
        "catalog_sha256": digest(staged / "whisper.json"),
        "rows": [{"id": row["id"], "input_sha256": row["sha256"],
                  "transcript": "The map is on." if row["style"] == "happiness" else text} for row in rows],
    })
    out = tmp_path / "pairs.json"
    score(SimpleNamespace(input=staged, takes_sha256=digest(takes), scripts=scripts, scripts_sha256=digest(scripts),
                           ctc=ctc, ctc_sha256=digest(ctc), whisper=whisper, whisper_sha256=digest(whisper), out=out))
    pairs = json.loads(out.read_text())
    assert pairs["pairs_by_style"] == {"anger": 1}
    assert pairs["pairs"][0]["neutral"]["id"] == identities[0]
    assert pairs["pairs"][0]["directed"]["id"] == identities[1]
    assert [row["id"] for row in pairs["unmatched_text"]] == [identities[2]]


def test_graded_affect_review_admits_only_supported_adjacent_steps(tmp_path, monkeypatch):
    import csv

    voice_scripts = Path(__file__).resolve().parents[1] / "experiments/sophon-voice"
    monkeypatch.syspath_prepend(str(voice_scripts))
    from review_graded_affect_reads import score

    packet = tmp_path / "blind"
    packet.mkdir()
    asset = packet / "index.html"
    asset.write_text("Fixture worksheet")
    key = tmp_path / "organizer.json"
    cases = {f"pair-{number}": {"family": "fixture", "slice": grade,
                              "audio": {"A": {"arm": "lower"}, "B": {"arm": "higher"}}}
             for number, grade in enumerate(("subtle", "clear", "strong"), 1)}
    key.write_text(json.dumps({"protocol": "graded-affect-v1", "review_id": "fixture",
                               "assets": {"index.html": sha256(asset.read_bytes()).hexdigest()},
                               "manifest_sha256": "a" * 64, "cases": cases, "word_omissions": [],
                               "groups": {"fixture": {"split": "train", "case": "example"}}}))
    ratings = []
    for name in ("listener-one", "listener-two"):
        path = tmp_path / f"{name}.csv"
        with path.open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(("case", "instruction_adherence", "review_id"))
            for case in cases:
                vote = "TIE" if name == "listener-two" and case == "pair-3" else "B"
                writer.writerow((case, vote, "fixture"))
        ratings.append((name, path, sha256(path.read_bytes()).hexdigest()))
    result = tmp_path / "decision.json"
    score(SimpleNamespace(key=key, key_sha256=sha256(key.read_bytes()).hexdigest(), packet=packet,
                          rating=ratings, out=result))
    decision = json.loads(result.read_text())
    assert decision["admitted_by_split"] == {}
    assert decision["groups"][0]["steps"]["subtle"]["ordered"] is True
    assert decision["groups"][0]["steps"]["strong"]["ordered"] is False
    assert decision["groups"][0]["steps"]["strong"]["votes"] == {"higher": 1, "tie": 1}


@pytest.mark.parametrize("scripts", [("blind-review.js",), ("point-cue-review.css", "point-cue-review.js")])
def test_published_report_verifies_sources_and_copies_only_selected_audio(tmp_path, scripts):
    score = tmp_path / "private-score.json"
    score.write_text(json.dumps({"correct": 28, "registered": 66, "private": "unpublished receipt material"}))
    sample = tmp_path / "private-source-name.wav"
    with wave.open(str(sample), "wb") as output:
        output.setparams((1, 2, 24000, 0, "NONE", "not compressed"))
        output.writeframes(b"\x00\x00" * 480)
    digest = lambda file: sha256(file.read_bytes()).hexdigest()
    reviewer = tmp_path / "reviewer"
    (reviewer / "audio").mkdir(parents=True)
    assets = {"index.html": b"Blind pair", "observatory.css": b"", "report.css": b"", **dict.fromkeys(scripts, b""),
              "ratings.csv": b"case,stress\n", "audio/take-001.wav": sample.read_bytes()}
    for name, payload in assets.items():
        (reviewer / name).write_bytes(payload)
    (reviewer / "organizer-key.json").write_text("private answer key")
    receipt = tmp_path / "approved-packet.json"
    receipt.write_text(json.dumps({"files": {name: digest(reviewer / name) for name in assets}}))
    recorder = tmp_path / "recorder"
    recorder.mkdir()
    recorder_assets = {"index.html", "registration.json", "recording-packet.js", "recording-worklet.js",
                       "observatory.css", "report.css"}
    for name in recorder_assets | {"capture.json"}:
        (recorder / name).touch()
    recording_receipt = tmp_path / "approved-recorder.json"
    recording_files = {name: digest(recorder / name) for name in recorder_assets}
    recording_receipt.write_text(json.dumps({"files": recording_files}))
    spec = {"schema": 1, "title": "Pinned voice", "date": "2026-12-11", "scope": "Fixed-frame replay",
            "summary": "Replay summary", "setup": [], "arms": {"baseline": "Stock", "candidate": "Trained"},
            "method": [], "qualifications": [],
            "sources": {"score": {"path": score.name, "label": "Exact replay score", "sha256": digest(score)}},
            "metrics": [{"group": "Registered checks", "name": "Graded ordering", "detail": "Split fixed in advance",
                         "candidate": {"value": {"source": "score", "pointer": "/correct"},
                                       "denominator": {"source": "score", "pointer": "/registered"}},
                         "gate": {"operator": ">=", "target": .75, "display": "At least 75%"}},
                        {"group": "Registered checks", "name": "Acoustic loss", "detail": "Strict improvement",
                         "candidate": {"value": 1},
                         "gate": {"operator": "<", "target": 1, "display": "Below stock"}}],
            "audio": {"selection": "Frozen examples", "examples": [{"id": "test", "reference": "<sample>",
                      "direction": "Quiet <delivery>", "queue_text": "Speak <sample> quietly.",
                      "tracks": [{"path": sample.name, "label": "Stock", "sha256": digest(sample)}]}]},
            "listening_reviews": [{"id": "stress-check", "directory": reviewer.name,
                                   "title": "Stress & clarity", "description": "Rate the marked word",
                                   "receipt": {"path": receipt.name, "sha256": digest(receipt)}}],
            "recording_packets": [{"id": "matched-readings", "directory": recorder.name,
                                   "title": "Pacing readings", "description": "Record paired takes",
                                   "receipt": {"path": recording_receipt.name, "sha256": digest(recording_receipt)}}]}
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps(spec))
    result = tmp_path / "report"
    build = report_builder()
    build(manifest, result, tmp_path)
    html = (result / "index.html").read_text()
    published = (result / "results.json").read_text()
    assert "28/66" in html and "&lt;sample&gt;" in html and "Component gate missed" in html
    assert "Quiet &lt;delivery&gt;" in html
    assert json.loads(published)["examples"][0]["queue_text"] == "Speak <sample> quietly."
    assert [row["status"] for row in json.loads(published)["metrics"]] == ["miss", "miss"]
    assert "unpublished receipt material" not in html + published
    assert sample.name not in html + published and score.name not in html + published
    assert 'data-observatory-state="api/training-state"' in (result / "training.html").read_text()
    assert (result / "observatory-app.js").is_file()
    copied = result / "audio/example-01-01.wav"
    assert copied.read_bytes() == sample.read_bytes()
    packet = result / "listening/stress-check"
    assert {p.relative_to(packet).as_posix() for p in packet.rglob("*") if p.is_file()} == assets.keys()
    assert (packet / "audio/take-001.wav").read_bytes() == sample.read_bytes()
    assert 'href="listening/stress-check/index.html">Stress &amp; clarity</a>' in html
    assert json.loads(published)["listening_reviews"][0]["receipt_sha256"] == digest(receipt)
    assert 'href="recordings/matched-readings/index.html">Pacing readings</a>' in html
    assert {p.name for p in (result / "recordings/matched-readings").iterdir()} == recorder_assets
    recording_receipt.write_text(json.dumps({"files": {**recording_files, "capture.json": digest(recorder / "capture.json")}}))
    bad_spec = {**spec, "recording_packets": [{**spec["recording_packets"][0], "receipt": {
        "path": recording_receipt.name, "sha256": digest(recording_receipt)}}]}
    bad_manifest = tmp_path / "invalid-recording-manifest.json"
    bad_manifest.write_text(json.dumps(bad_spec))
    with pytest.raises(ValueError, match="registered microphone worksheet assets"):
        build(bad_manifest, tmp_path / "private-recording", tmp_path)
    recording_receipt.write_text(json.dumps({"files": recording_files}))
    (reviewer / "audio/take-001.wav").write_bytes(b"edited sample")
    with pytest.raises(ValueError, match="Unexpected SHA-256"):
        build(manifest, tmp_path / "corrupt-review", tmp_path)
    assert not (tmp_path / "corrupt-review").exists()
    score.write_text('{}')
    with pytest.raises(ValueError, match="Unexpected SHA-256"):
        build(manifest, tmp_path / "corrupt", tmp_path)
    assert not (tmp_path / "corrupt").exists()


def test_report_checks_gates_against_registered_decision(tmp_path):
    score = tmp_path / "decision.json"
    score.write_text(json.dumps({"eligible_for_independent_replay": False, "ordered": 9, "cases": 10}))
    manifest = tmp_path / "manifest.json"
    spec = {
        "schema": 1, "title": "Fitting comparison", "date": "2026-01-01",
        "scope": "Development replay", "summary": "The comparative gate missed.",
        "arms": {"baseline": "Previous", "candidate": "Candidate"},
        "setup": [], "method": [], "qualifications": [],
        "audio": {"selection": "No audio selected", "examples": []},
        "sources": {"score": {"path": score.name, "sha256": sha256(score.read_bytes()).hexdigest(),
                              "label": "Sealed score"}},
        "registered_decision": {"source": "score", "pointer": "/eligible_for_independent_replay"},
        "metrics": [{"name": "Ordered cases", "group": "Absolute limit", "detail": "Frozen threshold",
                     "candidate": {"value": {"source": "score", "pointer": "/ordered"},
                                   "denominator": {"source": "score", "pointer": "/cases"}},
                     "gate": {"operator": ">=", "target": .75, "display": "At least 75%"}}],
    }
    manifest.write_text(json.dumps(spec))
    build = report_builder()
    output = tmp_path / "report"
    with pytest.raises(ValueError, match="disagree with the sealed registered decision"):
        build(manifest, output, tmp_path)
    assert not output.exists()

    spec["metrics"].append({"name": "Improve over the previous profile", "group": "Advancement",
                            "detail": "Require one improved measure and no worse measure.",
                            "candidate": {"value": 0},
                            "gate": {"operator": "=", "target": 1, "display": "Required"}})
    manifest.write_text(json.dumps(spec))
    build(manifest, output, tmp_path)
    results = json.loads((output / "results.json").read_text())
    assert results["verdict"] == "miss"
    assert results["registered_decision"] == {**spec["registered_decision"], "passed": False}
    assert "Registered gate missed" in (output / "index.html").read_text()

    score.write_text(json.dumps({"eligible_for_independent_replay": True, "ordered": 9, "cases": 10}))
    spec["sources"]["score"]["sha256"] = sha256(score.read_bytes()).hexdigest()
    spec["registered_decision"]["gate_aggregation"] = "any_group"
    # A group cannot qualify by borrowing a passing gate from another group.
    spec["metrics"][0]["group"] = "Before the decoder"
    spec["metrics"][1]["group"] = "Before the decoder"
    alternate = {**spec["metrics"][0], "group": "After the decoder"}
    spec["metrics"].append(alternate)
    manifest.write_text(json.dumps(spec))
    grouped = tmp_path / "grouped-report"
    build(manifest, grouped, tmp_path)
    results = json.loads((grouped / "results.json").read_text())
    assert results["verdict"] == "pass"
    assert results["registered_decision"] == {**spec["registered_decision"], "passed": True}

    alternate["candidate"] = {"value": 0}
    manifest.write_text(json.dumps(spec))
    with pytest.raises(ValueError, match="disagree with the sealed registered decision"):
        build(manifest, tmp_path / "grouped-mismatch", tmp_path)


def test_native_comparison_report_blinds_all_pairs_and_checks_delivery_pcm(tmp_path, monkeypatch):
    presentation = Path(__file__).resolve().parents[1] / "experiments/sophon-voice/presentation"
    monkeypatch.syspath_prepend(str(presentation))
    from contextual_shared_report import prepare

    run = tmp_path / "native"
    voice = "b" * 64

    def write(relative, data):
        path = run / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data))
        return path

    def digest(path):
        return sha256(path.read_bytes()).hexdigest()

    def pins(relative, *paths):
        (run / relative).write_text("".join(f"{digest(path)}  {path}\n" for path in paths))

    levels = [("neutral", "plain"), ("directed", "marked"), ("strong", "more-marked")]
    words = ["noun", "verb"]
    ids = ["narration", *words, *(case for case, _ in levels)]
    panel = write("panel/panel.json", [[case, "en", "Read this passage."] for case in ids])
    cohorts = write("panel/cohorts.json", {"arms": ["stock", "candidate"], "panel_sha256": digest(panel),
                    "development_lexical_ids": ["narration"], "fixed_word_playback_ids": [key for key, _ in levels],
                    "delivery_controls": {"cadence": [{"id": key, "level": level} for key, level in levels]},
                    "listener_cues": {"cadence": "Pause before the final clause."},
                    "contextual_holdouts": {role: {"focus": "read", "role": role} for role in words}})
    audit = write("audit.json", {"conditioning": {"sha256": voice}})
    registered_fit = write("registered-fit.json", {"inputs": {"audit": {"path": str(audit), "sha256": digest(audit)}}})
    fit = write("fit.json", {"voice_sha256": voice, "phone_contrast": {"supported_slots": 42}})
    overlay = write("overlay/overlay.json", {"voice_sha256": voice, "fit_summary_sha256": digest(fit),
                    "delta_sha256": "a" * 64, "arm": "trained", "changed_tensor": "fm.out.weight"})
    registration = write("panel/registration.json", {"fit_registration": {"path": str(registered_fit),
                         "sha256": digest(registered_fit)}, "panel_sha256": digest(panel), "seed": 42})
    pins("registration.sha256", panel, cohorts, registration)
    rows = {case: {"id": case, "reference": "Read this passage.", "arms": {}} for case in ids}
    report = {}
    summaries = []
    for arm, token in (("stock", b"\0\1"), ("candidate", b"\0\2")):
        source = {"model": "original", "upstream_commit": "test", "seed": 42, "decoder_steps": 2,
                  "waveform_seed": "fixed", "sample_rate_hz": 24000, "arm": arm, "voice_sha256": voice,
                  "panel_sha256": digest(panel), "audit_sha256": digest(audit), "capture_code_sha256": "test",
                  "dtype": "test", "cursors": True, "overlay_sha256": None,
                  "training_arm": "stock", "projection_sha256": None}
        if arm == "candidate":
            source.update(overlay_sha256=digest(overlay), training_arm="trained", projection_sha256="a" * 64)
        source_path = write(f"comparison/{arm}/source.json", source)
        captured = []
        for case in ids:
            audio = source_path.with_name(f"{case}.wav")
            with wave.open(str(audio), "wb") as pcm:
                pcm.setparams((1, 2, 24000, 0, "NONE", "not compressed"))
                pcm.writeframes(token * 480)
            rows[case]["arms"][arm] = {"waveform_sha256": digest(audio), "transcript": "Read this passage."}
            captured.append({"id": case, "language": "en", "tagged_text": "Read this passage.",
                             "native_replay_exact": True, "replay_samples": 480, "waveform_sha256": digest(audio)})
        summaries.append(write(f"comparison/{arm}/summary.json", {"completed": len(ids), "replay_exact": len(ids), "rows": captured}))
        report[arm] = {"levels": {level: rows[key]["arms"][arm] for key, level in levels},
                       "changes_from_plain": {level: {"duration_delta_s": 0., "voiced_rms_delta_db": None}
                                              for _, level in levels[1:]}}
    broad = {group: {arm: {"word_edits": 0, "reference_words": 3, "median_baked_voice_cosine": .9}
                    for arm in report} for group in ("development_lexical_ids", "fixed_word_playback_ids")}
    scores = write("scores/summary.json", {"voice_sha256": voice, "panel_sha256": digest(panel), "rows": list(rows.values()), "cohorts": broad})
    delivery_data = {"voice_sha256": voice, "panel_sha256": digest(panel), "cohorts_sha256": digest(cohorts),
                     "delivery_controls": {"cadence": report}}
    delivery = write("delivery.json", delivery_data)
    decision_data = {"passed": False, "checks": {"improve_held_pairs": False}, "broad_cohorts": broad,
                     "held_supported_pairs": {arm: [] for arm in report}, "terminal_stalls": {arm: 0 for arm in report},
                     "held_readings": {arm: {key: {"lexical": {clock: {"exact_local_words": True}
                                       for clock in ("ctc", "whisper")}} for key in words} for arm in report},
                     "broad_scores_sha256": digest(scores), "delivery_sha256": digest(delivery)}
    decision = write("comparison-result.json", decision_data)
    pins("comparison.sha256", decision, *summaries)
    out = tmp_path / "review"

    prepare(SimpleNamespace(run=run, fit=fit, root=tmp_path, out=out, seed=42))

    key = json.loads((out / "organizer-key.json").read_text())
    assert len(key["cases"]) == len(ids)
    assert {row["original_case"] for row in key["cases"].values()} == set(ids)
    assert len(list((out / "reviewers/audio").glob("*.wav"))) == 2 * len(ids)
    assert not (out / "report/listening").exists()
    assert not list((out / "report").rglob("organizer-key.json"))
    published = json.loads((out / "report/results.json").read_text())
    assert published["verdict"] == "miss"
    assert published["metrics"][0]["candidate"]["denominator"] == 1
    assert published["examples"][0]["tracks"][1]["label"] == "Paired-phonetic flow checkpoint"
    assert "Missed gates include improve held pairs" in (out / "report/index.html").read_text()
    original_source = source_path.read_bytes()
    write("comparison/candidate/source.json", {**source, "text_memory": "native_text_memory"})
    with pytest.raises(ValueError, match="Native render provenance differs"):
        prepare(SimpleNamespace(run=run, fit=fit, root=tmp_path, out=tmp_path / "unmatched-review", seed=42))
    source_path.write_bytes(original_source)
    report["stock"]["levels"]["plain"]["waveform_sha256"] = "0" * 64
    write("delivery.json", delivery_data)
    decision_data["delivery_sha256"] = digest(delivery)
    write("comparison-result.json", decision_data)
    pins("comparison.sha256", decision, *summaries)
    with pytest.raises(ValueError, match="Delivery curve PCM differs"):
        prepare(SimpleNamespace(run=run, fit=fit, root=tmp_path, out=tmp_path / "bad-review", seed=42))


def test_keyed_share_link_requires_preview_authentication_and_its_origin(tmp_path, monkeypatch):
    test_utils = pytest.importorskip("aiohttp.test_utils")
    module = live_lab(monkeypatch)

    report = tmp_path / "report"
    report.mkdir()
    (report / "index.html").write_text("Voice evaluation")
    (report / "results.json").write_text('{"examples": []}')
    (report / "training.html").write_text("Old training export")
    (report / "observatory-app.js").write_text("Old Observatory script")
    (report / "lab.js").write_text("Old lab script")
    worksheet = report / "listening/stress-check/index.html"
    worksheet.parent.mkdir(parents=True)
    worksheet.write_text("Review packet")
    archive = report / "reports/whisper-compare"
    (archive / "audio").mkdir(parents=True)
    (archive / "index.html").write_text("Archived comparison")
    (archive / "audio/example.wav").write_bytes(b"test audio")
    key_file = tmp_path / "key"
    key = "test-preview-share-key-with-url-safe-characters"
    key_file.write_text(key)
    key_file.chmod(0o600)
    origin = "https://preview.example.com"
    config = SimpleNamespace(report=report, state=tmp_path / "state", port=20870, share_origin=origin,
                             share_key_file=key_file, talker="ws://127.0.0.1:20871/tts", ollama="http://127.0.0.1:11434")

    async def check():
        async with test_utils.TestClient(test_utils.TestServer(module.app(config))) as client:
            headers = {"Host": "preview.example.com", "Origin": origin}
            async with client.post("/api/preview-share", headers=headers) as response:
                assert response.status == 401
            async with client.get("/api/training-state", headers=headers) as response:
                assert response.status == 401
            async with client.get("/lab.html?example=directed", headers=headers) as response:
                assert response.status == 200
                assert 'name="next"' in await response.text()
                assert response.headers["Cache-Control"] == "private, no-store"
            async with client.get("/results.json", headers=headers) as response:
                assert response.status == 401
            async with client.get("/listening/stress-check/index.html", headers=headers) as response:
                assert response.status == 401
            async with client.get("/reports/whisper-compare/index.html", headers=headers) as response:
                assert response.status == 200 and 'name="next"' in await response.text()
            async with client.get("/reports/whisper-compare/audio/example.wav", headers=headers) as response:
                assert response.status == 401
            destination = "/lab.html?example=directed%2Fa#training-setup"
            async with client.post("/preview", headers=headers, data={"key": key, "next": destination},
                                   allow_redirects=False) as response:
                assert response.status == 303
                assert response.headers["Location"] == destination
            for unsafe in ("//example.com", "https://example.com", "/\\example.com", "/api/training-state",
                           "/reports/%2e%2e/index.html", "/reports/whisper-compare/audio/example.wav"):
                async with client.post("/preview", headers=headers, data={"key": key, "next": unsafe},
                                       allow_redirects=False) as response:
                    assert response.status == 400
            async with client.post("/preview?view=training", headers=headers, data={"key": key}, allow_redirects=False) as response:
                assert response.status == 303
                assert response.headers["Location"] == "/training.html"
                cookie = response.cookies[module.SHARE_COOKIE]
                assert cookie["secure"] and cookie["httponly"]
                assert not cookie["max-age"] and not cookie["expires"]
            headers["Cookie"] = f"{cookie.key}={cookie.value}"
            archive_path = "/reports/whisper-compare/index.html?example=15#listening"
            async with client.post("/preview", headers=headers, data={"key": key, "next": archive_path},
                                   allow_redirects=False) as response:
                assert response.headers["Location"] == archive_path
            async with client.get(archive_path.split("#")[0], headers=headers) as response:
                assert await response.text() == "Archived comparison"
            async with client.get("/reports/whisper-compare/audio/example.wav", headers=headers) as response:
                assert await response.read() == b"test audio"
            async with client.get("/reports/whisper-compare/training.html", headers=headers) as response:
                assert await response.text() == module.training_page()
            async with client.get("/training.html", headers=headers) as response:
                assert response.status == 200
                assert await response.text() == module.training_page()
            async with client.get("/listening/stress-check/index.html", headers=headers) as response:
                assert response.status == 200
                assert await response.text() == "Review packet"
                assert response.headers["Cache-Control"] == "private, no-store"
            async with client.get("/observatory-app.js", headers=headers) as response:
                assert response.status == 200
                assert await response.read() == (module.OBSERVATORY_STATIC / "app.js").read_bytes()
            async with client.get("/lab.js", headers=headers) as response:
                assert response.status == 200
                assert await response.read() == (module.ROOT / "lab.js").read_bytes()
                assert response.headers["Cache-Control"] == "private, no-store"
            async with client.get("/api/preview-share", headers=headers) as response:
                assert await response.json() == {"available": True}
            async with client.post("/api/preview-share", headers={**headers, "Origin": "https://other.example.com"}) as response:
                assert response.status == 403
            async with client.post("/api/preview-share?view=training", headers=headers) as response:
                assert response.status == 200
                assert (await response.json())["url"] == f"{origin}/preview?view=training#{key}"
                assert response.headers["Cache-Control"] == "private, no-store"

        async with test_utils.TestClient(test_utils.TestServer(module.app(config))) as restarted:
            headers.pop("Cookie")
            async with restarted.post("/preview?view=training", headers=headers, data={"key": key},
                                      allow_redirects=False) as response:
                assert response.status == 303
                assert response.cookies[module.SHARE_COOKIE].value == cookie.value

    asyncio.run(check())


def test_live_pacing_is_forwarded_and_each_queued_turn_keeps_its_selection(tmp_path, monkeypatch):
    test_utils = pytest.importorskip("aiohttp.test_utils")
    lab = live_lab(monkeypatch)
    from training_suite.sophon_segment_pacing import SegmentPacing

    report = tmp_path / "report"
    report.mkdir()
    (report / "index.html").write_text("Voice evaluation")
    (report / "results.json").write_text('{"examples": []}')
    config = SimpleNamespace(report=report, state=tmp_path / "state", port=20870, segment_pacing=True, model="test",
                             share_origin=None, share_key_file=None, talker="ws://127.0.0.1:20871/tts", ollama="http://127.0.0.1:11434")
    pace = {"style": "enunciated", "strength": 0.5}
    captured = []

    async def pcm(url, text, voice, pacing=None):
        captured.append((text, voice, pacing))
        yield b"\x00\x10"

    monkeypatch.setattr(lab, "pcm_stream", pcm)

    async def check():
        headers = {"Host": "127.0.0.1:20870", "Origin": "http://127.0.0.1:20870"}
        async with test_utils.TestClient(test_utils.TestServer(lab.app(config))) as client:
            async with client.get("/api/status", headers=headers) as response:
                status = await response.json()
                assert pace["style"] in status["segment_pacing_styles"]
                assert status["reply_prompt_sha256"] == lab.sha256(lab.SYSTEM.encode()).hexdigest()
                for cue in status["speech_cues"]["point"]:
                    assert cue in lab.SYSTEM
                    lab.validate_speech_text(cue)
                for cue in status["speech_cues"]["span"]:
                    assert f"<{cue}>" in lab.SYSTEM and f"</{cue}>" in lab.SYSTEM
                    lab.validate_speech_text(f"<{cue}>spoken phrase</{cue}>")
                cookie = response.cookies[lab.COOKIE]
            headers["Cookie"] = f"{cookie.key}={cookie.value}"
            args = {"text": "The lights are on. Please come in.", "voice": "stock", "segment_pacing": pace}
            async with client.post("/api/speech", headers=headers, json=args) as response:
                assert response.status == 200 and await response.read() == b"\x00\x10"
            assert captured == [(args["text"], None, SegmentPacing(**pace))]
            pronunciation = {"text": "lights", "spoken_as": "lytes"}
            async with client.post("/api/speech", headers=headers,
                                   json={**args, "pronunciations": [pronunciation]}) as response:
                assert response.status == 200 and await response.read() == b"\x00\x10"
            assert captured[-1] == ("The lytes are on. Please come in.", None, SegmentPacing(**pace))
            async with client.post("/api/speech", headers=headers,
                                   json={**args, "segment_pacing": {**pace, "strength": 2}}) as response:
                assert response.status == 400
            config.segment_pacing = False
            async with client.post("/api/speech", headers=headers, json=args) as response:
                assert response.status == 400
            config.segment_pacing = True

        monkeypatch.setattr(lab, "SileroSpeechProbability", lambda _: None)
        config.vad = None
        class Socket:
            async def send_json(self, event):
                pass

        conversation = lab.Conversation(SimpleNamespace(config=config, cases=set()), Socket(), None, {})
        async def hold_queue():
            pass

        monkeypatch.setattr(conversation, "pump", hold_queue)
        await conversation.command({"type": "pacing.select", "segment_pacing": pace})
        await conversation.command({"type": "queue.text", "text": "First turn."})
        await conversation.command({"type": "pacing.select", "segment_pacing": None})
        await conversation.command({"type": "queue.text", "text": "Second turn."})
        assert [(item[1], item[4]) for item in conversation.pending] == [
            ("First turn.", SegmentPacing(**pace)), ("Second turn.", None),
        ]

    asyncio.run(check())


@pytest.mark.parametrize("progressive", [True, False])
def test_lab_reads_pcm_while_a_committed_model_reply_is_still_streaming(tmp_path, monkeypatch, progressive):
    module = live_lab(monkeypatch)
    monkeypatch.setattr(module, "SileroSpeechProbability", lambda _: None)
    (tmp_path / "sessions").mkdir()
    prefix = "The first train will leave at noon."
    tail = "Please wait next to the main entrance."
    started = []
    events = []
    chunks = []

    async def check():
        finished = asyncio.Event()

        async def answer(_http, messages, *, on_timing):
            assert messages[0] == {"role": "system", "content": module.SYSTEM}
            yield prefix + " "
            if progressive:
                await finished.wait()
            yield tail
            await on_timing({"request_to_done_ms": 1.0})

        class Talker:
            def __init__(self, *args, **kwargs):
                pass

            def frames(self, phrase, language, *, cancelled):
                started.append((phrase, language))
                if phrase != tail:
                    yield b"\x00\x10"
                if phrase != prefix:
                    yield b"\x01\x20"

        class Socket:
            async def send_json(self, event):
                events.append(event["type"])

            async def send_bytes(self, frame):
                events.append(module.HEADER.unpack(frame[:module.HEADER.size]))
                chunks.append(frame[module.HEADER.size:])
                finished.set()

        monkeypatch.setattr(module, "SophonSpeech", Talker)
        config = SimpleNamespace(state=tmp_path, vad=None, talker="ws://127.0.0.1:20871/tts",
                                 progressive_speech=progressive)
        lab = SimpleNamespace(config=config, answer=answer, speech_lanes=asyncio.Semaphore(1))
        conversation = module.Conversation(lab, Socket(), None, {})
        await asyncio.wait_for(conversation.reply(1, "queued_text", "Next departure", None, None, None), 5)
        assert conversation.history[-1]["content"] == prefix + " " + tail

    asyncio.run(check())
    assert events.count("response.model_timing") == 1
    if progressive:
        assert started == [(prefix, "en"), (tail, "en")]
        assert [event for event in events if isinstance(event, tuple)] == [(1, 0), (1, 1), (1, 2)]
        assert chunks == [b"\x00\x10", module.STOCK_BOUNDARY_PCM, b"\x01\x20"]
        assert events.index("response.speech_prefix") < events.index((1, 0)) < events.index("response.text")
    else:
        assert started == [(prefix + " " + tail, "en")]
        assert [event for event in events if isinstance(event, tuple)] == [(1, 0), (1, 1)]
        assert events.index("response.text") < events.index((1, 0))


def test_cancelling_progressive_lab_speech_closes_the_decoder_and_talker(tmp_path, monkeypatch):
    module = live_lab(monkeypatch)
    monkeypatch.setattr(module, "SileroSpeechProbability", lambda _: None)
    (tmp_path / "sessions").mkdir()

    async def check():
        first = asyncio.Event()
        closed = []
        events = []

        async def answer(_http, _messages, *, on_timing):
            try:
                yield "The first train will leave at noon. "
                await asyncio.Future()
            finally:
                closed.append("decoder")

        class Talker:
            def __init__(self, *args, **kwargs):
                pass

            def frames(self, phrase, language, *, cancelled):
                try:
                    yield b"\x00\x10"
                    cancelled.wait(timeout=2)
                finally:
                    closed.append("talker")

        class Socket:
            async def send_json(self, event):
                events.append(event["type"])

            async def send_bytes(self, frame):
                first.set()

        monkeypatch.setattr(module, "SophonSpeech", Talker)
        config = SimpleNamespace(state=tmp_path, vad=None, talker="ws://127.0.0.1:20871/tts", progressive_speech=True)
        lab = SimpleNamespace(config=config, answer=answer, cases=set(), speech_lanes=asyncio.Semaphore(1))
        conversation = module.Conversation(lab, Socket(), None, {})
        await conversation.queue("queued_text", "Next departure")
        await asyncio.wait_for(first.wait(), 2)
        await asyncio.wait_for(conversation.cancel(), 2)
        assert sorted(closed) == ["decoder", "talker"]
        assert "response.cancel" in events and "response.done" not in events
        assert not conversation.history

    asyncio.run(check())


def test_ollama_timing_preserves_the_public_text_stream(tmp_path, monkeypatch):
    module = live_lab(monkeypatch)
    (tmp_path / "results.json").write_text('{"examples": []}')
    timestamps = iter((1.0, 1.01, 1.25, 1.6))
    monkeypatch.setattr(module, "monotonic", lambda: next(timestamps))

    class Response:
        headers = {"X-Ollama-Unify-Queue-Ms": "9.25"}

        async def content(self):
            yield b'{"message":{"thinking":"private","content":"Hello."}}\n'
            yield (b'{"done":true,"load_duration":40000000,"prompt_eval_duration":205000000,'
                   b'"eval_duration":100000000,"prompt_eval_count":8,"eval_count":2,'
                   b'"prompt_eval_cached_count":false}\n')

        def raise_for_status(self):
            pass

    class Session:
        @asynccontextmanager
        async def post(self, url, json):
            assert json["stream"] and not json["think"]
            response = Response()
            response.content = response.content()
            yield response

    async def check():
        lab = module.Lab(SimpleNamespace(report=tmp_path, model="lab", ollama="http://127.0.0.1:11434"))
        timing = []

        async def record(fields):
            timing.append(fields)

        assert [text async for text in lab.answer(Session(), [], on_timing=record)] == ["Hello."]
        assert timing == [{
            "request_to_headers_ms": 10.0, "request_to_first_text_ms": 250.0, "request_to_done_ms": 600.0,
            "broker_queue_ms": 9.25,
            "ollama_load_duration_ms": 40.0, "ollama_prompt_eval_duration_ms": 205.0,
            "ollama_eval_duration_ms": 100.0, "ollama_prompt_eval_count": 8, "ollama_eval_count": 2,
        }]

    asyncio.run(check())


@pytest.mark.parametrize("override,expected", [(None, "1"), ("2", "2")])
def test_paced_clone_worker_selects_a_repeatable_render_cadence(tmp_path, monkeypatch, override, expected):
    pytest.importorskip("torch")
    script = Path(__file__).resolve().parents[1] / "experiments/sophon-voice/presentation/clone_worker.py"
    spec = util.spec_from_file_location("paced_clone_worker", script)
    worker = util.module_from_spec(spec)
    spec.loader.exec_module(worker)
    monkeypatch.setattr(os, "environ", os.environ.copy())
    if override is None:
        monkeypatch.delenv("S220_RENDER_EVERY", raising=False)
    else:
        monkeypatch.setenv("S220_RENDER_EVERY", override)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "GPU-unit")
    monkeypatch.setattr(worker.torch.cuda, "device_count", lambda: 1)
    monkeypatch.setattr(worker.torch.cuda, "get_device_properties", lambda _: SimpleNamespace(total_memory=2**31))
    monkeypatch.setattr(worker.torch.cuda, "set_per_process_memory_fraction", lambda _: None)
    monkeypatch.setattr(worker, "_verified_sources", lambda *_: {})
    monkeypatch.setattr(worker, "verify_speech_assets", lambda *_: None)
    profiles = tmp_path / "profiles"
    profiles.mkdir(mode=0o700)
    audit = tmp_path / "audit.json"
    audit.write_text(json.dumps({"source_revision": "test", "upstream_sources": {}}))
    pacing = tmp_path / "pacing.json"
    pacing.write_text(json.dumps({"selected_on_training_folds": "context", "passed_target_gate": True, "parameters": {}}))
    launches = []
    def launch(*args, run_server):
        launches.append((os.environ["T32_SPLIT"], os.environ["S220_RENDER_EVERY"], run_server is not None))
    monkeypatch.setattr(worker, "_launch", launch)
    monkeypatch.setattr(sys, "argv", [
        str(script), "--upstream", str(tmp_path), "--model", str(tmp_path), "--profiles", str(profiles),
        "--audit", str(audit), "--audit-sha256", sha256(audit.read_bytes()).hexdigest(),
        "--port", "8120", "--gpu", "GPU-unit", "--memory-mib", "1024",
        "--segment-pacing-fit", str(pacing), "--segment-pacing-fit-sha256", sha256(pacing.read_bytes()).hexdigest(),
    ])
    worker.main()
    assert launches == [("1", expected, True)]


def test_shared_training_state_preserves_progress_without_exposing_local_jobs(monkeypatch):
    pytest.importorskip("aiohttp")
    directory = Path(__file__).resolve().parents[1] / "experiments/sophon-voice/presentation"
    monkeypatch.syspath_prepend(str(directory))
    from training_mirror import shared_state

    snapshot = {"version": 7, "time": 100,
                "curricula": [{"id": "phosphor-voice", "running": ["fit"], "remaining_seconds": 360,
                               "measured_seconds": 120, "planned_seconds": 240,
                               "stages": [{"id": "train", "status": "running", "eta_seconds": 120, "workflows": ["fit"],
                                           "eta_kind": "revised-live", "left_seconds": 330, "over_estimate": False,
                                           "estimated_workflow": "fit"},
                                          {"id": "earlier", "status": "running", "eta_kind": "estimate-elapsed",
                                           "left_seconds": 0, "over_estimate": True}]},
                              {"id": "other-training", "stages": []}],
                "workflows": {"fit": {"id": "fit", "curriculum": "phosphor-voice", "done": 25, "total": 60,
                                      "status": "running", "resources": ["gpu:0", "path:/eval/private", "port:20871"],
                                      "log": [[100, "Training from /eval/private, password=sample"],
                                              [101, "Share /training.html#preview-key=" + "x" * 40]]},
                              "private-job": {"id": "private-job", "curriculum": "other-training"}},
                "resources": {"time": 96, "ports": [{"port": 20871, "address": "127.0.0.1", "command": "private"},
                                        {"port": 11434, "command": "unrelated"}]},
                "sources": [{"command": "private"}]}
    state = shared_state(snapshot)
    assert [curriculum["id"] for curriculum in state["curricula"]] == ["phosphor-voice"]
    assert state["curricula"][0]["stages"] == snapshot["curricula"][0]["stages"]
    assert state["curricula"][0]["measured_seconds"] == 120
    assert state["curricula"][0]["planned_seconds"] == 240
    assert state["workflows"]["fit"]["done"] == 25
    assert state["workflows"]["fit"]["log"] == [[100, "Training from [local path] [redacted]"],
                                                [101, "Share /training.html#preview-key=[redacted]"]]
    assert state["workflows"]["fit"]["resources"] == ["gpu:0", "port:20871"]
    assert list(state["workflows"]) == ["fit"] and not state["sources"]
    assert state["resources"]["ports"] == [{"port": 20871, "address": "Local service"}]
    assert state["resources"]["time"] == 96
    from training_suite.observatory.dashboard import dashboard_view

    compact = dashboard_view(state, {})
    assert compact["runs"] == [{"id": "phosphor-voice", "title": "phosphor-voice", "running": 1, "waiting": 0}]
    assert compact["pages"]["current"]["ids"] == ["fit"]
    assert compact["workflows"]["fit"]["log"] == state["workflows"]["fit"]["log"]
    assert "private-job" not in compact["workflows"]
