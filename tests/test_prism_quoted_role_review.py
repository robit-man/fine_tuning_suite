import json
from pathlib import Path

import pytest


def test_reply_attribution_keeps_reordered_spans_and_excludes_authored_words(monkeypatch):
    prism = Path(__file__).resolve().parents[1] / "experiments/phosphor-prism"
    monkeypatch.syspath_prepend(str(prism))
    from audit_native_reply_attribution import attributable_runs, words

    first = words("Read aloud until the sentence ends with punctuation.")
    second = words("Pause immediately when the recorded caller interrupts you.")
    expected = words("Meet me at the station just before sunrise.")
    instructions = first + ["then"] + second + ["for", "example"] + expected
    answer = second + ["and"] + first + expected
    assert attributable_runs(answer, instructions, (expected,)) == [
        {"answer_word_offset": 0, "source_word_offset": 9, "words": 8},
        {"answer_word_offset": 9, "source_word_offset": 0, "words": 8},
    ]
    assert attributable_runs(expected, instructions, (expected,)) == []


def test_quoted_role_review_checks_completeness_and_recomputes_words_and_cues(monkeypatch):
    prism = Path(__file__).resolve().parents[1] / "experiments/phosphor-prism"
    monkeypatch.syspath_prepend(str(prism))
    from audit_native_instruction_copy import audit
    from review_prism_quoted_role import verify_acoustic

    registration = [{"id": "panel-perform", "style": "neutral", "level": 0, "task": "fixed_reading",
                     "role_contrast": "panel", "verbatim": "Close the door.", "expected": "Close the door."}]
    row = {"id": "panel-perform", "style": "neutral", "level": 0, "task": "fixed_reading", "role": "perform",
           "role_contrast": "panel", "expected": "Close the door.", "answer": "Close the door.", "valid_cues": True,
           "error": None, "wer": 0., "unrequested_tools": [], "exact_words_and_cue_positions": True}
    summary = {"cases": 1, "rows": [row], "exact_words_and_cue_positions": 1,
               "role_contrast": {"perform_cases": 1, "verbatim_performances": 1, "review_cases": 0,
                                 "speakable_replies_to_review_requests": 0}}

    assert verify_acoustic(registration, summary, [row])["verbatim_performances"] == 1
    with pytest.raises(ValueError, match="every registered case"):
        verify_acoustic(registration, summary, [])

    journal = b"".join(json.dumps({**row, "lane": "audio", "arm": arm}).encode() + b"\n"
                       for arm in ("frozen", "adapted"))
    native_report = {"frozen": summary, "adapted": summary}
    report = audit({"holdout_audio": registration}, journal, "Speak clearly.", report=native_report)
    assert report["matched_pairs"] == 1 and report["compiled_instruction_sha256"]["0"]
    with pytest.raises(ValueError, match="requires its sealed native report"):
        audit({"holdout_audio": registration}, journal, "Speak clearly.")
    changed_journal = journal.replace(b'"answer": "Close the door."', b'"answer": "Close the window."', 1)
    with pytest.raises(ValueError, match="every registered case"):
        audit({"holdout_audio": registration}, changed_journal, "Speak clearly.", report=native_report)

    row["answer"] = "Close the window."
    with pytest.raises(ValueError, match="Saved word score"):
        verify_acoustic(registration, summary, [row])

    row["answer"] = "Close the door."
    row["exact_words_and_cue_positions"] = False
    with pytest.raises(ValueError, match="Saved cue placement"):
        verify_acoustic(registration, summary, [row])


def test_quotation_input_control_pairs_the_same_role_and_strength(monkeypatch):
    prism = Path(__file__).resolve().parents[1] / "experiments/phosphor-prism"
    monkeypatch.syspath_prepend(str(prism))
    from review_prism_quoted_role import paired_input_stats

    audio = {"id": "panel-perform", "level": 2, "role": "perform", "style": "neutral", "task": "conversational_reply",
             "expected": "Close the door.", "answer": "Close the window.", "valid_cues": True,
             "wer": 1 / 3, "error": None, "unrequested_tools": []}
    text = {**audio, "answer": audio["expected"], "wer": 0.}
    report = paired_input_stats([audio], [text])
    assert report["exact_by_lane"] == {"both": 0, "audio_only": 0, "transcript_only": 1, "neither": 0}
    with pytest.raises(ValueError, match="same role and strength"):
        paired_input_stats([audio], [{**text, "level": 4}])


def test_completed_role_execution_checks_the_observed_optimizer_lane(tmp_path, monkeypatch):
    from hashlib import sha256

    prism = Path(__file__).resolve().parents[1] / "experiments/phosphor-prism"
    monkeypatch.syspath_prepend(str(prism))
    from verify_prism_role_execution import verify

    def save(filename, data):
        raw = json.dumps(data).encode()
        (tmp_path / filename).write_bytes(raw)
        return sha256(raw).hexdigest()

    fixed = [[1, 9]]
    replay = save("replay.json", {"updates": 3, "fixed_non_expression_slots": fixed})
    rows = [
        {"step": step, "lane": "expression_tools", "case": [f"panel-{role}", 0], "recording_sha256": role}
        for step, role in enumerate(("perform", "review"), 2)
    ]
    coverage = save("coverage.json", {
        "updates": 3, "replay_schedule_sha256": replay, "lanes": {"expression_tools": {}},
        "included_training_scenes": ["panel"], "overrides": rows,
    })
    recipe = save("recipe.json", {"updates": 3, "expression_case_schedule_sha256": coverage,
                                  "expression_replay_schedule_sha256": replay})
    save("recording-schedule.json", {"updates": 3, "recipe_sha256": recipe, "fixed_non_expression_slots": fixed,
                                     "expression_slots": [{**row, "bucket": "expression_tools/controls"} for row in rows]})
    save("summary.json", {"completed_updates": 3, "recipe_sha256": recipe})
    journal = tmp_path / "steps.jsonl"
    completed = [
        {"step": 1, "target_kind": "typed"},
        {"step": 2, "target_kind": "expression_tools/controls", "expression_case": "panel-perform", "expression_level": 0},
        {"step": 3, "target_kind": "expression_tools/controls", "expression_case": "panel-review", "expression_level": 0,
         "validation_loss": 0.5, "validation_groups": {"typed": 0.5}},
    ]
    journal.write_text("".join(json.dumps(row) + "\n" for row in completed))
    args = (tmp_path, tmp_path / "coverage.json", tmp_path / "replay.json")
    assert verify(*args)["role_exposures_by_lane"] == {"expression_tools": 2}
    journal.write_text(journal.read_text().replace("expression_tools/controls", "expression_text/controls", 1))
    with pytest.raises(ValueError, match="at update 2"):
        verify(*args)


def test_reserved_placement_report_distinguishes_labels_and_lexical_exclusions(monkeypatch):
    prism = Path(__file__).resolve().parents[1] / "experiments/phosphor-prism"
    monkeypatch.syspath_prepend(str(prism))
    from review_prism_quoted_role import compare_placements

    scenes = [
        {"scene": "one", "position": "quotation-first", "sentence_type": "question", "admitted": False},
        {"scene": "two", "position": "quotation-middle", "sentence_type": "statement", "admitted": True},
    ]
    rows = [
        {"role_contrast": "two", "role": "perform", "valid_cues": True, "wer": 0},
        {"role_contrast": "two", "role": "review", "valid_cues": True, "answer": "It is a statement. It makes a claim."},
        {"role_contrast": "two", "role": "review", "valid_cues": True, "answer": "Question."},
        {"role_contrast": "two", "role": "review", "valid_cues": True, "answer": "It is not a statement."},
        {"role_contrast": "two", "role": "review", "valid_cues": False, "answer": ""},
    ]
    coverage = compare_placements(scenes, {"frozen": rows})["frozen"]
    assert coverage["quotation-first"]["registered_scenes"] == 1
    assert coverage["quotation-first"]["admitted_scenes"] == 0
    assert coverage["quotation-middle"] == {
        "registered_scenes": 1, "admitted_scenes": 1, "attempts": 5, "performances": 1,
        "verbatim_performances": 1, "reviews": 4, "speakable_reviews": 3,
        "correct_review_labels": 1, "incorrect_review_labels": 1, "unclassified_reviews": 1,
    }
    with pytest.raises(ValueError, match="unadmitted scene"):
        compare_placements(scenes, {"frozen": [{**rows[0], "role_contrast": "one"}]})
def test_role_replay_extension_preserves_prefix_and_other_expression_slots(monkeypatch):
    from pathlib import Path

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "experiments/phosphor-prism"))
    from plan_prism_role_coverage import extend_replay

    cycle = ["typed", "expression_tools/fear", "expression_text/controls", "clean_speech"]
    reference = {
        "updates": 8,
        "fixed_non_expression_slots": [[1, 10], [4, 24], [5, 17], [8, 28]],
        "expression_slots": [
            {"step": 2, "bucket": "expression_tools/controls"},
            {"step": 3, "bucket": "expression_text/controls"},
            {"step": 6, "bucket": "expression_tools/fear"},
            {"step": 7, "bucket": "expression_text/controls"},
        ],
    }

    extended = extend_replay(reference, cycle, {"expression_tools": 1, "expression_text": 1}, role_count=3)

    assert extended["updates"] == 16
    assert extended["fixed_non_expression_slots"] == reference["fixed_non_expression_slots"] + [
        [9, 10], [12, 24], [13, 17], [16, 28],
    ]
    assert extended["expression_slots"][:4] == reference["expression_slots"]
    assert [row["step"] for row in extended["expression_slots"][4:]] == [10, 11, 14, 15]
