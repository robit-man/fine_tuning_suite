from pathlib import Path
import sys
from zipfile import ZipFile

import pytest
import torch


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments/sophon-voice"))
from fit_causal_opening_alignment import OnsetReadout
from join_icsi_breath_codec_targets import timing_targets
from stage_icsi_breath_targets import candidates


@pytest.mark.parametrize("description, admitted", [("breath", True), ("inbreath", True), ("breath-laugh", False)])
def test_source_candidate_uses_linked_words_and_preserves_unknown_event_clock(tmp_path, description, admitted):
    path = tmp_path / "source.zip"
    words = f"""<root xmlns:nite="http://nite.sourceforge.net/">
        <w nite:id="p" starttime="0" endtime="0.3">Before</w>
        <vocalsound nite:id="breath" starttime="" endtime="" description="{description}" />
        <w nite:id="a" starttime="0.65" endtime="0.9">Please</w>
        <w nite:id="b" starttime="1.0" endtime="1.3">wait</w>
        <w nite:id="c" starttime="1.5" endtime="2.4">outside</w>
    </root>"""
    acts = """<root xmlns:nite="http://nite.sourceforge.net/">
        <dialogueact nite:id="act" starttime="0.65" endtime="2.4" participant="s1" channel="c1">
            <nite:child href="M.A.words.xml#id(a)..id(c)" />
        </dialogueact>
    </root>"""
    member = "ICSI/DialogueActs/M.A.dialogue-acts.xml"
    with ZipFile(path, "w") as source:
        source.writestr("ICSI/Words/M.A.words.xml", words)
        source.writestr(member, acts)
    with ZipFile(path) as source:
        identity, rows = candidates(source, member)
    assert identity == ("s1", "c1")
    if not admitted:
        assert rows == []
        return
    row, = rows
    assert row["text_verbatim"] == "Please wait outside"
    assert row["adjacent_word_bracket_s"] == (.3, .65)
    assert row["source_samples"] == (5120, 38400)
    assert row["event_clock_s"] is None


def test_codec_grid_keeps_uncertain_gap_distinct_from_protected_word():
    row = {"id": "i", "source_samples": (0, 16000), "words": [{"clock": (.15, .31)}],
           "adjacent_word_bracket_s": (0, .15), "event_clock_s": None, "role": "marked-inhale"}
    unknown = timing_targets(row, 9, 16000, .04)
    assert unknown["possible-inhale"].tolist() == [True, True, True, False, False, False, False, False, False]
    assert unknown["first-word"].tolist() == [False, False, False, False, True, True, True, False, False]
    assert set(unknown["timed-inhale-or-word"]) == {-1, 0}
    timed = timing_targets(row | {"event_clock_s": (.04, .13)}, 9, 16000, .04)
    assert timed["timed-inhale-or-word"].tolist() == [-1, 1, 1, -1, 0, 0, 0, -1, -1]
    controls = timing_targets(row | {"role": "unmarked-gap"}, 9, 16000, .04)
    assert controls["adjacent-word-gap"].sum() == 3 and not controls["possible-inhale"].any()


def test_opening_readout_uses_no_future_mel_frames():
    generator = torch.Generator().manual_seed(17)
    features = torch.randn(4, 25, 80, generator=generator)
    model = OnsetReadout(80).eval()
    with torch.inference_mode():
        whole = model(features)
        truncated = model(features[:, :10])
    torch.testing.assert_close(whole[:, :10], truncated)
