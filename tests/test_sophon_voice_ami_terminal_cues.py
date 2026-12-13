from collections import Counter
from io import BytesIO
from pathlib import Path
import sys
import wave
from xml.etree import ElementTree as ET

import pytest


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments/sophon-voice"))
from prepare_ami_terminal_cues import pcm_format, speaker_splits, track_candidates


def test_publisher_folds_exclude_bridge_speakers_and_sessions():
    meetings = ET.fromstring("""<meetings>
      <meeting observation="ES1001a" seen_type="training"><speaker global_name="S1"/></meeting>
      <meeting observation="ES1001b" seen_type="training"><speaker global_name="S2"/></meeting>
      <meeting observation="ES1002a" seen_type="development"><speaker global_name="S2"/></meeting>
      <meeting observation="ES1003a" seen_type="training"><speaker global_name="S3"/></meeting>
      <meeting observation="ES1004a" visibility="unseen"><speaker global_name="S4"/></meeting>
    </meetings>""")
    assert speaker_splits(meetings) == {"ES1003a": "train", "ES1004a": "heldout"}


@pytest.mark.parametrize("channels", [1, 2])
def test_header_yields_original_interleaved_pcm_geometry(channels):
    output = BytesIO()
    frames = 4000
    with wave.open(output, "wb") as wav:
        wav.setparams((channels, 2, 16000, 0, "NONE", "not compressed"))
        wav.writeframes(bytes(frames * 2 * channels))
    data = output.getvalue()
    assert pcm_format(data[:4096], len(data)) == (44, 16000, channels, frames)
    with pytest.raises(ValueError):
        pcm_format(data[:4096], len(data) - 2)


@pytest.mark.parametrize(("event_end", "other_start", "admitted"), [
    ("2.60", "3.00", True), ("2.00", "3.00", False), ("2.60", "2.45", False),
])
def test_timed_event_requires_completed_speech_and_clear_source_window(event_end, other_start, admitted):
    meeting = ET.Element("meeting", observation="ES1000a")
    speaker = ET.Element("speaker", nxt_agent="A", channel="0", global_name="A")
    spoken = ET.fromstring(f"""<root xmlns:nite="http://nite.sourceforge.net/">
        <w nite:id="a" starttime="1.0" endtime="1.2">Wait</w>
        <w nite:id="b" starttime="1.2" endtime="1.3">for</w>
        <w nite:id="c" starttime="1.3" endtime="1.9">me</w>
        <vocalsound nite:id="d" starttime="2.00" endtime="{event_end}" type="laugh"/>
    </root>""")
    other = ET.fromstring(f"""<root><w starttime="{other_start}" endtime="3.20">Sure</w></root>""")
    archive = {"segments/ES1000a.A.segments.xml": b"""<root xmlns:nite="http://nite.sourceforge.net/">
        <segment nite:id="seg" channel="0"><nite:child href="ES1000a.A.words.xml#id(a)..id(d)"/></segment>
    </root>"""}

    class Source:
        def read(self, member):
            return archive[member]

    rows = list(track_candidates(Source(), meeting, speaker, {"A": spoken, "B": other}, Counter()))
    assert bool(rows) == admitted
    if admitted:
        assert rows[0]["event_interval_s"] == (2.00, 2.60)
        assert rows[0]["annotation"] == "Wait for me"
