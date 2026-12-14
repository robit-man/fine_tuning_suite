"""Build an authenticated microphone worksheet from a pinned matched-read registration."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
import re
from shutil import copyfile
from tempfile import TemporaryDirectory

from build_report import ASSETS, OBSERVATORY_STATIC, RECORDING_ASSETS, pinned
from training_suite.sophon_segment_pacing import STYLES
from training_suite.training.sophon_voice.graded_readings import DIRECTIONS, PROTOCOL, TAKE_GUIDANCE
from training_suite.training.sophon_voice.whisper_readings import PROTOCOL as WHISPER_HOLDOUT


def prepare(registration, expected, output):
    plan = json.loads(pinned(registration, expected))
    graded = plan.get("protocol") == PROTOCOL
    whisper_holdout = plan.get("protocol") == WHISPER_HOLDOUT
    styles = DIRECTIONS if graded else {"whisper"} if whisper_holdout else STYLES
    cases = [dict((key, row[key]) for key in ("id", "split", "style", "text")) for row in plan["cases"]]
    splits = {"holdout"} if whisper_holdout else {"train", "dev"}
    if len({row["id"] for row in cases}) != len(cases) or {row["split"] for row in cases} != splits:
        raise ValueError("The packet needs unique passages and the registered reader groups")
    if any(not re.fullmatch(r"[a-z0-9][a-z0-9-]{0,63}", row["id"])
           or not row["text"].strip() or row["style"] not in styles for row in cases):
        raise ValueError("A passage has an invalid identifier, text or delivery style")
    registration_data = {"registration_sha256": expected, "cases": cases}
    if graded:
        registration_data.update(protocol=PROTOCOL, directions=DIRECTIONS, take_guidance=TAKE_GUIDANCE)
    if whisper_holdout:
        registration_data["protocol"] = WHISPER_HOLDOUT
    if output.exists():
        raise FileExistsError(output)
    with TemporaryDirectory(prefix=".recording-packet-", dir=output.parent) as workspace:
        packet = Path(workspace) / "packet"
        packet.mkdir()
        copyfile(ASSETS / "recording-packet.html", packet / "index.html")
        copyfile(OBSERVATORY_STATIC / "style.css", packet / "observatory.css")
        for file in ("report.css", "recording-packet.js", "recording-worklet.js"):
            copyfile(ASSETS / file, packet / file)
        (packet / "registration.json").write_text(
            json.dumps(registration_data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        receipt = {"files": {name: sha256((packet / name).read_bytes()).hexdigest() for name in sorted(RECORDING_ASSETS)}}
        (packet / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
        packet.rename(output)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--registration", type=Path, required=True)
    parser.add_argument("--registration-sha256", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    prepare(args.registration, args.registration_sha256, args.out)
