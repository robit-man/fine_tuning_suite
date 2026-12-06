import json
from pathlib import Path
import sys
from zipfile import ZipFile

import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "experiments" / "phosphor-prism"))
from prepare_conversation_pilot import choose, santa_barbara, taskmaster


def test_santa_barbara_preserves_context_across_both_timestamp_layouts(tmp_path):
    source = tmp_path / "santa.zip"
    with ZipFile(source, "w") as archive:
        archive.writestr(
            "TRN/SBC015.trn",
            "0.25 1.00\tA:\tWe missed the train.\n"
            "1.10\t1.50\t>ENV:\t(door)\n"
            "1.60\t2.30\tB:\tWhich one?\n",
        )
    candidate, = list(santa_barbara(source))
    assert candidate["context"] == [("A", "We missed the train.")]
    assert candidate["reply"] == ("B", "Which one?")
    assert candidate["target_seconds"] == (1.6, 2.3)


def test_taskmaster_repeated_publisher_id_keeps_records_in_one_split(tmp_path):
    source = tmp_path / "woz.json"
    dialogues = [
        {"conversation_id": "shared", "instruction_id": "movie-tickets",
         "utterances": [{"speaker": "USER", "text": question}, {"speaker": "ASSISTANT", "text": reply}]}
        for question, reply in (("The later showing, please.", "Eight works."), ("Which cinema?", "The downtown one."))
    ]
    source.write_text(json.dumps(dialogues + dialogues[:1]))
    first, second = tuple(taskmaster(source))
    assert first["group"] == second["group"] == "shared"
    assert first["split"] == second["split"]
    assert first["id"] != second["id"]


def test_selection_rejects_partner_group_leakage():
    first = {"source": "msc", "group": "same", "split": "train", "stratum": "session_2", "id": "a"}
    second = {**first, "split": "test", "stratum": "session_3", "id": "b"}
    with pytest.raises(ValueError, match="group leakage"):
        list(choose([first, second], 50))
