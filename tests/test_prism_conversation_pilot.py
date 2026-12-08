import json
from pathlib import Path
import sys
from zipfile import ZipFile

import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "experiments" / "phosphor-prism"))
from prepare_conversation_pilot import choose, cornell_backbiter, santa_barbara, taskmaster, xlam_call_targets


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


def test_cornell_context_excludes_words_from_an_unfinished_turn(tmp_path):
    source = tmp_path / "utterances.jsonl"
    turns = []
    for group in range(10):
        for index, (speaker, start, stop) in enumerate(((0, 0, 2), (1, 2, 4), (0, 3, 6), (1, 6, 8))):
            turns.append({
                "id": f"{group}-{index}", "conversation_id": str(group), "text": f"turn {index}",
                "speaker": f"{group}-{speaker}",
                "meta": {"turn_id": index, "start": start, "stop": stop, "backchannel_count": 0},
            })
    source.write_text("".join(json.dumps(turn) + "\n" for turn in turns))
    result = [row for row in cornell_backbiter(source) if row is not None]
    assert all(row["item"].split("-")[1] != "2" for row in result)
    assert all(row["training_eligible"] is False for row in result)
    assert len(result) == 20


def test_xlam_preserves_parallel_calls_without_inventing_results(tmp_path):
    source = tmp_path / "xlam.json"
    tool = {"name": "average", "description": "Compute a mean",
            "parameters": {"values": {"description": "Numeric observations", "type": "List[Union[int, float]]"}}}
    answers = [{"name": "average", "arguments": {"values": values}} for values in ([1, 2.5], [4, 6])]
    source.write_text(json.dumps([{"id": 13, "query": "Find both means.",
                                   "tools": json.dumps([tool]), "answers": json.dumps(answers)}]))
    record, = xlam_call_targets(source, 1, {})
    assert record["has_execution_receipt"] is False
    assert record["stratum"] == "parallel_calls"
    assert [row["role"] for row in record["messages"]] == ["user", "assistant"]
    assert [call["function"] for call in record["messages"][1]["tool_calls"]] == answers
