"""Regression checks for the corpus and promotion boundary."""

import json
import tempfile
from pathlib import Path
import unittest

from corpus import Overlap, verifies
from train import shell_projection, token_positions
from eval import paired
from repair_examples import repair


class ProtocolTests(unittest.TestCase):
    def test_richer_apps_import_accepts_documented_return_wrapper(self):
        fixture = {"fn_name": "inc", "inputs": [[2], [4], [6]], "outputs": [[3], [5], [7]]}
        program = "def inc(x): return x + 1"
        self.assertTrue(verifies(program, fixture, allow_wrapped_returns=True))
        self.assertFalse(verifies(program, fixture))
        self.assertFalse(verifies("def inc(x): return x + 2", fixture, allow_wrapped_returns=True))

    def test_repair_requires_execution_evidence_beyond_shown_case(self):
        row = {"id": "repair-check", "family": "repair-check", "messages": [
            {"role": "user", "content": "Return the input when it is above one and zero otherwise."},
            {"role": "assistant", "content": "def clamp(x):\n    return x if x > 1 else 0"},
        ]}
        fixture = {"fn_name": "clamp", "inputs": [[0], [1], [2], [3]], "outputs": [0, 0, 2, 3]}
        item = repair(row, fixture)
        self.assertIsNotNone(item)
        self.assertGreaterEqual(item["independent_failing_inputs"], 1)
        self.assertEqual(item["messages"][0]["content"].count('"arguments"'), 1)
        self.assertTrue(verifies(item["messages"][-1]["content"], fixture))
        self.assertIsNone(repair(row, {**fixture, "inputs": [[0]], "outputs": [0]}))

    def test_no_paired_credit_for_equal_failures(self):
        result = paired([False, True, False, True], [False, True, True, False])
        self.assertEqual(result["wins"], 1)
        self.assertEqual(result["losses"], 1)
        self.assertEqual(result["delta_pp"], 0)
        self.assertEqual(result["exact_two_sided"], 1)

    def test_overlap_rejects_copied_prompt(self):
        copied = "Given a list of readings compute the median after dropping the earliest duplicate entry."
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "public-prompts.json"
            path.write_text(json.dumps([copied]))
            gate = Overlap(path)
            self.assertTrue(gate.reject(copied + " Return only the result."))
            self.assertFalse(gate.reject("Reverse a UTF8 string while preserving combining code points."))

    def test_execution_gate_checks_real_stdout(self):
        cases = {"inputs": ["5\n9\n"], "outputs": ["6\n10\n"]}
        self.assertTrue(verifies("for _ in range(2): print(int(input()) + 1)", cases))
        self.assertFalse(verifies("for _ in range(2): print(int(input()))", cases))

    def test_projection_preserves_terminal_action(self):
        row = {"kind": "agent", "tools": [{}], "messages": [
            {"role": "system", "content": "Use the repository."},
            {"role": "user", "content": "Find a local configuration file."},
            {"role": "assistant", "content": "Inspect the current directory.", "tool_calls": [{
                "function": {"name": "bash", "arguments": {"command": "ls -a"}}
            }]},
        ]}
        projected = shell_projection(row)
        code = json.loads(projected["messages"][-1]["content"])
        self.assertEqual(code["commands"][0]["keystrokes"], "ls -a\n")
        self.assertFalse(code["task_complete"])
        self.assertNotIn("tools", projected)

    def test_retention_keeps_thought_content_and_unforces_routing(self):
        class MiniTokens:
            def convert_tokens_to_ids(self, word):
                return {"<|message_model|>": 3, "<|content_thinking|>": 4,
                        "<|content_text|>": 5, "<|end_message|>": 6}[word]
        ids = [1, 2, 3, 4, 10, 11, 6, 3, 5, 12, 6]
        targets, anchors = token_positions(ids, 2, MiniTokens(), True)
        self.assertEqual([ids[index] for index in targets], [10, 11, 6, 12, 6])
        self.assertEqual(anchors[:3], [2, 3, 4])
        self.assertIn(5, anchors)


if __name__ == "__main__":
    unittest.main()
