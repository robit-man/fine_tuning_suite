"""Regression checks for the corpus and promotion boundary."""

import json
import tempfile
from pathlib import Path
import unittest

from corpus import Overlap, verifies
from train import shell_projection
from eval import paired


class ProtocolTests(unittest.TestCase):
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


if __name__ == "__main__":
    unittest.main()
