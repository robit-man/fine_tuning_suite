"""Verify held-out data boundaries and durable adapter checkpoint integrity."""

from pathlib import Path
import tempfile
import unittest

import torch

from entity_slots import walk
from plasticity import load_snapshot, partition, publish, update_lock


class GeneralizationTests(unittest.TestCase):
    def test_generated_feedback_is_disjoint_from_evaluation(self):
        cases = partition()
        self.assertEqual(len(cases), 304)
        graphs = {
            (tuple(sorted(case.edges)), case.start, case.budget) for case in cases
        }
        self.assertEqual(len(graphs), len(cases))
        self.assertEqual(sum(case.split == "feedback" for case in cases), 96)

    def test_typed_traversal_preserves_branches_and_detects_missing_path(self):
        edges = [
            ("source", 0, "relay one"),
            ("source", 0, "relay two"),
            ("relay two", 1, "target"),
        ]
        self.assertEqual(walk(edges, "source", (0,)), {"relay one", "relay two"})
        self.assertEqual(walk(edges, "source", (0, 1)), {"target"})
        self.assertEqual(walk(edges, "source", (1, 0)), set())

    def test_atomic_snapshot_resolves_both_files_and_detects_tampering(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            reader = torch.nn.Linear(2, 4)
            memory = torch.nn.Linear(3, 4)
            with update_lock(root):
                first = publish(root, reader, memory, {}, None)
                self.assertEqual(first, publish(root, reader, memory, {}, None))
            reader_path, memory_path = load_snapshot(root)
            self.assertEqual(reader_path.parent, memory_path.parent)
            self.assertEqual(reader_path.parent.name, first["snapshot"])
            with torch.no_grad():
                reader.bias.add_(1)
            with update_lock(root):
                second = publish(root, reader, memory, {}, first["snapshot"])
            self.assertNotEqual(second["snapshot"], first["snapshot"])
            self.assertEqual(second["parent"], first["snapshot"])
            self.assertTrue(reader_path.exists())
            updated_reader, _ = load_snapshot(root)
            with updated_reader.open("ab") as stream:
                stream.write(b"invalid")
            with self.assertRaisesRegex(ValueError, "does not match digest"):
                load_snapshot(root)


if __name__ == "__main__":
    unittest.main()
