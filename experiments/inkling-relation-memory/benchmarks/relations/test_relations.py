"""Regression checks for held-out graph scoring and recurrent execution."""
import random
import unittest

import torch

from data import LABELS, MAX_HOPS, ROW_COUNT, counterfactual, original, splits
from memory import RelationMemory


class RelationExperimentTests(unittest.TestCase):
    def test_original_and_fresh_sets_are_disjoint(self):
        items = splits(96, [9131, 12517, 16979])
        self.assertEqual(len(items["original42"]), 88)
        self.assertEqual(len(items["fresh9131"]), 88)
        for graph in original():
            node = graph.steps[0]
            edges = dict(graph.edges)
            for _ in range(graph.hops):
                node = edges[node]
            self.assertEqual(node, graph.answer)

    def test_counterfactual_changes_one_edge_and_answer(self):
        items = counterfactual(73122, 44)
        self.assertEqual(len(items), 88)
        for original_item, modified in zip(items[::2], items[1::2]):
            self.assertEqual(original_item.pair_group, modified.pair_group)
            self.assertEqual(original_item.steps[0], modified.steps[0])
            self.assertEqual(original_item.hops, modified.hops)
            changes = [(a, b) for a, b in zip(original_item.edges, modified.edges) if a != b]
            self.assertEqual(len(changes), 1)
            self.assertNotEqual(original_item.answer, modified.answer)

    def test_serial_and_jumps_agree_on_all_budgets(self):
        rng = random.Random(7)
        memory = RelationMemory(32, width=16)
        routes = []
        for _ in range(MAX_HOPS):
            route = list(range(len(LABELS)))
            rng.shuffle(route)
            routes.append(route)
        transition = torch.nn.functional.one_hot(torch.tensor(routes), ROW_COUNT).float()
        logits = torch.full((MAX_HOPS, ROW_COUNT), -20.0)
        logits[:, 0] = 20
        budgets = torch.eye(MAX_HOPS) * 40
        serial, path = memory.execute(logits, budgets, transition, "serial")
        jump, _ = memory.execute(logits, budgets, transition, "jump")
        torch.testing.assert_close(serial, jump, atol=1e-7, rtol=1e-7)
        for i, expected_steps in enumerate(range(1, MAX_HOPS + 1)):
            node = 0
            for _ in range(expected_steps):
                node = routes[i][node]
            self.assertEqual(int(serial[i].argmax()), node)
            self.assertEqual(int(path[i, expected_steps].argmax()), node)

    def test_final_only_forward_does_not_require_graph_labels(self):
        memory = RelationMemory(32, width=16)
        hidden = torch.randn(2, 70, 32)
        positions = torch.arange(26).repeat(2, 1)
        offsets = {"sources": positions, "destinations": positions + 26,
                   "start": torch.tensor([54, 54]), "hop_positions": torch.tensor([55, 55])}
        output = memory(hidden, offsets, "train")
        output["residual"].pow(2).sum().backward()
        self.assertIsNotNone(memory.budget[-1].weight.grad)
        self.assertIsNotNone(memory.source[-1].weight.grad)


if __name__ == "__main__":
    unittest.main()
