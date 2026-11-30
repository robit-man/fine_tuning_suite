from concurrent.futures import ThreadPoolExecutor
import json
import unittest

from training_suite.working_memory import (
    Edge, MAX_EDGES, MAX_STEPS, StaleRevision, TaskClosed, TaskMemory, TOOL_NAME, complete_turn,
)


def edge(key, source, relation, target):
    return Edge(key, source, relation, target, f"receipt/{key}")


def response(content="", calls=()):
    return {"content": content, "calls": list(calls), "error": None, "http": 200}


LOOKUP = {"id": "call1", "function": {"name": TOOL_NAME, "arguments": {"start": "a", "relations": ["next"]}}}


class WorkingMemoryTests(unittest.TestCase):
    def test_ordered_path_ignores_incomplete_branch_and_returns_provenance(self):
        memory = TaskMemory()
        memory.replace([edge("e1", "a", "feeds", "dead-end"), edge("e2", "a", "feeds", "b"),
                        edge("e3", "b", "requires", "c"), edge("e4", "a", "requires", "d")],
                       expected_revision=0)
        result = memory.call(TOOL_NAME, {"start": "a", "relations": ["feeds", "requires"]})
        self.assertEqual((result["status"], result["endpoint"], result["revision"]), ("found", "c", 1))
        self.assertEqual([item["source_ref"] for item in result["path"]], ["receipt/e2", "receipt/e3"])
        self.assertEqual(memory.lookup("a", ["requires", "feeds"]),
                         {"status": "missing", "revision": 1, "blocked_step": 2, "relation": "feeds"})

    def test_converging_paths_remain_ambiguous(self):
        memory = TaskMemory()
        memory.replace([edge("e1", "a", "next", "b"), edge("e2", "a", "next", "c"),
                        edge("e3", "b", "next", "d"), edge("e4", "c", "next", "d"),
                        edge("e5", "d", "after", "e")], expected_revision=0)
        self.assertEqual(memory.lookup("a", ["next", "next", "after"]), {"status": "ambiguous", "revision": 1})

    def test_correction_invalidates_previous_result_and_stale_write(self):
        memory = TaskMemory()
        memory.replace([edge("old", "a", "next", "b")], expected_revision=0)
        old = memory.lookup("a", ["next"])
        memory.replace([edge("new", "a", "next", "c")], expected_revision=1)
        self.assertFalse(memory.is_current(old["revision"]))
        self.assertEqual(memory.lookup("a", ["next"])["endpoint"], "c")
        with self.assertRaises(StaleRevision):
            memory.replace([edge("stale", "a", "next", "b")], expected_revision=1)

    def test_only_one_concurrent_writer_can_advance_revision(self):
        memory = TaskMemory()

        def replace(index):
            try:
                return memory.replace([edge(str(index), "a", "next", str(index))], expected_revision=0)
            except StaleRevision:
                return None

        with ThreadPoolExecutor(max_workers=8) as pool:
            self.assertEqual(list(pool.map(replace, range(24))).count(1), 1)
        self.assertTrue(memory.is_current(1))

    def test_task_isolation_expiry_and_close(self):
        now = [0.0]
        first = TaskMemory(5, clock=lambda: now[0])
        second = TaskMemory(10, clock=lambda: now[0])
        first.replace([edge("e", "a", "next", "b")], expected_revision=0)
        second.replace([edge("e", "a", "next", "c")], expected_revision=0)
        self.assertEqual(first.lookup("a", ["next"])["endpoint"], "b")
        now[0] = 5
        self.assertEqual(first.lookup("a", ["next"])["status"], "closed")
        self.assertFalse(first.is_current(1))
        self.assertEqual(second.lookup("a", ["next"])["endpoint"], "c")
        second.close()
        with self.assertRaises(TaskClosed):
            second.replace([], expected_revision=1)

    def test_exact_depth_cycles_and_limits(self):
        memory = TaskMemory()
        memory.replace([edge("e1", "a", "next", "b"), edge("e2", "b", "next", "a")], expected_revision=0)
        self.assertEqual(memory.lookup("a", ["next"] * MAX_STEPS)["endpoint"], "a")
        self.assertEqual(memory.lookup("a", ["next"] * (MAX_STEPS + 1))["status"], "invalid_request")
        self.assertEqual(memory.call(TOOL_NAME, {"start": "a", "relations": ["next"], "task": "other"}),
                         {"status": "invalid_request"})
        with self.assertRaises(ValueError):
            memory.replace((edge(str(i), "a", "next", str(i)) for i in range(MAX_EDGES + 1)), expected_revision=1)
        self.assertTrue(memory.is_current(1))

    def test_rejected_snapshot_preserves_current_revision(self):
        memory = TaskMemory()
        memory.replace([edge("ok", "a", "next", "b")], expected_revision=0)
        with self.assertRaises(ValueError):
            memory.replace([edge("e", "b", "next", "c"), edge("e", "c", "next", "d")], expected_revision=1)
        self.assertEqual(memory.lookup("a", ["next"])["endpoint"], "b")

    def test_native_messages_keep_tool_result_and_call_identity(self):
        memory = TaskMemory()
        memory.replace([edge("e1", "a", "next", "b")], expected_revision=0)
        history = [{"role": "user", "content": "Follow a to the next node."}]

        def complete(messages, tools):
            self.assertEqual(tools[0]["function"]["name"], TOOL_NAME)
            if len(messages) == 1:
                return response(calls=[LOOKUP])
            self.assertEqual(messages[-1]["tool_call_id"], "call1")
            self.assertEqual(json.loads(messages[-1]["content"])["endpoint"], "b")
            return response("b")

        turn = complete_turn(complete, history, memory)
        self.assertEqual(turn.status, "complete")
        self.assertEqual(turn.reply["content"], "b")
        self.assertEqual(len(turn.messages), 3)
        self.assertEqual(len(history), 1)
        self.assertEqual(turn.current_evidence()[0]["endpoint"], "b")

    def test_mid_turn_correction_discards_stale_answer(self):
        memory = TaskMemory()
        memory.replace([edge("e1", "a", "next", "b")], expected_revision=0)

        def complete(messages, _):
            if not messages:
                return response(calls=[LOOKUP])
            memory.replace([edge("e2", "a", "next", "c")], expected_revision=1)
            return response("The endpoint is b.")

        turn = complete_turn(complete, [], memory)
        self.assertEqual(turn.status, "stale")
        self.assertIsNone(turn.reply)
        self.assertEqual(turn.messages, ())
        self.assertEqual(turn.current_evidence(), ())
        self.assertEqual(memory.lookup("a", ["next"])["endpoint"], "c")

    def test_empty_model_reply_is_not_committed(self):
        result = complete_turn(lambda *_: response("  "), [])
        self.assertEqual(result.status, "empty_reply")
        self.assertIsNone(result.reply)
        self.assertEqual(result.messages, ())

    def test_typed_receipt_survives_empty_verbalization_until_revision_changes(self):
        memory = TaskMemory()
        memory.replace([edge("e1", "a", "next", "b")], expected_revision=0)
        replies = iter([response(calls=[LOOKUP]), response()])
        result = complete_turn(lambda *_: next(replies), [], memory)
        self.assertEqual(result.status, "empty_reply")
        self.assertEqual(result.current_evidence()[0]["endpoint"], "b")
        memory.replace([edge("correction", "a", "next", "c")], expected_revision=1)
        self.assertEqual(result.current_evidence(), ())

    def test_model_cannot_finish_a_turn_using_mixed_revisions(self):
        memory = TaskMemory()
        memory.replace([edge("e1", "a", "next", "b")], expected_revision=0)

        def complete(messages, _):
            if not messages:
                return response(calls=[LOOKUP])
            if len(messages) == 2:
                memory.replace([edge("e2", "a", "next", "c")], expected_revision=1)
                return response(calls=[{**LOOKUP, "id": "call2"}])
            return response("Both b and c are downstream.")

        turn = complete_turn(complete, [], memory)
        self.assertEqual(turn.status, "stale")
        self.assertIsNone(turn.reply)
        self.assertEqual([item["endpoint"] for item in turn.current_evidence()], ["c"])
