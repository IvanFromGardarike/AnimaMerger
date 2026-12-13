"""Deterministic scheduler tests without models or Gradio."""
import json
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import Mock

from task_queue import TaskQueue


class QueueTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "tasks.json"
        self.started = threading.Event()
        self.release = threading.Event()
        self.order = []
        self.queue = TaskQueue(self.path, self.execute)
        self.addCleanup(self.finish)

    def finish(self):
        self.release.set()
        with self.queue.cv:
            self.assertTrue(self.queue.cv.wait_for(lambda: not self.queue.active and
                            all(t.record["state"] == "held" for t in self.queue.pending.values()), 5))

    def execute(self, ticket, publish):
        key = ticket.record["id"]
        self.order.append(key)
        ticket.proc = Mock()
        ticket.proc.poll.return_value = None
        self.started.set()
        if not self.release.wait(5):
            raise TimeoutError()
        if ticket.record["jobs"][0][0] == "bad":
            raise ValueError("failed job")
        publish((str(key), "", None))
        return True

    def start(self):
        first = self.queue.submit([["merge"]])
        self.assertTrue(self.started.wait(5))
        return first

    def test_priority_fifo_and_cancel(self):
        self.start()
        for _ in range(4):
            self.queue.submit([["merge"]])
        self.queue.change(4, "high")
        self.queue.change(3, "cancel")
        self.assertEqual(self.order, [1])
        self.finish()
        self.assertEqual(self.order, [1, 4, 2, 5])
        self.assertEqual(self.queue.history[-1]["state"], "cancelled")

    def test_stop_active_and_continue_after_failure(self):
        first = self.start()
        failed = self.queue.submit([["bad"]])
        last = self.queue.submit([["info"]])
        self.queue.change(1, "cancel")
        first.proc.kill.assert_called_once()
        self.finish()
        self.assertEqual(list(self.queue.follow(first))[-1][0], "cancelled")
        self.assertEqual(list(self.queue.follow(failed))[-1], ("failed", ("failed job", "", None)))
        self.assertEqual(list(self.queue.follow(last))[-1][0], "done")

    def test_restore_does_not_repeat_interrupted_job(self):
        self.start()
        self.queue.submit([["info"]])
        copy = self.path.with_name("restart.json")
        copy.write_bytes(self.path.read_bytes())
        self.finish()
        restored = TaskQueue(copy, self.execute)
        self.assertEqual([r["state"] for r in restored.snapshot()], ["held", "interrupted"])
        self.assertEqual(self.order, [1, 2])
        ticket = restored.pending[2]
        restored.change(2, "resume")
        self.assertEqual(list(restored.follow(ticket))[-1][0], "done")
        self.assertEqual(self.order, [1, 2, 2])
        self.assertEqual(json.loads(copy.read_text())["next_id"], 3)
