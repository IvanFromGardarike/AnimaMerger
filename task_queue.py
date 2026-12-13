"""Single-process FIFO scheduler. Persist plans, never live callbacks or output tensors."""
import json
import os
import threading
import time
from pathlib import Path


class Ticket:
    def __init__(self, record, after=None):
        self.record = record
        self.after = after
        self.stop = False
        self.proc = None
        self.latest = None
        self.revision = 0


class TaskQueue:
    def __init__(self, path, execute):
        self.path = Path(path)
        self.execute = execute
        self.cv = threading.Condition()
        self.pending = {}
        self.active = None
        self.history = []
        self.worker = None
        self.next_id = 1
        if self.path.exists():
            data = json.loads(self.path.read_text(encoding="utf-8"))
            self.next_id = data["next_id"]
            self.history = data["history"]
            for row in data["tasks"]:
                if row["state"] == "running":
                    self._archive(row, "interrupted")
                else:
                    row["state"] = "held"
                    self.pending[row["id"]] = Ticket(row)
            self._save()

    def _save(self):
        rows = [t.record for t in self.pending.values()]
        if self.active:
            rows.append(self.active.record)
        tmp = self.path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(dict(next_id=self.next_id, tasks=rows, history=self.history),
                                  ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, self.path)

    def _archive(self, row, state):
        row.update(state=state, finished=time.time())
        self.history = [row, *self.history[:99]]

    def _start(self):
        self._save()
        if self.worker is None:
            self.worker = threading.Thread(target=self._work, daemon=True)
            self.worker.start()
        self.cv.notify_all()

    def submit(self, jobs, after=None):
        with self.cv:
            key = self.next_id
            self.next_id += 1
            ticket = Ticket(dict(id=key, state="waiting", priority=0, jobs=jobs, created=time.time()), after)
            self.pending[key] = ticket
            try:
                self._start()
            except Exception:
                self.pending.pop(key, None)
                raise
            return ticket

    def _ordered(self):
        return sorted(self.pending.values(), key=lambda t: (-t.record["priority"], t.record["id"]))

    def snapshot(self):
        with self.cv:
            tickets = ([self.active] if self.active else []) + self._ordered()
            return [dict(t.record) for t in tickets] + [dict(row) for row in self.history]

    def change(self, key, action):
        with self.cv:
            if action == "cancel" and self.active and self.active.record["id"] == key:
                t = self.active
                t.stop = True
                proc = t.proc
                if proc is not None and proc.poll() is None:
                    proc.kill()
                return
            t = self.pending.get(key)
            if t is None:
                raise ValueError("Task is no longer waiting")
            if action == "cancel":
                del self.pending[key]
                self._archive(t.record, "cancelled")
            elif action == "resume" and t.record["state"] == "held":
                t.record["state"] = "waiting"
            elif action in ("high", "normal", "low"):
                t.record["priority"] = {"high": 1, "normal": 0, "low": -1}[action]
            else:
                raise ValueError("Action unavailable")
            self._start()

    def follow(self, ticket):
        revision = -1
        while True:
            with self.cv:
                self.cv.wait_for(lambda: ticket.revision != revision or
                                 ticket.record["state"] not in ("waiting", "running"))
                revision = ticket.revision
                state = ticket.record["state"]
                latest = ticket.latest
            yield state, latest
            if state not in ("waiting", "running"):
                return

    def _work(self):
        while True:
            with self.cv:
                t = next((t for t in self._ordered() if t.record["state"] == "waiting"), None)
                if t is None:
                    self.worker = None
                    return
                self.active = self.pending.pop(t.record["id"])
                t.record.update(state="running", started=time.time())
            state = "failed"
            try:
                with self.cv:
                    self._save()
                def publish(value):
                    with self.cv:
                        t.latest = value
                        t.revision += 1
                        self.cv.notify_all()
                if self.execute(t, publish):
                    state = "done"
            except Exception as exc:
                t.latest = (str(exc), "", None)
            finally:
                with self.cv:
                    if t.latest:
                        if state == "failed" and not t.stop:
                            t.record["error"] = t.latest[0][-500:]
                        if t.latest[2]:
                            t.record["report"] = t.latest[2]
                    self._archive(t.record, "cancelled" if t.stop else state)
                    self.active = None
                    try:
                        self._save()
                    except OSError as exc:
                        t.latest = (str(exc), "", None)
                    self.cv.notify_all()
