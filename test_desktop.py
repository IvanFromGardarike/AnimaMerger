"""Optional offscreen integration tests for AnimaMerger Desktop."""
import os
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

try:
    import PySide6
    import psutil
except ImportError:
    raise unittest.SkipTest("Install requirements-desktop.txt first")

import torch
from safetensors.torch import save_file, load_file
import desktop


class DesktopTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = desktop.QApplication.instance() or desktop.QApplication([])

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        folder = self.root / "models"
        folder.mkdir()
        for name, val in zip("abc", (10., 4., 2.)):
            save_file({"blocks.0.q.weight": torch.full((2, 2), val)}, str(folder / (name + ".safetensors")))
        self.ui = desktop.Desktop(self.root)
        self.ui.show()
        self.addCleanup(self.ui.close)
        self.wait(lambda: self.ui.reload.isEnabled())
        self.assertEqual(self.ui.models.rowCount(), 3)
        for i, label in enumerate("ABC"):
            self.ui.models.selectRow(i)
            self.ui.assign(label)

    def wait(self, test):
        end = time.monotonic() + 90
        while not test():
            self.assertLess(time.monotonic(), end)
            self.app.processEvents()
            time.sleep(.025)
        self.app.processEvents()

    def test_grid_and_estimate(self):
        self.ui.values.setText("0.25 0.5")
        with patch.object(desktop.QMessageBox, "warning", side_effect=AssertionError):
            self.ui.submit("--estimate")
            self.ui.submit("")
        self.wait(lambda: len(self.ui.queue.history) == 2)
        self.ui.refresh()
        self.assertEqual([r["state"] for r in self.ui.queue.history], ["done", "done"], self.ui.log.toPlainText())
        for m in (.25, .5):
            out = load_file(str(self.root / "output" / f"merge_M{m}.safetensors"))
            torch.testing.assert_close(out["blocks.0.q.weight"], torch.full((2, 2), 10 + 2 * m))

    def test_mode_controls(self):
        import merge_core
        self.assertEqual(desktop.MODES, merge_core.MODES)
        for mode in desktop.MODES:
            self.ui.mode.setCurrentText(mode)
            self.assertEqual(self.ui.rank.isEnabled(), mode == "svd_delta")
            self.assertEqual(self.ui.density.isEnabled(), mode in ("dare", "ties", "topk", "dare_ties"))

    def test_cancel(self):
        self.ui.submit("--preflight")
        self.wait(lambda: self.ui.queue.active is not None and self.ui.queue.active.proc is not None)
        self.ui.change("cancel")
        self.wait(lambda: bool(self.ui.queue.history))
        self.assertEqual(self.ui.queue.history[0]["state"], "cancelled")
        self.assertFalse(list((self.root / "output").iterdir()))
