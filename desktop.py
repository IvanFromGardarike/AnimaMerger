"""Optional PySide6 front end. No Gradio or torch imports in the UI process."""
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import threading

import psutil
from PySide6.QtCore import Qt, QTimer, Signal, QLockFile
from PySide6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QLabel, QPushButton, QLineEdit, QComboBox,
    QVBoxLayout, QHBoxLayout, QFormLayout, QFileDialog, QTableWidget, QTableWidgetItem,
    QAbstractItemView, QHeaderView, QPlainTextEdit, QStackedWidget, QProgressBar,
    QButtonGroup, QSpinBox, QDoubleSpinBox, QMessageBox,
)
from amutil import ROOT, LANG, t, check_outputs, file_kind
from task_queue import TaskQueue

MODES = "add ties dare_ties svd_delta topk dare ortho ortho_delta normdir".split()
STYLE = """
QWidget {background:#121822; color:#e4ebf6; font:10pt 'Segoe UI';}
QWidget#rail {background:#192230; border-radius:14px;}
QLabel {background:transparent;}
QLabel#heading {font-size:21pt; font-weight:600;}
QLabel#brand {color:#81e7d0; font-size:15pt; font-weight:700;}
QLabel#hint {color:#a1b3ca;}
QPushButton, QLineEdit, QComboBox, QSpinBox, QDoubleSpinBox {
 border:1px solid #35455c; border-radius:7px; padding:8px; background:#1b2636;}
QPushButton:hover, QPushButton:checked {background:#29445a; border-color:#64ccba;}
QPushButton#primary {background:#77dfc4; color:#0a2728; font-weight:600;}
QPushButton:disabled {color:#75839a;}
QTableWidget, QPlainTextEdit {background:#101622; border:1px solid #324056; border-radius:8px;
 selection-background-color:#294c61; gridline-color:#253346;}
QHeaderView::section {background:#212e40; padding:8px; border:0;}
QProgressBar {background:#263348; border:0; border-radius:4px;}
QProgressBar::chunk {background:#72dbc2; border-radius:4px;}
"""


def execute(ticket, publish):
    args, = ticket.record["jobs"]
    if args[0] != "merge":
        raise ValueError("Expected a merge job")
    if ticket.stop:
        return False
    env = dict(os.environ, ANIMA_PROGRESS="1", ANIMA_LANG=LANG, PYTHONIOENCODING="utf-8")
    cmd = [sys.executable, "-u", str(ROOT / "anima_merger.py"), *args]
    with subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=subprocess.PIPE,
                          stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace",
                          creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)) as proc:
        ticket.proc = proc
        try:
            if ticket.stop:
                proc.kill()
            log, percent = "", 0
            for line in proc.stdout:
                if line.startswith("@@PROGRESS "):
                    percent = int(100 * float(line.split()[1]))
                else:
                    log = (log + line)[-12000:]
                publish((log, percent, None))
            ok = proc.wait() == 0 and not ticket.stop
            ticket.record["log"] = log[-1800:]
            return ok
        finally:
            if proc.poll() is None:
                proc.kill()
            ticket.proc = None


def plan(paths, output, mode, values, density, seed, rank, dtype, action):
    if len(paths) != 3 or not all(Path(p).is_file() for p in paths):
        raise ValueError(t("Выберите три файла A, B и C.", "Select three files A, B and C."))
    factors = [float(x) for x in values.replace(",", " ").split()]
    if not 1 <= len(factors) <= 32 or not all(math.isfinite(x) for x in factors):
        raise ValueError(t("Укажите от 1 до 32 значений M.", "Enter 1 to 32 finite M values."))
    out = Path(output).expanduser().absolute()
    if not output.strip() or out.suffix.lower() != ".safetensors" or not out.parent.is_dir():
        raise ValueError(t("Выберите путь для .safetensors.", "Choose a .safetensors output path."))
    args = ["merge"]
    for key, path in zip("abc", paths):
        args += ["--" + key, str(Path(path).resolve())]
    args += ["--mode", mode, "--density", str(density), "--seed", str(seed), "--svd-rank", str(rank)]
    if dtype != "same":
        args += ["--save-dtype", dtype]
    if action:
        args.append(action)
    targets = []
    for m in factors:
        if len(factors) == 1:
            targets.append(str(out))
            args += ["--m", str(m), "--out", str(out)]
        else:
            target = str(out.with_name(f"{out.stem}_M{m}.safetensors"))
            targets.append(target)
            args += ["--grid", str(m), target]
    check_outputs(targets)
    return args


def button(text, fn, primary=False):
    obj = QPushButton(text)
    obj.clicked.connect(lambda: fn())
    if primary:
        obj.setObjectName("primary")
    return obj


def row(*items):
    layout = QHBoxLayout()
    layout.setSpacing(9)
    for item in items:
        layout.addWidget(item)
    return layout


def table(headers):
    obj = QTableWidget(0, len(headers))
    obj.setHorizontalHeaderLabels(headers)
    obj.verticalHeader().hide()
    obj.setSelectionBehavior(QAbstractItemView.SelectRows)
    obj.setSelectionMode(QAbstractItemView.SingleSelection)
    obj.setEditTriggers(QAbstractItemView.NoEditTriggers)
    obj.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
    obj.horizontalHeader().setStretchLastSection(True)
    return obj


def fill(obj, rows):
    obj.setRowCount(len(rows))
    for i, record in enumerate(rows):
        for j, value in enumerate(record):
            cell = QTableWidgetItem(str(value))
            cell.setToolTip(str(value))
            obj.setItem(i, j, cell)


class Desktop(QMainWindow):
    scanned = Signal(object)

    def __init__(self, root=ROOT):
        super().__init__()
        self.root = Path(root)
        self.setWindowTitle("AnimaMerger Desktop")
        self.resize(1120, 770)
        self.setStyleSheet(STYLE)
        self.queue = TaskQueue(self.root / "desktop_queue.json", execute)
        try:
            settings = json.loads((self.root / "settings.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            settings = {}
        self.folder = Path(settings.get("models_dir") or self.root / "models")
        self.outdir = Path(settings.get("out_dir") or self.root / "output")
        if not self.outdir.is_dir():
            self.outdir = self.root / "output"
            self.outdir.mkdir(parents=True, exist_ok=True)
        body = QWidget()
        self.setCentralWidget(body)
        layout = QHBoxLayout(body)
        layout.setContentsMargins(18, 18, 18, 18)
        rail = QWidget(objectName="rail")
        rail.setFixedWidth(205)
        nav = QVBoxLayout(rail)
        nav.addWidget(QLabel("AnimaMerger", objectName="brand"))
        nav.addWidget(QLabel("DESKTOP    /    0.1", objectName="hint"))
        nav.addSpacing(28)
        layout.addWidget(rail)
        self.pages = QStackedWidget()
        layout.addWidget(self.pages, 1)
        self.buttons = QButtonGroup(self)
        for i, (name, build) in enumerate([(t("Библиотека", "Library"), self.library),
                                           (t("Мердж", "Merge"), self.merge_page),
                                           (t("Очередь", "Queue"), self.queue_page)]):
            btn = button(name, lambda idx=i: self.show_page(idx))
            btn.setCheckable(True)
            self.buttons.addButton(btn, i)
            nav.addWidget(btn)
            page = QWidget()
            box = QVBoxLayout(page)
            box.setSpacing(14)
            box.addWidget(QLabel(name, objectName="heading"))
            build(box)
            self.pages.addWidget(page)
        nav.addStretch()
        self.status = QLabel(objectName="hint")
        self.meter = QProgressBar()
        self.meter.setTextVisible(False)
        self.meter.setFixedHeight(8)
        nav.addWidget(self.status)
        nav.addWidget(self.meter)
        self.resources = QLabel(objectName="hint")
        nav.addWidget(self.resources)
        self.show_page(0)
        self.last_rows = None
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.refresh)
        self.timer.start(900)
        self.refresh()
        self.scan()

    def show_page(self, index):
        self.pages.setCurrentIndex(index)
        self.buttons.button(index).setChecked(True)

    def library(self, box):
        self.location = QLineEdit(str(self.folder))
        self.search = QLineEdit(placeholderText=t("Поиск по пути", "Search paths"))
        self.search.textChanged.connect(self.filter)
        self.reload = button(t("Обновить", "Refresh"), self.scan)
        box.addLayout(row(self.location, button("…", self.choose_folder), self.reload))
        box.addWidget(self.search)
        self.models = table([t("Тип", "Type"), t("Блоки", "Blocks"), "MiB", t("Файл", "File")])
        box.addWidget(self.models)
        box.addLayout(row(*(button(t("Выбрать ", "Set ") + key, lambda k=key: self.assign(k))
                            for key in "ABC"), button(t("К мерджу", "Open merge"), lambda: self.show_page(1), True)))
        self.scanned.connect(self.loaded)

    def choose_folder(self):
        if not self.reload.isEnabled():
            return
        path = QFileDialog.getExistingDirectory(self, "Models", self.location.text())
        if path:
            self.location.setText(path)
            self.scan()

    def scan(self):
        if not self.reload.isEnabled():
            return
        self.reload.setEnabled(False)
        self.location.setEnabled(False)
        folder = Path(self.location.text()).expanduser()
        self.folder = folder
        def read():
            rows = []
            try:
                for p in sorted(folder.rglob("*.safetensors")):
                    info = file_kind(p)
                    if info["kind"] != "other":
                        rows.append([info["kind"], info["blocks"], round(info["size"] / 2**20, 1), str(p.resolve())])
            finally:
                self.scanned.emit(rows)
        threading.Thread(target=read, daemon=True).start()

    def loaded(self, rows):
        fill(self.models, rows)
        self.filter()
        self.reload.setEnabled(True)
        self.location.setEnabled(True)

    def filter(self):
        for i in range(self.models.rowCount()):
            self.models.setRowHidden(i, self.search.text().casefold() not in self.models.item(i, 3).text().casefold())

    def assign(self, key):
        i = self.models.currentRow()
        if i >= 0 and not self.models.isRowHidden(i) and self.models.item(i, 0).text() == "model":
            self.inputs[key].setText(self.models.item(i, 3).text())
            self.statusBar().showMessage(key + "  ·  " + self.inputs[key].text(), 4500)
        else:
            self.statusBar().showMessage(t("Выберите чекпойнт в таблице.", "Select a checkpoint in the table."), 4500)

    def merge_page(self, box):
        form = QFormLayout()
        form.setVerticalSpacing(12)
        self.inputs = {}
        for key in "ABC":
            self.inputs[key] = QLineEdit(placeholderText="*.safetensors")
            form.addRow(key, row(self.inputs[key], button("…", lambda k=key: self.pick(k))))
        self.mode = QComboBox()
        self.mode.addItems(MODES)
        self.values = QLineEdit("0.5")
        self.dtype = QComboBox()
        self.dtype.addItems(["same", "fp16", "bf16", "fp32"])
        form.addRow(t("Метод", "Mode"), row(self.mode, self.dtype))
        form.addRow("M", self.values)
        self.density = QDoubleSpinBox()
        self.density.setRange(.01, 1)
        self.density.setSingleStep(.05)
        self.density.setValue(.2)
        self.rank = QSpinBox()
        self.rank.setRange(1, 512)
        self.rank.setValue(64)
        self.seed = QSpinBox()
        self.seed.setRange(0, 2147483647)
        form.addRow(t("Плотность", "Density"), row(self.density, QLabel("SVD rank"), self.rank, QLabel("Seed"), self.seed))
        self.output = QLineEdit(str(self.outdir / "merge.safetensors"))
        form.addRow(t("Результат", "Output"), row(self.output, button("…", lambda: self.pick("out"))))
        box.addLayout(form)
        note = QLabel(t("Для сетки M укажите числа через пробел, например 0.25 0.5 0.75. Десятичный разделитель — точка. "
                        "Для TIES и DARE-TIES выберите общую базу C.",
                        "Separate grid values with spaces, e.g. 0.25 0.5 0.75. TIES and DARE-TIES require a shared base C."),
                      objectName="hint")
        note.setWordWrap(True)
        box.addWidget(note)
        self.method_info = QLabel()
        self.method_info.setWordWrap(True)
        self.method_info.setStyleSheet("background:#1b2c38; color:#98e6d6; padding:16px; border-radius:9px;")
        box.addWidget(self.method_info)
        self.mode.currentTextChanged.connect(self.update_mode)
        self.update_mode()
        box.addStretch()
        box.addLayout(row(button(t("Оценить ресурсы", "Estimate"), lambda: self.submit("--estimate")),
                          button(t("Проверить", "Preflight"), lambda: self.submit("--preflight")),
                          button(t("В очередь", "Enqueue"), lambda: self.submit(""), True)))

    def update_mode(self):
        mode = self.mode.currentText()
        self.density.setEnabled(mode in ("ties", "dare_ties", "dare", "topk"))
        self.rank.setEnabled(mode == "svd_delta")
        self.seed.setEnabled(mode in ("dare_ties", "dare", "svd_delta"))
        descriptions = {
            "add": t("При M = 0 остаётся A. При M = 1 добавляется полная разница B и C.",
                     "M = 0 keeps A. M = 1 adds the full difference between B and C."),
            "ties": t("Согласование знаков после отбора сильных изменений.", "Sign consensus after magnitude pruning."),
            "dare_ties": t("Согласование знаков после случайного отбора.", "Sign consensus after random pruning."),
            "svd_delta": t("Аппроксимация B − C с ограничением ранга.", "Rank-limited approximation of B − C."),
            "topk": t("Сохранение наибольших по модулю изменений.", "Keep the largest changes by magnitude."),
            "dare": t("Случайный отбор с усилением оставшихся значений.", "Random pruning with rescaling."),
            "ortho": t("Удаление компоненты вдоль A.", "Remove the component parallel to A."),
            "ortho_delta": t("Удаление компоненты вдоль A − C.", "Remove the component parallel to A − C."),
            "normdir": t("Раздельное смешивание длины и направления.", "Blend length and direction separately."),
        }
        title = "A + M × (B − C)" if mode == "add" else mode.upper()
        self.method_info.setText(title + "\n\n" + descriptions[mode])

    def pick(self, key):
        if key == "out":
            path, _ = QFileDialog.getSaveFileName(self, "Output", self.output.text(), "Safetensors (*.safetensors)")
            if path:
                self.output.setText(path)
        else:
            path, _ = QFileDialog.getOpenFileName(self, key, str(self.folder), "Safetensors (*.safetensors)")
            if path:
                self.inputs[key].setText(path)

    def submit(self, action):
        try:
            args = plan([w.text() for w in self.inputs.values()], self.output.text(),
                        self.mode.currentText(), self.values.text(), self.density.value(),
                        self.seed.value(), self.rank.value(), self.dtype.currentText(), action)
            ticket = self.queue.submit([args])
            self.show_page(2)
            self.refresh(ticket.record["id"])
        except (ValueError, OSError) as exc:
            QMessageBox.warning(self, "AnimaMerger", str(exc))

    def queue_page(self, box):
        self.jobs = table(["ID", t("Статус", "State"), t("Приоритет", "Priority"), t("Метод", "Mode"),
                           t("Операция", "Action"), t("Результат", "Output")])
        box.addWidget(self.jobs)
        box.addLayout(row(*(button(label, lambda a=action: self.change(a)) for action, label in [
            ("high", t("Высокий", "High")), ("normal", t("Обычный", "Normal")), ("low", t("Низкий", "Low")),
            ("resume", t("Возобновить", "Resume")), ("cancel", t("Отменить", "Cancel"))])))
        self.log = QPlainTextEdit(readOnly=True)
        self.log.setMaximumHeight(210)
        box.addWidget(self.log)

    def selected(self):
        i = self.jobs.currentRow()
        return int(self.jobs.item(i, 0).text()) if i >= 0 else None

    def change(self, action):
        try:
            self.queue.change(self.selected(), action)
            self.refresh()
        except (ValueError, OSError) as exc:
            self.statusBar().showMessage(str(exc), 4000)

    def refresh(self, focus=None):
        rows = self.queue.snapshot()
        key = focus or self.selected()
        if rows != self.last_rows:
            data = []
            for r in rows:
                args = r["jobs"][0]
                action = next((flag[2:] for flag in ("--estimate", "--preflight") if flag in args), "merge")
                data.append([r["id"], r["state"], r["priority"], args[args.index("--mode")+1], action, args[-1]])
            fill(self.jobs, data)
            self.last_rows = rows
            if rows:
                self.jobs.selectRow(next((i for i, r in enumerate(rows) if r["id"] == key), 0))
        selected = self.selected()
        with self.queue.cv:
            active = self.queue.active
            current = active.latest if active else None
            self.status.setText((f"#{active.record['id']}  ·  " if active else "") +
                                t("Ожидают ", "Pending ") + str(len(self.queue.pending)))
        self.meter.setValue(current[1] if current else 0)
        record = next((r for r in rows if r["id"] == selected), {})
        text = record.get("log") or record.get("error", "")
        if active and active.record["id"] == selected and current:
            text = current[0]
        if text != self.log.toPlainText():
            self.log.setPlainText(text)
            self.log.verticalScrollBar().setValue(self.log.verticalScrollBar().maximum())
        mem = psutil.virtual_memory()
        try:
            disk = f"{shutil.disk_usage(Path(self.output.text()).parent).free / 2**30:.1f} GiB"
        except OSError:
            disk = "—"
        self.resources.setText(f"CPU   {psutil.cpu_percent():.0f}%\nRAM   {mem.percent:.0f}%\n" +
                               t("Свободно  ", "Free  ") + disk)

    def closeEvent(self, event):
        if not self.reload.isEnabled():
            event.ignore()
            self.statusBar().showMessage(t("Идёт сканирование.", "Scanning files."), 3000)
            return
        with self.queue.cv:
            if self.queue.active or any(t.record["state"] == "waiting" for t in self.queue.pending.values()):
                event.ignore()
                self.show_page(2)
                self.statusBar().showMessage(t("Дождитесь завершения или отмените задания.",
                                               "Wait for jobs to finish or cancel them."), 5000)
                return
        event.accept()


def main():
    app = QApplication(sys.argv)
    lock = QLockFile(str(ROOT / "desktop_queue.lock"))
    lock.setStaleLockTime(0)
    if not lock.tryLock(0):
        QMessageBox.warning(None, "AnimaMerger", t("Очередь уже занята.", "Desktop queue is already in use."))
        return 1
    window = Desktop()
    window.show()
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
