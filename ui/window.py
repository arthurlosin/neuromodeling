"""Главное окно, фоновые задачи и сохранение пользовательских настроек."""

import json
import re
import sys
import tempfile
from dataclasses import asdict, replace
from datetime import datetime
from pathlib import Path

from PySide6.QtCore import (
    QProcess,
    QProcessEnvironment,
    QSettings,
    QStandardPaths,
    QTimer,
)
from PySide6.QtGui import QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QApplication,
    QFileDialog,
    QMainWindow,
    QMenu,
    QMessageBox,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from config import Config
from parameters import Parameters

from .design import apply_theme, button, icon, label, panel, restyle, row
from .options import Options, decode, encode
from .pages import Training, Visualization

ROOT = Path(__file__).resolve().parents[1]
INCLUDED = ROOT / "pretrained" / "models"


class Window(QMainWindow):
    def __init__(self, settings=None):
        super().__init__()
        self.setWindowTitle("PartUNet Studio")
        self.setWindowIcon(icon("logo", "#21b59e", 36))
        self.resize(1280, 830)
        self.setMinimumSize(992, 640)
        self.settings = settings or QSettings("PartUNet", "Studio")
        self.dark = self.settings.value("dark", True, type=bool)
        self.temp = tempfile.TemporaryDirectory(prefix="partunet-")
        self.pack = self.job = self.photo_file = self.output = self.proc = None
        self.closing = False
        self.buffer = b""
        self.generation = 0
        self.backend = ""
        self.rendered = None
        self.p = Parameters()
        self.c = Config()
        try:
            if self.settings.contains("options"):
                self.p, self.c = decode(self.settings.value("options"))
        except (KeyError, ValueError, TypeError):
            pass
        self.make_ui()
        self.train.fill(self.p)
        self.view.fill(self.p, None)
        self.theme()
        self.tab(1 if self.p.action in ("predict", "classify") else 0)
        self.update_buttons()
        self.log("Готово к работе. Расчёты выполняются на этом компьютере.")
        QTimer.singleShot(0, self.initial_load)

    def make_ui(self):
        host = QWidget()
        self.setCentralWidget(host)
        box = QVBoxLayout(host)
        box.setContentsMargins(0, 0, 0, 0)
        box.setSpacing(0)
        bar, layout = panel("bar", 0)
        layout.setContentsMargins(23, 13, 23, 13)
        logo = label()
        logo.setPixmap(icon("logo", "#20b99c", 32).pixmap(32, 32))
        self.train_tab = button("Обучение", "train", "nav")
        self.view_tab = button("Визуализация", "cube", "nav")
        for b in (self.train_tab, self.view_tab):
            b.setCheckable(True)
        self.in_btn = button("Импорт", "import", "menu")
        self.out_btn = button("Экспорт", "export", "menu")
        self.gear = button("", "slider", "flat", "Параметры")
        self.sun = button("", "sun", "flat", "Переключить тему")
        layout.addLayout(
            row(
                logo,
                label("PartUNet", "brand"),
                label("Studio", "small"),
                26,
                self.train_tab,
                self.view_tab,
                None,
                self.in_btn,
                self.out_btn,
                4,
                self.gear,
                self.sun,
                gap=6,
            )
        )
        box.addWidget(bar)
        self.pages = QStackedWidget()
        self.train = Training()
        self.view = Visualization()
        self.pages.addWidget(self.train)
        self.pages.addWidget(self.view)
        box.addWidget(self.pages, 1)
        foot, lay = panel("status", 0)
        lay.setContentsMargins(24, 7, 24, 7)
        self.status = label("Загрузка…", "sub")
        self.status.setMinimumWidth(110)
        self.stop = button("Остановить", "stop", "danger")
        self.stop.hide()
        self.source = label("Комплект не выбран", "small")
        self.dot = label("●", "accent")
        lay.addLayout(row(self.dot, self.status, None, self.stop, 12, self.source))
        box.addWidget(foot)
        im = QMenu(self)
        im.addAction("Комплект весов  ·  PT или ZIP", self.pick_weights)
        im.addAction("Папка с весами", self.pick_folder)
        im.addAction("Встроенный комплект", lambda: self.load_set(INCLUDED))
        im.addSeparator()
        im.addAction("Изображение  ·  JPG или PNG", self.pick_photo)
        im.addAction("Модель  ·  STL или STEP", self.pick_3d)
        self.in_btn.setMenu(im)
        ex = QMenu(self)
        self.as_zip = ex.addAction("Комплект весов  ·  ZIP", self.pack_export)
        self.as_stl = ex.addAction("Модель  ·  STL", lambda: self.export_mesh("stl"))
        self.as_step = ex.addAction("Гранёная поверхность  ·  STEP", lambda: self.export_mesh("step"))
        ex.addSeparator()
        ex.addAction("Журнал  ·  TXT", self.save_log)
        self.out_btn.setMenu(ex)
        self.train_tab.clicked.connect(lambda: self.tab(0))
        self.view_tab.clicked.connect(lambda: self.tab(1))
        self.sun.clicked.connect(self.switch_theme)
        self.gear.clicked.connect(self.options)
        self.train.settings.clicked.connect(self.options)
        self.train.edit_names.clicked.connect(self.options)
        self.train.next.clicked.connect(lambda: self.tab(1))
        self.train.copy.clicked.connect(
            lambda: QApplication.clipboard().setText(self.train.log.toPlainText())
        )
        self.train.load_pack.clicked.connect(self.pick_weights)
        self.train.start.clicked.connect(self.launch_training)
        self.view.open.clicked.connect(self.pick_photo)
        self.view.photo.choose.connect(self.pick_photo)
        self.view.photo.opened.connect(self.open_photo)
        self.view.demo.clicked.connect(lambda: self.open_photo(ROOT / "examples" / "Nut.png"))
        self.view.clear.clicked.connect(self.clear_image)
        self.view.empty.clicked.connect(self.pick_3d)
        self.view.generate.clicked.connect(lambda: self.generate(False))
        self.view.classify.clicked.connect(lambda: self.generate(True))
        self.view.export.clicked.connect(lambda: self.export_mesh())
        self.view.save.clicked.connect(lambda: self.export_mesh())
        self.view.viewer.backend.connect(lambda b: setattr(self, "backend", b))
        self.stop.clicked.connect(self.cancel)
        self.view.category.activated.connect(self.edited)
        self.view.scale.textEdited.connect(self.edited)
        self.view.level.textEdited.connect(self.edited)
        for keys, callback in [
            ("Ctrl+1", lambda: self.tab(0)),
            ("Ctrl+2", lambda: self.tab(1)),
            ("Ctrl+O", self.pick_photo),
            ("Ctrl+,", self.options),
            ("Ctrl+S", lambda: self.export_mesh()),
        ]:
            QShortcut(QKeySequence(keys), self, activated=callback)

    def log(self, line):
        self.train.log.appendPlainText(f"{datetime.now():%H:%M:%S}   {line}")

    def tab(self, i):
        self.pages.setCurrentIndex(i)
        self.train_tab.setChecked(i == 0)
        self.view_tab.setChecked(i == 1)
        restyle(self, self.dark)

    def theme(self):
        apply_theme(QApplication.instance(), self.dark)
        self.sun.setProperty("symbol", "sun" if self.dark else "moon")
        restyle(self, self.dark)
        self.view.viewer.dark = self.dark
        self.view.viewer.refresh()
        if self.pack:
            self.train.show_pack(self.pack, self.dark)
            if Path(self.pack["folder"]) == INCLUDED:
                self.train.source.setText("Встроенный комплект    /    pretrained/models")

    def switch_theme(self):
        self.dark = not self.dark
        self.settings.setValue("dark", self.dark)
        self.theme()

    def persist(self):
        self.settings.setValue("options", encode(self.p, self.c))
        self.settings.sync()

    def options(self):
        if self.job:
            return
        try:
            params = self.view.read(self.train.read(self.p))
            if params.action not in ("predict", "classify"):
                params = replace(params, action=self.train.mode.currentData())
        except ValueError:
            params = self.p
        dialog = Options(self, params, self.c, self.dark)
        if dialog.exec():
            old = self.p
            self.p, self.c = dialog.result_pair
            self.train.fill(self.p)
            self.view.fill(self.p, self.pack)
            self.persist()
            if self.p.action in ("predict", "classify"):
                self.tab(1)
            elif self.p.action != old.action:
                self.tab(0)
            if self.p.image.is_file() and (self.p.image != old.image or not self.photo_file):
                self.open_photo(self.p.image)
            self.note("Параметры сохранены")

    def note(self, text):
        self.log(text)
        self.status.setText(text if len(text) < 91 else text[:87] + "…")
        self.status.setToolTip(text)

    def warn(self, text):
        self.note("Ошибка. " + str(text))
        QMessageBox.warning(self, "PartUNet Studio", str(text)[:1800])

    def initial_load(self):
        folder = self.settings.value("lastPack", "")
        if not folder or not (Path(folder) / "classifier.pt").is_file():
            folder = INCLUDED
        if self.p.action in ("predict", "classify") and self.p.image.is_file():
            self.open_photo(self.p.image)
        if Path(folder).is_dir():
            self.load_set(
                folder, self.settings.value("only", False, type=bool) if folder != INCLUDED else False
            )
        else:
            self.note("Выберите папку с весами или обучите сети")

    def load_set(self, path, only=False):
        self.submit({"op": "inspect", "folder": str(path), "classifier_only": only}, "Проверка весов")

    def pick_weights(self):
        f = QFileDialog.getOpenFileName(
            self,
            "Выберите classifier.pt из папки со всеми сетями или ZIP",
            "",
            "Комплект сетей (classifier.pt *.pt *.zip)",
        )[0]
        if not f:
            return
        file = Path(f)
        if file.suffix.lower() == ".zip":
            lib = Path(QStandardPaths.writableLocation(QStandardPaths.AppLocalDataLocation)) / "packs"
            self.submit(dict(op="import", source=f, library=str(lib)), "Проверка архива")
        else:
            self.load_set(file.parent)

    def pick_folder(self):
        f = QFileDialog.getExistingDirectory(self, "Папка с classifier.pt и U-Net")
        if f:
            self.load_set(f)

    def pick_photo(self):
        if self.job:
            return
        f = QFileDialog.getOpenFileName(
            self,
            "Открыть снимок",
            str(self.p.image.parent),
            "Изображения (*.jpg *.jpeg *.png *.JPG *.JPEG *.PNG)",
        )[0]
        if f:
            self.open_photo(f)

    def open_photo(self, path):
        if self.job:
            return
        try:
            path = Path(path).resolve()
            if path.suffix.lower() not in (".jpg", ".jpeg", ".png"):
                raise ValueError("Выберите изображение JPG или PNG")
            w, h = self.view.photo.load(path)
            self.photo_file = path
            self.p = replace(self.p, image=path)
            self.view.photo_info.setText(f"{path.name}    ·    {w} × {h} px")
            self.view.photo_info.setToolTip(str(path))
            self.clear_scene()
            self.tab(1)
            self.note("Снимок загружен. Выберите «Создать 3D» или «Определить класс».")
        except Exception as exc:
            self.warn(exc)

    def edited(self):
        if self.rendered and self.output and not self.job:
            self.status.setText("Параметры изменились. Нажмите «Создать 3D», чтобы обновить модель.")

    def clear_scene(self):
        self.output = None
        self.rendered = None
        self.view.viewer.clear()
        self.view.model_title.setText("3D-модель")
        self.view.stack.setCurrentIndex(0)
        self.view.mesh_info.setText("ЛКМ — вращение   ·   ПКМ — сдвиг   ·   Колесо — масштаб")
        self.view.decision.setText("Классификатор")
        self.view.ranking.setText("Здесь появятся оценки категорий для выбранного изображения.")
        self.view.ranking.setToolTip("")
        self.update_buttons()

    def clear_image(self):
        self.photo_file = None
        self.view.photo.reset()
        self.view.photo_info.setText("JPG или PNG")
        self.clear_scene()

    def new_folder(self):
        import shutil

        for old in Path(self.temp.name).glob("view-*"):
            if old != self.output:
                shutil.rmtree(old, ignore_errors=True)
        self.generation += 1
        path = Path(self.temp.name) / f"view-{self.generation}"
        path.mkdir()
        return str(path)

    def pick_3d(self):
        f = QFileDialog.getOpenFileName(
            self, "Открыть геометрию", "", "3D-модели (*.stl *.stp *.step *.STL *.STP *.STEP)"
        )[0]
        if f:
            self.tab(1)
            self.submit(dict(op="open", source=f, output=self.new_folder()), "Чтение геометрии")

    def generate(self, only):
        if not self.pack or not self.photo_file or self.job:
            return
        try:
            self.p = self.view.read(
                replace(self.p, image=self.photo_file, device=self.train.device.currentData())
            )
            self.submit(
                dict(
                    op="classify" if only else "generate",
                    pack=self.pack,
                    params=asdict(self.p),
                    output=self.new_folder(),
                ),
                "Определение класса" if only else "Построение объёма и поверхности",
            )
        except Exception as exc:
            self.warn(exc)

    def pack_export(self):
        if not self.pack:
            return
        f = QFileDialog.getSaveFileName(self, "Сохранить сети", "PartUNet-Models.zip", "ZIP (*.zip)")[0]
        if f:
            if not f.lower().endswith(".zip"):
                f += ".zip"
                if Path(f).exists() and not self.confirm_file(f):
                    return
            self.submit(dict(op="pack", pack=self.pack, target=f), "Экспорт весов")

    def confirm_file(self, f):
        return (
            QMessageBox.question(
                self, "Заменить файл?", str(f), QMessageBox.Yes | QMessageBox.No, QMessageBox.No
            )
            == QMessageBox.Yes
        )

    def export_mesh(self, fmt=None):
        if self.job or not self.output:
            return
        if self.rendered:
            try:
                requested = self.view.read(self.p)
                changed = any(
                    getattr(requested, k) != self.rendered[k]
                    for k in ("size_mm", "threshold", "category")
                )
            except ValueError:
                changed = True
            if (
                changed
                and QMessageBox.question(
                    self,
                    "Экспорт показанной модели",
                    "Новые параметры ещё не применены. Сохранить показанную модель с прежними параметрами?",
                    QMessageBox.Yes | QMessageBox.No,
                    QMessageBox.No,
                )
                != QMessageBox.Yes
            ):
                return
        filters = ["STL (*.stl)", "STEP (*.step *.stp)"]
        if fmt == "step" or (not fmt and self.p.out.suffix.lower() in (".step", ".stp")):
            filters.reverse()
        default = self.p.out.with_suffix(".step" if filters[0].startswith("STEP") else ".stl")
        opts = QFileDialog.DontConfirmOverwrite if self.p.overwrite else QFileDialog.Options()
        path, chosen = QFileDialog.getSaveFileName(
            self, "Экспорт модели", str(default), ";;".join(filters), options=opts
        )
        if not path:
            return
        dest = Path(path)
        if (chosen.startswith("STEP") and dest.suffix.lower() not in (".stp", ".step")) or (
            not chosen.startswith("STEP") and dest.suffix.lower() != ".stl"
        ):
            dest = dest.with_suffix(".step" if chosen.startswith("STEP") else ".stl")
            if dest.exists() and not self.p.overwrite and not self.confirm_file(dest):
                return
        self.p = replace(self.p, out=dest)
        self.submit(
            dict(op="export", source=str(self.output / "surface.stl"), target=str(dest)),
            "Сохранение STL" if dest.suffix.lower() == ".stl" else "Сшивание граней STEP",
        )

    def save_log(self):
        f = QFileDialog.getSaveFileName(self, "Сохранить журнал", "log.txt", "Текст (*.txt)")[0]
        if f:
            try:
                Path(f).write_text(self.train.log.toPlainText(), encoding="utf-8")
            except OSError as exc:
                self.warn(exc)

    def launch_training(self):
        try:
            p = replace(self.train.read(self.p), action=self.train.mode.currentData())
            if p.work.resolve().is_relative_to(INCLUDED.parent.resolve()):
                raise ValueError("Выберите папку результатов вне встроенного комплекта")
            self.p = p
            self.persist()
            self.submit(dict(op="run", params=asdict(p), config=asdict(self.c)), self.train.start.text())
        except Exception as exc:
            self.warn(exc)

    def update_buttons(self):
        idle = self.job is None
        scene = idle and bool(self.output)
        image = idle and self.pack is not None and self.photo_file is not None
        for b in (
            self.in_btn,
            self.gear,
            self.train.start,
            self.train.settings,
            self.train.load_pack,
            self.train.edit_names,
            self.view.open,
            self.view.clear,
            self.view.demo,
            self.view.empty,
            self.view.category,
            self.view.scale,
            self.view.level,
            self.view.photo,
        ):
            b.setEnabled(idle)
        self.train.left.setEnabled(idle)
        self.as_zip.setEnabled(idle and bool(self.pack))
        for b in (self.view.export, self.view.save, self.as_step, self.as_stl):
            b.setEnabled(scene)
        for b in (self.view.plus, self.view.minus, self.view.reset, self.view.camera, self.view.wire):
            b.setEnabled(bool(self.output))
        self.view.generate.setEnabled(image and not self.pack["classifier_only"])
        self.view.classify.setEnabled(image)
        self.stop.setVisible(not idle)
        self.train.progress.setVisible(not idle)
        if idle:
            self.train.stage.clear()
        self.dot.setText("●" if idle else "◌")

    def submit(self, job, text):
        if self.job:
            return
        payload = (json.dumps(job, default=str, allow_nan=False) + "\n").encode()
        self.job = job
        self.train.progress.setRange(0, 0)
        self.update_buttons()
        self.note(text + "…")
        if self.proc is None or self.proc.state() == QProcess.NotRunning:
            proc = QProcess(self)
            env = QProcessEnvironment.systemEnvironment()
            env.insert("PYTHONIOENCODING", "utf-8")
            env.insert("PYTHONUTF8", "1")
            proc.setProcessEnvironment(env)
            proc.setProcessChannelMode(QProcess.MergedChannels)
            proc.readyReadStandardOutput.connect(lambda: self.receive(proc))
            proc.finished.connect(lambda code, status: self.exited(proc, code))
            proc.errorOccurred.connect(lambda error: self.proc_error(proc, error))
            self.proc = proc
            self.buffer = b""
            proc.start(sys.executable, ["-u", str(ROOT / "studio_worker.py")])
        self.proc.write(payload)

    def receive(self, proc):
        if proc is not self.proc:
            return
        self.buffer += bytes(proc.readAllStandardOutput())
        while b"\n" in self.buffer:
            line, self.buffer = self.buffer.split(b"\n", 1)
            line = line.decode("utf-8", "replace").strip()
            if not line:
                continue
            if line.startswith("@STUDIO "):
                if self.job:
                    self.finish(json.loads(line[8:]))
                continue
            self.log(re.sub(r"\x1b\[[0-9;]*m", "", line))
            match = re.match(r"(.+?)\s+(\d+)/(\d+) loss=", line)
            if match:
                name, i, n = match.groups()
                self.train.progress.setRange(0, int(n))
                self.train.progress.setValue(int(i))
                self.train.stage.setText(f"{name}   ·   {i} / {n}")
                self.status.setText(f"Обучение   ·   {name}   ·   эпоха {i} из {n}")

    def proc_error(self, proc, error):
        if proc is self.proc and error == QProcess.FailedToStart:
            self.finish({"ok": False, "error": proc.errorString()})

    def exited(self, proc, code):
        if proc is self.proc and self.job and not self.closing:
            self.finish(dict(ok=False, error=f"Процесс завершился с кодом {code}. См. журнал."))

    def display_scene(self, job, info):
        folder = Path(job["output"])
        self.view.viewer.load(folder / "view.npz")
        self.view.model_title.setText(
            "3D-модель" if job["op"] == "open" else "3D  ·  " + info["category"]
        )
        self.view.model_title.setToolTip(
            "Модель из файла" if job["op"] == "open" else "U-Net " + info["category"]
        )
        self.output = folder
        self.view.camera.setCurrentIndex(0)
        self.view.stack.setCurrentIndex(1)
        size = " × ".join(f"{x:.3g}" for x in info["extent"])
        unit = "мм" if info.get("size_mm") else "ед."
        count = f"{info['triangles']:,}".replace(",", " ")
        text = f"{count} треуг.    ·    {size} {unit}    ·    {self.backend}"
        self.view.mesh_info.setText(text)
        self.view.mesh_info.setToolTip(text)
        if job["op"] == "open":
            self.rendered = None
            self.view.decision.setText("Открытая 3D-модель")
            self.view.ranking.setText(str(job["source"]))
            self.view.ranking.setToolTip(str(job["source"]))
            msg = "Модель открыта из файла"
        else:
            self.view.show_ranking(info)
            self.rendered = job["params"]
            msg = f"U-Net   ·   {info['category']}     /     Порог {info['level']:.3g}     /     {info['device'].upper()}"
        if info["problem_edges"]:
            msg += f"     /     Проблемные рёбра: {info['problem_edges']}"
        self.note(msg)

    def finish(self, reply):
        job = self.job
        self.job = None
        self.update_buttons()
        if not reply["ok"]:
            self.warn(reply["error"])
            return
        info = reply["data"]
        op = job["op"]
        try:
            if "entries" in info:
                self.pack = info
                self.settings.setValue("lastPack", info["folder"])
                self.settings.setValue("only", info["classifier_only"])
                self.train.show_pack(info, self.dark)
                if Path(info["folder"]) == INCLUDED:
                    self.train.source.setText("Встроенный комплект    /    pretrained/models")
                if self.p.category not in info["classes"]:
                    self.p = replace(self.p, category=None)
                self.view.fill(self.p, info)
                self.clear_scene()
                n = len(info["entries"])
                self.source.setText(
                    f"Сетей  {n}     /     Категорий  {len(info['classes'])}     /     {info['grid']}³"
                )
                self.note(
                    "Классификатор готов"
                    if info["classifier_only"]
                    else "Комплект проверен и готов к работе"
                )
                self.log("Категории  ·  " + ", ".join(info["classes"]))
            elif op in ("export", "pack"):
                self.note(f"Сохранено  ·  {job['target']}")
            elif op == "run" and "images" in info:
                self.note(f"Подготовлено изображений: {info['images']}, пар: {info['pairs']}")
            elif op == "run":
                result = info["overall"]
                msg = f"Accuracy {result['accuracy']:.1%}   /   IoU каскада {result['routed_iou']:.1%}"
                if info["saw"]:
                    msg += "   /   Классификатор видел тестовые фото"
                self.note(msg)
            elif op == "classify":
                self.view.show_ranking(info)
                self.note(f"Прогноз классификатора   ·   {info['ranking'][0][0]}")
            else:
                self.display_scene(job, info)
        except Exception as exc:
            self.warn(exc)
        self.update_buttons()

    def cancel(self):
        task = self.job
        if (
            task
            and QMessageBox.question(
                self,
                "Остановить процесс?",
                "Незавершённая сеть при повторном запуске начнёт обучение заново.",
                QMessageBox.Yes | QMessageBox.No,
                QMessageBox.No,
            )
            == QMessageBox.Yes
            and task is self.job
        ):
            self.job = None
            proc, self.proc = self.proc, None
            proc.kill()
            proc.waitForFinished(2500)
            self.update_buttons()
            self.note("Задача остановлена")

    def closeEvent(self, event):
        if self.job:
            self.cancel()
            if self.job:
                event.ignore()
                return
        self.closing = True
        if self.proc:
            self.proc.closeWriteChannel()
            if not self.proc.waitForFinished(900):
                self.proc.kill()
                self.proc.waitForFinished(2500)
        self.temp.cleanup()
        event.accept()
