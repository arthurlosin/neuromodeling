"""python -m tests.gui_smoke . Проверка GUI и реального фонового процесса."""

import os
import sys
import tempfile
import time
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from PySide6.QtCore import QSettings
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QFileDialog, QMessageBox

from tests.fixtures import make_demo
from ui.options import Options, select
from ui.window import INCLUDED, ROOT, Window


def run(root):
    app = QApplication.instance() or QApplication(sys.argv)
    app.setStyle("Fusion")
    s = QSettings(str(root / "ui.ini"), QSettings.IniFormat)
    w = Window(s)
    w.resize(1150, 780)
    w.show()
    errors = []

    def wait():
        end = time.monotonic() + 180
        QTest.qWait(100)
        while w.job:
            assert time.monotonic() < end, w.train.log.toPlainText()
            QTest.qWait(80)
        app.processEvents()
        assert not errors, errors
        print(w.status.text(), flush=True)

    with patch.object(QMessageBox, "warning", side_effect=lambda parent, title, t: errors.append(t)):
        try:
            wait()
            assert w.pack and w.pack["classes"] == ["Bearings", "Bushing", "Machine_Key", "Nuts"]
            assert w.train.table.rowCount() == 5
            opts = Options(w, w.p, w.c, w.dark)
            assert opts.read() == (w.p, w.c)
            opts.editors["cls_epochs"].setText("2")
            opts.editors["unet_dropout"].setText("0.12")
            p, c = opts.read()
            assert p.cls_epochs == 2 and c.unet_dropout == 0.12
            opts.close()
            w.view_tab.click()
            w.view.demo.click()
            w.view.scale.setText("22")
            w.view.generate.click()
            wait()
            assert w.output and (w.output / "surface.stl").is_file()
            assert "Nuts" in w.view.model_title.text()
            frame1 = w.view.viewer.grab().toImage()
            w.view.orient(1)
            w.view.plus.click()
            w.view.wire.click()
            assert w.view.viewer.grab().toImage() != frame1
            w.sun.click()
            assert not w.dark
            stl = root / "detal.stl"
            with patch.object(QFileDialog, "getSaveFileName", return_value=(str(stl), "STL (*.stl)")):
                w.view.export.click()
                wait()
            assert stl.read_bytes() == (w.output / "surface.stl").read_bytes()
            archive = root / "models.zip"
            with patch.object(
                QFileDialog, "getSaveFileName", return_value=(str(archive), "ZIP (*.zip)")
            ):
                w.pack_export()
                wait()
            w.submit(
                dict(op="import", source=str(archive), library=str(root / "library")), "Проверка ZIP"
            )
            wait()
            assert Path(w.pack["folder"]).is_relative_to(root)
            for file in INCLUDED.glob("*.pt"):
                assert file.read_bytes() == (Path(w.pack["folder"]) / file.name).read_bytes()
            with patch.object(
                QFileDialog, "getOpenFileName", return_value=(str(ROOT / "examples/Nut.step"), "")
            ):
                w.pick_3d()
                wait()
            assert w.output and w.view.viewer.data is not None
            w.train_tab.click()
            data, work = root / "data", root / "new_dataset"
            make_demo(data, ("A", "B"), 4)
            w.p = replace(
                w.p,
                data=data,
                work=work,
                datasets=("A", "B"),
                epochs=1,
                cls_epochs=1,
                grid=32,
                shared_epochs=1,
                model_format="stl",
                device="cpu",
                threads=2,
                classifier_all_images=False,
            )
            w.train.fill(w.p)
            select(w.train.mode, "prepare")
            w.train.start.click()
            wait()
            assert (work / "manifest.json").exists()
            select(w.train.mode, "train")
            w.train.start.click()
            wait()
            assert w.pack["classes"] == ["A", "B"]
            assert len(list((work / "models").glob("*.pt"))) == 3
            select(w.train.mode, "evaluate")
            w.train.start.click()
            wait()
            assert (work / "test.json").exists()
            w.view_tab.click()
            w.open_photo(data / "A" / "test.0.JPG")
            select(w.view.category, "B")
            w.view.generate.click()
            wait()
            assert w.output and w.view.model_title.text().endswith("B")
            with patch.object(
                QFileDialog, "getOpenFileName", return_value=(str(INCLUDED / "classifier.pt"), "")
            ):
                w.pick_weights()
                wait()
            assert w.pack["folder"] == str(INCLUDED)
            print("OK — GUI, импорт, экспорт, обучение и прогноз")
        finally:
            if w.job:
                w.job = None
            w.close()
            app.processEvents()


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        run(Path(tmp))
