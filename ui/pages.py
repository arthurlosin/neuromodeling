"""Две рабочие вкладки PartUNet Studio."""

from dataclasses import replace
from pathlib import Path

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QColor, QImageReader, QPixmap
from PySide6.QtWidgets import (
    QAbstractItemView,
    QComboBox,
    QFileDialog,
    QGridLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QPlainTextEdit,
    QProgressBar,
    QScrollArea,
    QSizePolicy,
    QSplitter,
    QStackedWidget,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from .design import button, label, palette, panel, row
from .options import ACTIONS, CHOICES, combo, parse_names, select
from .viewer import Viewer


def field(lay, title, edit, extra=None):
    lay.addWidget(label(title, "sub"))
    if extra:
        h = row(edit, extra, gap=6)
        h.setStretch(0, 1)
        lay.addLayout(h)
    else:
        lay.addWidget(edit)


class Training(QWidget):
    def __init__(self):
        super().__init__()
        root = QVBoxLayout(self)
        root.setContentsMargins(24, 18, 24, 20)
        root.setSpacing(16)
        self.settings = button("Параметры", "slider")
        self.next = button("К визуализации", "arrow", "primary")
        root.addLayout(row(label("Обучение", "title"), None, self.settings, self.next))
        body = QHBoxLayout()
        body.setSpacing(16)
        root.addLayout(body, 1)
        left, form = panel(gap=9)
        self.left = left
        left.setMinimumWidth(328)
        left.setMaximumWidth(430)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(left)
        scroll.setMinimumWidth(343)
        scroll.setMaximumWidth(430)
        body.addWidget(scroll, 4)
        form.addWidget(label("Новый запуск", "heading"))
        self.mode = combo({k: v for k, v in ACTIONS.items() if k not in ("predict", "classify")})
        field(form, "Режим", self.mode)
        self.data, self.work = QLineEdit(), QLineEdit()
        for key, title, control in (
            ("data", "Папка с датасетами", self.data),
            ("work", "Папка результатов", self.work),
        ):
            pick = button("", "folder", tip=title)
            pick.clicked.connect(lambda _, k=key: self.browse(k))
            field(form, title, control, pick)
        self.names = QLineEdit()
        self.names.setPlaceholderText("Имена папок через запятую")
        self.edit_names = button("", "list", tip="Изменить категории")
        field(form, "Категории", self.names, self.edit_names)
        grid = QGridLayout()
        grid.setContentsMargins(0, 0, 0, 0)
        grid.setHorizontalSpacing(10)
        grid.setVerticalSpacing(7)
        self.fmt = combo(CHOICES["model_format"])
        self.grid = combo(CHOICES["grid"])
        self.epochs = QLineEdit()
        self.device = combo(CHOICES["device"])
        for i, (title, control) in enumerate(
            [
                ("Источник 3D", self.fmt),
                ("Сетка", self.grid),
                ("Эпох U-Net", self.epochs),
                ("Устройство", self.device),
            ]
        ):
            r, c = divmod(i, 2)
            grid.addWidget(label(title, "sub"), 2 * r, c)
            grid.addWidget(control, 2 * r + 1, c)
            grid.setColumnStretch(c, 1)
        form.addLayout(grid)
        form.addStretch()
        self.start = button("Начать обучение", "play", "primary")
        form.addWidget(self.start)
        self.mode.currentIndexChanged.connect(self.set_mode)
        right = QVBoxLayout()
        right.setSpacing(14)
        body.addLayout(right, 7)
        top, t = panel(gap=10)
        self.count = label("Нет комплекта", "tag")
        self.load_pack = button("Импорт сетей", "import")
        t.addLayout(row(label("Активные сети", "heading"), self.count, None, self.load_pack))
        self.table = QTableWidget(0, 5)
        self.table.setMinimumHeight(154)
        self.table.setShowGrid(False)
        self.table.setHorizontalHeaderLabels(["Сеть", "Роль", "Образцы", "Эпоха", "IoU"])
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table.setSelectionMode(QAbstractItemView.NoSelection)
        self.table.setFocusPolicy(Qt.NoFocus)
        self.table.verticalHeader().hide()
        self.table.verticalHeader().setDefaultSectionSize(35)
        h = self.table.horizontalHeader()
        h.setSectionResizeMode(0, QHeaderView.Stretch)
        h.setDefaultAlignment(Qt.AlignLeft | Qt.AlignVCenter)
        for idx, width in enumerate([0, 142, 88, 73, 78]):
            if idx:
                self.table.setColumnWidth(idx, width)
        t.addWidget(self.table, 1)
        self.source = label("Выберите classifier.pt и соответствующие файлы U-Net.", "small")
        self.source.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        t.addWidget(self.source)
        right.addWidget(top, 3)
        bottom, b = panel(gap=9)
        self.copy = button("", "copy", "flat", "Скопировать журнал")
        self.progress = QProgressBar()
        self.progress.setTextVisible(False)
        self.progress.setFixedHeight(5)
        self.progress.hide()
        self.stage = label("", "sub")
        b.addLayout(row(label("Журнал", "heading"), None, self.stage, self.copy))
        b.addWidget(self.progress)
        self.log = QPlainTextEdit()
        self.log.setReadOnly(True)
        self.log.setObjectName("log")
        self.log.setMaximumBlockCount(2500)
        self.log.setMinimumHeight(66)
        b.addWidget(self.log, 1)
        right.addWidget(bottom, 2)

    def browse(self, key):
        box = getattr(self, key)
        folder = QFileDialog.getExistingDirectory(self, "Выбрать папку", box.text())
        if folder:
            box.setText(folder)
            box.setCursorPosition(0)
            if key == "data":
                dirs = sorted(
                    x.name
                    for x in Path(folder).iterdir()
                    if x.is_dir()
                    and not x.name.startswith(".")
                    and any(f.suffix.lower() in (".jpg", ".jpeg", ".png") for f in x.iterdir())
                )
                if dirs:
                    self.names.setText(", ".join(dirs))
                    self.names.setCursorPosition(0)
                    self.names.setToolTip("\n".join(dirs))

    def set_mode(self):
        mode = self.mode.currentData()
        self.start.setText(
            dict(
                train="Начать обучение",
                train_classifier="Обучить классификатор",
                prepare="Проверить данные",
                evaluate="Оценить качество",
            )[mode]
        )
        self.epochs.setEnabled(mode == "train")
        self.fmt.setEnabled(mode in ("prepare", "train"))

    def fill(self, p):
        select(self.mode, p.action)
        for box, x in [
            (self.data, p.data),
            (self.work, p.work),
            (self.names, ", ".join(p.datasets)),
            (self.epochs, p.epochs),
        ]:
            box.setText(str(x))
            box.setCursorPosition(0)
            box.setToolTip(str(x))
        for box, x in ((self.device, p.device), (self.grid, p.grid), (self.fmt, p.model_format)):
            select(box, x)
        self.set_mode()

    def read(self, p):
        if not (self.data.text().strip() and self.work.text().strip()):
            raise ValueError("Укажите папки данных и результатов")
        return replace(
            p,
            data=self.data.text().strip(),
            work=self.work.text().strip(),
            datasets=parse_names(self.names.text()),
            device=self.device.currentData(),
            model_format=self.fmt.currentData(),
            grid=self.grid.currentData(),
            epochs=int(self.epochs.text()),
        )

    def show_pack(self, pack, dark):
        colors = palette(dark)
        self.count.setText(f"Сетей  ·  {len(pack['entries'])}     {pack['grid']}³")
        self.table.setRowCount(len(pack["entries"]))
        for row_idx, item in enumerate(pack["entries"]):
            classifier = item["network"] == "classifier"
            value = item["score"]
            values = [
                item["network"],
                "Классификатор" if classifier else "U-Net",
                item.get("training_count") or "—",
                item["epoch"],
                "—" if classifier or value is None else f"{value:.1%}",
            ]
            for col, v in enumerate(values):
                cell = QTableWidgetItem(str(v))
                cell.setToolTip(str(v) if col != 4 else "IoU на валидации выбранной эпохи U-Net")
                if col == 4 and not classifier:
                    cell.setForeground(QColor(colors["accent"]))
                if col == 1:
                    cell.setForeground(QColor(colors["mid"]))
                self.table.setItem(row_idx, col, cell)
        self.source.setText("Источник   /   " + pack["folder"])
        self.source.setToolTip(pack["folder"])


class Photo(QLabel):
    opened = Signal(str)
    choose = Signal()

    def __init__(self):
        super().__init__()
        self.setAlignment(Qt.AlignCenter)
        self.setWordWrap(True)
        self.setMinimumSize(175, 150)
        self.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Ignored)
        self.setCursor(Qt.PointingHandCursor)
        self.setAcceptDrops(True)
        self.setToolTip("Нажмите для выбора изображения")
        self.reset()

    def reset(self):
        self.original = None
        self.clear()
        self.setObjectName("photo")
        self.setText("Перетащите фото сюда\nили нажмите для выбора\n\nJPG  ·  JPEG  ·  PNG")
        self.setStyleSheet("")

    def dragEnterEvent(self, e):
        if e.mimeData().hasUrls() and e.mimeData().urls()[0].isLocalFile():
            e.acceptProposedAction()

    def dropEvent(self, e):
        self.opened.emit(e.mimeData().urls()[0].toLocalFile())

    def mouseReleaseEvent(self, e):
        if e.button() == Qt.LeftButton:
            self.choose.emit()

    def load(self, path):
        reader = QImageReader(str(path))
        reader.setAutoTransform(True)
        img = reader.read()
        if img.isNull():
            raise ValueError(reader.errorString())
        self.original = QPixmap.fromImage(img)
        self.setStyleSheet("QLabel#photo{background:white; border:0;border-radius:8px;}")
        self.fit()
        return img.width(), img.height()

    def fit(self):
        if self.original:
            self.setPixmap(
                self.original.scaled(self.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation)
            )

    def resizeEvent(self, e):
        self.fit()


class Visualization(QWidget):
    def __init__(self):
        super().__init__()
        root = QVBoxLayout(self)
        root.setContentsMargins(24, 18, 24, 20)
        root.setSpacing(15)
        self.demo = button("Пример", "spark", "flat")
        self.open = button("Открыть фото", "photo")
        self.generate = button("Создать 3D", "cube", "primary")
        root.addLayout(row(label("Визуализация", "title"), None, self.demo, self.open, self.generate))
        controls, ctl = panel("controls", 12)
        self.category = QComboBox()
        self.category.addItem("Автовыбор", None)
        self.category.setMinimumWidth(160)
        self.scale = QLineEdit()
        self.scale.setPlaceholderText("Авто")
        self.scale.setFixedWidth(90)
        self.scale.setToolTip("Максимальный габарит по XYZ в мм. Пусто — нормированный размер 1.")
        self.level = QLineEdit()
        self.level.setPlaceholderText("Авто")
        self.level.setToolTip("Порог заполненности от 0 до 1. По умолчанию из весов.")
        self.level.setFixedWidth(76)
        self.status = label("Нет модели", "tag")
        ctl.addLayout(
            row(
                label("Класс", "sub"),
                self.category,
                7,
                label("Габарит, мм", "sub"),
                self.scale,
                7,
                label("Порог", "sub"),
                self.level,
                None,
                self.status,
            )
        )
        root.addWidget(controls)
        splitter = QSplitter(Qt.Horizontal)
        splitter.setChildrenCollapsible(False)
        splitter.setHandleWidth(14)
        root.addWidget(splitter, 1)
        left, l = panel(margin=15, gap=12)
        self.photo = Photo()
        self.photo_info = label("JPG или PNG", "small")
        self.photo_info.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        self.clear = button("", "close", "flat", "Убрать изображение")
        l.addLayout(row(label("Изображение", "heading"), None, self.clear))
        l.addWidget(self.photo, 1)
        l.addWidget(self.photo_info)
        splitter.addWidget(left)
        right, r = panel(margin=15, gap=12)
        self.wire = button("", "wire", tip="Показать рёбра треугольников")
        self.wire.setCheckable(True)
        self.minus = button("", "minus", tip="Отдалить")
        self.plus = button("", "plus", tip="Приблизить")
        self.reset = button("", "fit", tip="Сбросить ракурс")
        self.save = button("", "export", tip="Экспорт STL или STEP")
        self.camera = combo({"iso": "Изометрия", "top": "Сверху", "front": "Спереди", "side": "Справа"})
        self.camera.setMinimumWidth(113)
        self.camera.addItem("Свободно", "custom")
        self.camera.model().item(4).setEnabled(False)
        self.model_title = label("3D-модель", "heading")
        self.model_title.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        self.model_title.setMinimumWidth(98)
        titlebar = row(
            self.model_title, self.camera, self.wire, self.minus, self.plus, self.reset, self.save, gap=6
        )
        titlebar.setStretch(0, 1)
        r.addLayout(titlebar)
        self.viewer = Viewer()
        self.placeholder = label("Загрузите фото и создайте модель\nили откройте файл STL / STEP", "sub")
        self.placeholder.setWordWrap(True)
        self.placeholder.setAlignment(Qt.AlignCenter)
        self.empty = button("Открыть 3D", "folder")
        self.stack = QStackedWidget()
        blank, area = panel("controls")
        area.addStretch()
        area.addWidget(self.placeholder)
        area.addLayout(row(None, self.empty, None))
        area.addStretch()
        self.stack.addWidget(blank)
        self.stack.addWidget(self.viewer)
        r.addWidget(self.stack, 1)
        self.mesh_info = label("ЛКМ — вращение   ·   ПКМ — сдвиг   ·   Колесо — масштаб", "small")
        self.mesh_info.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        r.addWidget(self.mesh_info)
        splitter.addWidget(right)
        splitter.setSizes([435, 660])
        splitter.setStretchFactor(0, 1)
        splitter.setStretchFactor(1, 1)
        bottom, bt = panel(margin=14, gap=6)
        self.decision = label("Классификатор", "heading")
        self.ranking = label("Здесь появятся оценки категорий для выбранного изображения.", "sub")
        self.ranking.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self.ranking.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        self.classify = button("Определить класс", "list")
        self.export = button("Экспорт 3D", "export")
        text = QVBoxLayout()
        text.addWidget(self.decision)
        text.addWidget(self.ranking)
        hr = row(self.classify, self.export)
        hr.insertLayout(0, text, 1)
        bt.addLayout(hr)
        root.addWidget(bottom)
        self.reset.clicked.connect(lambda: self.orient(0))
        self.minus.clicked.connect(lambda: self.viewer.magnify(0.8))
        self.plus.clicked.connect(lambda: self.viewer.magnify(1.25))
        self.camera.activated.connect(self.orient)
        self.wire.toggled.connect(self.viewer.toggle_wire)
        self.viewer.changed.connect(self.free_camera)
        self.viewer.setToolTip(
            "Левая кнопка — вращать, правая — сдвигать, колесо — масштаб. Двойной щелчок — сброс."
        )

    def free_camera(self):
        pose = (self.viewer.yaw, self.viewer.tilt)
        views = [(-34, 54), (0, 0), (0, 90), (-90, 90)]
        self.camera.setCurrentIndex(views.index(pose) if pose in views else 4)

    def orient(self, i=0):
        self.camera.setCurrentIndex(i)
        self.viewer.reset(*[(-34, 54), (0, 0), (0, 90), (-90, 90)][i])

    def fill(self, p, pack):
        self.category.clear()
        self.category.addItem("Автовыбор", None)
        for name in pack["classes"] if pack else p.datasets:
            self.category.addItem(name, name)
        select(self.category, p.category)
        self.scale.setText(str(p.size_mm) if p.size_mm is not None else "")
        self.level.setText(str(p.threshold) if p.threshold is not None else "")
        if pack:
            self.status.setText(f"Классы  ·  {len(pack['classes'])}     Сетка  ·  {pack['grid']}³")

    def read(self, p):
        def number(edit):
            value = edit.text().strip().replace(",", ".")
            return float(value) if value else None

        size, level = number(self.scale), number(self.level)
        if size is not None and not 0 < size < float("inf"):
            raise ValueError("Габарит должен быть положительным числом")
        if level is not None and not 0 < level < 1:
            raise ValueError("Порог должен быть строго между 0 и 1")
        return replace(p, category=self.category.currentData(), size_mm=size, threshold=level)

    def show_ranking(self, info):
        ranking = info["ranking"]
        self.decision.setText(f"Прогноз  ·  {ranking[0][0]}    {ranking[0][1]:.1%}")
        rows = [f"{k}   {v:.1%}" for k, v in ranking]
        self.ranking.setText("     ·     ".join(rows))
        self.ranking.setToolTip("\n".join(rows))
