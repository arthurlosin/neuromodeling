"""Редактор всех полей Parameters и Config с проверкой и обменом JSON."""

import json
import re
from dataclasses import asdict
from pathlib import Path

from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QFileDialog,
    QFormLayout,
    QLineEdit,
    QMessageBox,
    QPlainTextEdit,
    QScrollArea,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from config import Config
from parameters import Parameters

from .design import button, label, restyle, row

ACTIONS = {
    "train": "Все сети",
    "train_classifier": "Только классификатор",
    "prepare": "Подготовить данные",
    "evaluate": "Оценить качество",
    "predict": "Построить модель",
    "classify": "Определить тип объекта",
}
DEVICES = {"auto": "Авто", "cpu": "CPU", "cuda": "CUDA"}
FORMATS = {"stp": "STEP", "stl": "STL"}
CHOICES = {
    "action": ACTIONS,
    "model_format": FORMATS,
    "device": DEVICES,
    "grid": {i: f"{i}³" for i in (32, 48, 64, 96, 128)},
    "activation": {i: i for i in ("silu", "relu", "gelu", "leaky_relu")},
}
GROUPS = [
    (
        "Данные",
        0,
        {
            "action": "Действие по умолчанию",
            "data": "Данные",
            "work": "Результатоы",
            "datasets": "Категории по одной в строке",
            "model_format": "Исходная геометрия",
            "grid": "Размерность сетки",
            "allow_open": "Пробовать незамкнутые сетки",
            "seed": "SEED",
        },
    ),
    (
        "Обучение",
        0,
        {
            "classifier_all_images": "Все избражения для классификатора",
            "cls_epochs": "EPOCHS для классификатора",
            "cls_batch": "BATCH для классификатора",
            "shared_epochs": "Общие EPOCHS U-Net",
            "epochs": "EPOCHS для каждой U-Net",
            "batch": "Пакет U-Net",
            "patience": "Терпение ранней остановки",
            "no_prior": "Отключить среднюю форму",
            "no_amp": "Отключить смешанную точность",
            "device": "Устройство",
            "workers": "Процессы чтения",
            "threads": "Потоки CPU",
        },
    ),
    (
        "Прогноз",
        0,
        {
            "image": "Входное изображение",
            "out": "Файл для экспорта",
            "category": "Класс вручную",
            "threshold": "Порог поверхности (0…1)",
            "size_mm": "Наибольший размер, мм",
            "overwrite": "Разрешить замену файла",
        },
    ),
    (
        "Архитектура",
        1,
        {
            "encoder_channels": "Каналы кодировщика",
            "decoder_channels": "Каналы декодировщика",
            "skip_channels": "Каналы пропускных связей",
            "pool_size": "Размер пулинга",
            "bottleneck_side": "Сторона начального объёма",
            "classifier_hidden": "Скрытый слой классификатора",
            "unet_hidden": "Скрытый слой U-Net",
            "classifier_dropout": "Dropout классификатора",
            "unet_dropout": "Dropout U-Net",
            "activation": "Функция активации",
            "prior_weight": "Вес средней формы",
            "prior_epsilon": "Ограничение вероятности",
        },
    ),
    (
        "Оптимизация",
        1,
        {
            "classifier_lr": "Скорость классификатора",
            "shared_lr": "Скорость общей U-Net",
            "unet_lr": "Скорость отдельной U-Net",
            "weight_decay": "Регуляризация AdamW",
            "min_lr_fraction": "Минимальная доля скорости",
            "gradient_clip": "Ограничение градиента",
            "thresholds": "Пороги валидации",
        },
    ),
]
OPTIONAL = {"threads": int, "size_mm": float, "threshold": float, "category": str}


def combo(values):
    box = QComboBox()
    for key, text in values.items():
        box.addItem(text, key)
    return box


def select(box, val):
    i = box.findData(val)
    box.setCurrentIndex(max(0, i))


def encode(p, c):
    return json.dumps(
        dict(parameters=asdict(p), config=asdict(c)),
        default=str,
        ensure_ascii=False,
        indent=2,
        allow_nan=False,
    )


def decode(s):
    data = json.loads(s)
    return Parameters(**data["parameters"]), Config(**data["config"])


def parse_names(s):
    return tuple(name.strip() for name in re.split(r"[,;\n]+", s) if name.strip())


class Options(QDialog):
    def __init__(self, parent, p, c, dark):
        super().__init__(parent)
        self.setWindowTitle("Параметры PartUNet")
        self.resize(770, 665)
        box = QVBoxLayout(self)
        box.setContentsMargins(22, 21, 22, 20)
        box.setSpacing(12)
        self.heading = label("Параметры", "title")
        self.module = label("", "tag")
        box.addLayout(row(self.heading, None, self.module))
        self.pages = QTabWidget()
        box.addWidget(self.pages, 1)
        self.editors = {}
        self.defaults = [Parameters(), Config()]
        for title, section, pairs in GROUPS:
            scroll = QScrollArea()
            scroll.setWidgetResizable(True)
            body = QWidget()
            form = QFormLayout(body)
            form.setContentsMargins(18, 18, 18, 18)
            form.setVerticalSpacing(10)
            form.setHorizontalSpacing(26)
            form.setFieldGrowthPolicy(QFormLayout.AllNonFixedFieldsGrow)
            for key, caption in pairs.items():
                val = getattr(self.defaults[section], key)
                if key in CHOICES:
                    edit = combo(CHOICES[key])
                elif key == "datasets":
                    edit = QPlainTextEdit()
                    edit.setFixedHeight(92)
                elif isinstance(val, bool):
                    edit = QCheckBox()
                else:
                    edit = QLineEdit()
                    if key in OPTIONAL:
                        edit.setPlaceholderText("Авто")
                edit.setToolTip(key)
                self.editors[key] = edit
                title_label = label(caption)
                title_label.setToolTip(key)
                if isinstance(val, Path):
                    pick = button("", "folder", tip="Выбрать путь")
                    pick.clicked.connect(lambda _, k=key: self.browse(k))
                    line = row(edit, pick)
                    line.setStretch(0, 1)
                    form.addRow(title_label, line)
                else:
                    form.addRow(title_label, edit)
            scroll.setWidget(body)
            self.pages.addTab(scroll, title)
        self.note = label("", "small")
        self.note.setWordWrap(True)
        box.addWidget(self.note)
        self.pages.currentChanged.connect(self.change)
        self.change(0)
        read = button("Из JSON", "import")
        write = button("В JSON", "export")
        reset = button("Сбросить", "refresh", "flat")
        dismiss = button("Отмена")
        submit = button("Применить", role="primary")
        submit.setDefault(True)
        box.addLayout(row(read, write, reset, None, dismiss, submit))
        dismiss.clicked.connect(self.reject)
        submit.clicked.connect(self.apply)
        reset.clicked.connect(lambda: self.fill(*self.defaults))
        read.clicked.connect(self.load_file)
        write.clicked.connect(self.save_file)
        self.fill(p, c)
        restyle(self, dark)

    def change(self, i):
        self.module.setText("parameters.py" if i < 3 else "config.py")
        self.note.setText(
            [
                "Укажите новую папку результатов при смене категорий, сетки или параметров обучения.",
                "Для независимой оценки отключите обучение классификатора на всех фото. Пустое поле потоков означает автоматический выбор.",
                "Пустые поля выбирают класс и порог из весов. Без габарита размер нормируется к единице. Файл экспорта служит подсказкой в диалоге сохранения.",
                "По четыре числа каналов через запятую. При предсказании используется архитектура, сохранённая в весах.",
                "Дробную часть отделяйте точкой. Несколько порогов валидации можно перечислить через запятую.",
            ][i]
        )

    def browse(self, key):
        edit = self.editors[key]
        if key in ("data", "work"):
            path = QFileDialog.getExistingDirectory(self, "Выбор папки", edit.text())
        elif key == "image":
            path = QFileDialog.getOpenFileName(
                self, "Входное фото", edit.text(), "Фото (*.jpg *.jpeg *.png)"
            )[0]
        else:
            path = QFileDialog.getSaveFileName(
                self, "Файл результата", edit.text(), "Модель (*.stl *.step *.stp)"
            )[0]
        if path:
            edit.setText(path)

    def fill(self, p, c):
        for obj in (p, c):
            for key, val in asdict(obj).items():
                e = self.editors[key]
                if key in CHOICES:
                    select(e, val)
                elif key == "datasets":
                    e.setPlainText("\n".join(val))
                elif isinstance(e, QCheckBox):
                    e.setChecked(val)
                elif isinstance(val, (tuple, list)):
                    e.setText(", ".join(map(str, val)))
                else:
                    e.setText("" if val is None else str(val))

    def read(self):
        values = [{}, {}]
        for i, (_, section, pairs) in enumerate(GROUPS):
            for key, title in pairs.items():
                e = self.editors[key]
                default = getattr(self.defaults[section], key)
                try:
                    if key in CHOICES:
                        v = e.currentData()
                    elif key == "datasets":
                        v = parse_names(e.toPlainText())
                    elif isinstance(e, QCheckBox):
                        v = e.isChecked()
                    elif isinstance(default, tuple):
                        v = tuple(type(default[0])(x) for x in re.split(r"[,;\s]+", e.text().strip()))
                    elif key in OPTIONAL and not e.text().strip():
                        v = None
                    else:
                        cast = OPTIONAL.get(key, type(default))
                        v = cast(
                            e.text().strip().replace(",", ".") if cast is float else e.text().strip()
                        )
                    if key == "size_mm" and v is not None and not v > 0:
                        raise ValueError()
                    if key == "threshold" and v is not None and not 0 < v < 1:
                        raise ValueError()
                except (TypeError, ValueError):
                    self.pages.setCurrentIndex(i)
                    e.setFocus()
                    raise ValueError(f"Проверьте значение поля «{title}»") from None
                values[section][key] = v
        p, c = Parameters(**values[0]), Config(**values[1])
        encode(p, c)
        return p, c

    def apply(self):
        try:
            self.result_pair = self.read()
            self.accept()
        except Exception as exc:
            QMessageBox.warning(self, "Параметры", str(exc))

    def load_file(self):
        path = QFileDialog.getOpenFileName(self, "Загрузить настройки", "", "JSON (*.json)")[0]
        if path:
            try:
                self.fill(*decode(Path(path).read_text(encoding="utf-8")))
            except Exception as exc:
                QMessageBox.warning(self, "Не удалось загрузить", str(exc))

    def save_file(self):
        try:
            text = encode(*self.read())
            path = QFileDialog.getSaveFileName(
                self, "Сохранить настройки", "settings.json", "JSON (*.json)"
            )[0]
            if path:
                Path(path).write_text(text, encoding="utf-8")
        except Exception as exc:
            QMessageBox.warning(self, "Не удалось сохранить", str(exc))
