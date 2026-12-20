"""Настройки запуска. Измените поля Parameters и выполните python main.py."""
from dataclasses import dataclass
from pathlib import Path


@dataclass
class Parameters:
    # train, prepare, train_classifier, classify, evaluate или predict
    action: str = "train"
    data: Path = Path("data")
    work: Path = Path("studio_runs/run_01")

    # Добавляйте и удаляйте имена папок. Для одной категории пишите ("Nuts",).
    datasets: tuple[str, ...] = (
        "Bearings", "Bushing", "Machine_Key", "Nuts",
    )
    model_format: str = "stp"   # stp → STEP/*.stp или *.step, stl → STL/*.stl
    grid: int = 64              # 32, 48, 64, 96, 128
    allow_open: bool = False    # пробовать заполнение незамкнутых поверхностей
    seed: int = 42

    # True — все фото выбранного формата, включая фото без 3D-модели.
    # False — исключить валидацию и тест для независимой оценки.
    classifier_all_images: bool = True
    cls_epochs: int = 40
    cls_batch: int = 16
    shared_epochs: int = 10     # 0 отключает общую подготовку U-Net
    epochs: int = 40            # для каждой отдельной U-Net
    batch: int = 2
    patience: int = 10          # остановка без улучшений, 0 отключает
    no_prior: bool = False      # отключить среднюю форму класса
    no_amp: bool = False        # отключить смешанную точность на CUDA

    device: str = "auto"        # auto, cpu, cuda
    workers: int = 0
    threads: int | None = None

    # Для classify и predict. Вместо Path можно использовать обычные строки.
    image: Path = Path("part.jpg")
    out: Path = Path("result.stl")
    category: str | None = None     # None — автоматический выбор, либо, например, "Nuts"
    threshold: float | None = None  # None — использовать порог из весов
    size_mm: float | None = None    # наибольший габарит, по умолчанию 1 условная единица
    overwrite: bool = False

    def __post_init__(self):
        for name in ("data", "work", "image", "out"):
            setattr(self, name, Path(getattr(self, name)))
        if self.action not in ("train", "prepare", "train_classifier", "classify", "evaluate", "predict"):
            raise ValueError(f"Неизвестное действие action={self.action!r}")
        self.model_format = self.model_format.lower().lstrip(".")
        if self.model_format == "step":
            self.model_format = "stp"
        if self.model_format not in ("stp", "stl"):
            raise ValueError("model_format должен быть 'stp' или 'stl'")
        if isinstance(self.datasets, str) or not self.datasets:
            raise ValueError('Задайте непустой перечень datasets, например ("Nuts",)')
        self.datasets = tuple(self.datasets)
        seen = {"classifier", "shared"}
        for name in self.datasets:
            check_name(name)
            if name.casefold() in seen:
                raise ValueError(f"Повтор или зарезервированное имя категории: {name}")
            seen.add(name.casefold())
        if self.category is not None:
            check_name(self.category)
            if self.category.casefold() in ("classifier", "shared"):
                raise ValueError("Укажите имя категории для U-Net")
        if self.grid not in (32, 48, 64, 96, 128):
            raise ValueError("Выберите grid из 32, 48, 64, 96, 128")
        if self.device not in ("auto", "cpu", "cuda"):
            raise ValueError("Нужен device из auto, cpu, cuda")
        if min(self.cls_epochs, self.epochs, self.batch, self.cls_batch) < 1:
            raise ValueError("Размеры пакетов и число основных эпох должны быть положительными")
        if min(self.workers, self.seed, self.shared_epochs, self.patience) < 0:
            raise ValueError("workers, seed, shared_epochs и patience должны быть неотрицательными")
        if self.threads is not None and self.threads < 1:
            raise ValueError("threads должен быть положительным")


def check_name(name):
    if (not isinstance(name, str) or not name.strip() or name in (".", "..")
            or any(c in name for c in ("/", "\\", ":", "\0"))):
        raise ValueError(f"Нужно имя одной папки, получено {name!r}")
