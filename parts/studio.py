"""Проверка комплектов весов, обмен с интерфейсом и предсказание."""

import os
import shutil
import tempfile
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from config import Config
from parameters import Parameters, check_name


def inspect_pack(folder, classifier_only=False):
    import torch

    from .inference import load_from_folder

    folder = Path(folder).resolve()
    if not (folder / "classifier.pt").is_file() and (folder / "models").is_dir():
        folder = folder / "models"
    if not (folder / "classifier.pt").is_file():
        raise FileNotFoundError("В выбранной папке нет classifier.pt")
    entries, volume_id = [], None
    model, ref = load_from_folder(folder, "classifier")
    names = ref["classes"]
    Parameters(datasets=names, grid=ref["grid"])
    expected = ["classifier"] if classifier_only else ["classifier", *names]
    missing = [f"{n}.pt" for n in expected if not (folder / f"{n}.pt").is_file()]
    if missing:
        raise ValueError("Неполный комплект. Отсутствуют " + ", ".join(missing))
    for name in expected:
        if name == "classifier":
            meta = ref
        else:
            model, meta = load_from_folder(folder, name)
            for k in ("grid", "classes", "config", "image_id"):
                if ref[k] != meta[k]:
                    raise ValueError(f"{name}.pt несовместим с classifier.pt ({k})")
            if volume_id is None:
                volume_id = meta["dataset_id"]
            if volume_id != meta["dataset_id"]:
                raise ValueError("Файлы U-Net относятся к разным выборкам")
            if not 0 < meta["threshold"] < 1:
                raise ValueError(f"Неверный порог в {name}.pt")
        if not all(torch.isfinite(w).all() for w in model.state_dict().values()):
            raise ValueError(f"Вес {name}.pt содержит некорректные числа")
        entries.append(
            {
                k: meta.get(k)
                for k in ("network", "training_count", "epoch", "score", "metric", "threshold")
            }
        )
        del model
    return dict(
        folder=str(folder),
        classes=names,
        entries=entries,
        grid=ref["grid"],
        image_id=ref["image_id"],
        volume_id=volume_id,
        config=ref["config"],
        classifier_only=classifier_only,
    )


def import_zip(source, library):
    """Извлекаем только файлы весов, сохраняя исходный ZIP без изменений."""
    library = Path(library)
    library.mkdir(parents=True, exist_ok=True)
    folder = Path(tempfile.mkdtemp(prefix="pack-", dir=library))
    try:
        seen = set()
        total = 0
        with ZipFile(source) as z:
            for item in z.infolist():
                if item.is_dir() or not item.filename.endswith(".pt"):
                    continue
                name = Path(item.filename).name
                check_name(name[:-3])
                if name.casefold() in seen:
                    raise ValueError(f"Повторяющиеся веса {name}")
                seen.add(name.casefold())
                total += item.file_size
                if total > 4 * 1024**3 or total > shutil.disk_usage(library).free:
                    raise ValueError("Для большого набора выберите импорт из папки")
                with z.open(item) as src, (folder / name).open("xb") as dest:
                    shutil.copyfileobj(src, dest)
        return inspect_pack(folder, classifier_only=seen == {"classifier.pt"})
    except Exception:
        shutil.rmtree(folder, ignore_errors=True)
        raise


def export_zip(pack, target):
    folder = Path(pack["folder"])
    target = Path(target)
    if target.suffix.lower() != ".zip":
        raise ValueError("Нужен выходной файл ZIP")
    fd, tmp = tempfile.mkstemp(dir=target.parent, suffix=".zip")
    os.close(fd)
    try:
        with ZipFile(tmp, "w", compression=ZIP_DEFLATED, compresslevel=2) as z:
            for item in pack["entries"]:
                name = item["network"]
                check_name(name)
                z.write(folder / f"{name}.pt", arcname=f"{name}.pt")
        os.replace(tmp, target)
    finally:
        Path(tmp).unlink(missing_ok=True)


def generate(job):
    import torch

    from .geometry import export_stl
    from .inference import image_tensor, load_from_folder
    from .surface import scene

    p = Parameters(**job["params"])
    pack, folder = job["pack"], Path(job["pack"]["folder"])
    if p.device == "auto":
        p.device = "cuda" if torch.cuda.is_available() else "cpu"
    if p.device == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA недоступна. Выберите CPU или Авто")
    with torch.inference_mode():
        clf, meta = load_from_folder(folder, "classifier", p.device)
        if meta["image_id"] != pack["image_id"]:
            raise ValueError("На диске изменились веса. Импортируйте их повторно")
        x = image_tensor(p, meta)
        prob = clf(x).softmax(1)[0].cpu()
        classes = meta["classes"]
        ranking = [(classes[i], float(prob[i])) for i in prob.argsort(descending=True).tolist()]
        del clf
        result = dict(ranking=ranking, device=p.device)
        if job["op"] == "classify" or pack["classifier_only"]:
            return result
        name = p.category or ranking[0][0]
        if name not in classes:
            raise ValueError(f"В комплекте нет U-Net {name}")
        net, info = load_from_folder(folder, name, p.device)
        if (
            info["dataset_id"] != pack["volume_id"]
            or info["image_id"] != pack["image_id"]
            or info["classes"] != classes
            or info["config"] != meta["config"]
        ):
            raise ValueError("На диске изменились веса U-Net. Повторите импорт")
        threshold = p.threshold if p.threshold is not None else info["threshold"]
        field = net(x).sigmoid()[0, 0].cpu().numpy()
        target = Path(job["output"]) / "surface.stl"
        export_stl(field, target, threshold, 1 if p.size_mm is None else p.size_mm)
        result.update(scene(target, target.parent))
        result.update(category=name, level=threshold, size_mm=p.size_mm)
        return result


def process(job):
    op = job["op"]
    if op == "inspect":
        return inspect_pack(job["folder"], job.get("classifier_only", False))
    if op == "import":
        return import_zip(job["source"], job["library"])
    if op == "pack":
        export_zip(job["pack"], job["target"])
        return {}
    if op == "open":
        from .surface import scene

        return scene(job["source"], job["output"])
    if op == "export":
        from .surface import export

        export(job["source"], job["target"])
        return {}
    if op in ("generate", "classify"):
        return generate(job)
    if op == "run":
        from main import main

        p = Parameters(**job["params"])
        if p.action not in {"train", "train_classifier", "prepare", "evaluate"}:
            raise ValueError("Неизвестный режим обучения")
        res = main(p, Config(**job["config"]))
        if p.action in {"train", "train_classifier"}:
            return inspect_pack(p.work / "models", p.action == "train_classifier")
        if p.action == "prepare":
            return dict(images=len(res["images"]), pairs=len(res["rows"]))
        return {"overall": res["overall"], "saw": res["classifier_saw_test_images"]}
    raise ValueError("Неизвестная операция")
