"""Две выборки. Классификатору доступны снимки, U-Net нужны также объёмы."""
import hashlib
import json
import os
import random
from collections import defaultdict
from pathlib import Path
from zipfile import BadZipFile

import numpy as np
from PIL import Image, ImageOps

from . import FORMAT


def write_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False),
                    encoding="utf-8")
    os.replace(temp, path)


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def fingerprint(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()


def read_rgb(path, side):
    with Image.open(path) as src:
        img = ImageOps.exif_transpose(src)
        # Прозрачный фон PNG отображаем белым, а не скрытым цветом пикселей.
        if "A" in img.getbands() or "transparency" in img.info:
            rgba = img.convert("RGBA")
            img = Image.new("RGB", rgba.size, "white")
            img.paste(rgba, mask=rgba.getchannel("A"))
        else:
            img = img.convert("RGB")
        img = ImageOps.contain(img, (side, side), Image.Resampling.LANCZOS)
        w, h = img.size
        corners = [img.getpixel((x, y)) for x in (0, w - 1) for y in (0, h - 1)]
        color = tuple(int(x) for x in np.median(corners, axis=0))
        out = Image.new("RGB", (side, side), color)
        out.paste(img, ((side - w) // 2, (side - h) // 2))
        return np.array(out, dtype=np.uint8)


def files_in(folder, extensions):
    if not folder.is_dir():
        return []
    return sorted(p for p in folder.iterdir()
                  if p.is_file() and p.suffix.casefold() in extensions)


def image_files(folder):
    # Правило применяется отдельно к каждой папке, не к каждому имени.
    return files_in(folder, {".jpg", ".jpeg"}) or files_in(folder, {".png"})


def split_rows(rows, seed):
    """Одинаковые снимки или 3D-файлы внутри класса остаются вместе."""
    parent = list(range(len(rows)))

    def root(i):
        while i != parent[i]:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for field in ("image_sha", "shape_sha"):
        first = {}
        for i, row in enumerate(rows):
            if field in row:
                j = first.setdefault(row[field], i)
                parent[root(i)] = root(j)
    groups = defaultdict(list)
    for i, row in enumerate(rows):
        groups[root(i)].append(row)
    ordered = list(groups.values())
    random.Random(seed).shuffle(ordered)
    n = len(ordered)
    k = max(1, round(0.1 * n))
    n_test, n_val = (k if n >= 3 else 0), (k if n >= 2 else 0)
    for i, group in enumerate(ordered):
        split = "test" if i < n_test else "val" if i < n_test + n_val else "train"
        for row in group:
            row["split"] = split


def cache_image(cfg, file, label):
    key = digest(file)
    rel = f"cache/v{FORMAT}_{cfg.grid}/images/{key}.npy"
    path = cfg.work / rel
    valid = False
    if path.is_file():
        try:
            rgb = np.load(path, allow_pickle=False)
            valid = rgb.shape == (cfg.grid * 2, cfg.grid * 2, 3) and rgb.dtype == np.uint8
        except (OSError, ValueError, EOFError):
            pass
    if not valid:
        rgb = read_rgb(file, 2 * cfg.grid)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp.npy")
        np.save(tmp, rgb, allow_pickle=False)
        os.replace(tmp, path)
    return dict(label=label, name=file.name, image_cache=rel, image_sha=key, split="train")


def cache_volume(cfg, file):
    from .geometry import voxelize
    key = digest(file)
    rel = f"cache/v{FORMAT}_{cfg.grid}/{cfg.model_format}_{int(cfg.allow_open)}/{key}.npz"
    path = cfg.work / rel
    if path.is_file():
        try:
            with np.load(path, allow_pickle=False) as d:
                if d["vox"].shape == (cfg.grid,) * 3:
                    return rel, key, d["extent"].tolist(), d["warnings"].tolist()
        except (OSError, ValueError, KeyError, EOFError, BadZipFile):
            pass
    vox, spans, warnings = voxelize(file, cfg.grid, cfg.allow_open)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, vox=vox, extent=spans, warnings=np.array(warnings, dtype=str))
    os.replace(tmp, path)
    return rel, key, spans, warnings


def pairs_for_class(cfg, folder, images, issues):
    if cfg.model_format == "stp":
        subdir, extensions = "STEP", {".stp", ".step"}
    else:
        subdir, extensions = "STL", {".stl"}
    meshes, photos = defaultdict(list), defaultdict(list)
    for path in files_in(folder / subdir, extensions):
        meshes[path.stem.casefold()].append(path)
    for photo in images:
        photos[Path(photo["name"]).stem.casefold()].append(photo)
    group = []
    for key in sorted(set(photos) | set(meshes)):
        pair = f"{folder.name}/{key}"
        if len(photos[key]) != 1 or len(meshes[key]) != 1:
            issues.append([pair, "пропуск U-Net",
                           f"снимков {len(photos[key])}, моделей в {subdir} {len(meshes[key])}"])
            continue
        file = meshes[key][0]
        try:
            cache, sha, dims, warnings = cache_volume(cfg, file)
        except (OSError, ValueError, RuntimeError) as err:
            issues.append([pair, "пропуск U-Net", str(err)])
            continue
        for warning in warnings:
            issues.append([pair, "предупреждение", warning])
        group.append(dict(photos[key][0], shape_sha=sha, shape_name=file.name,
                          cache=cache, extent_xyz=dims))
    return group


def prepare(cfg, images_only=False):
    if not cfg.data.is_dir():
        raise ValueError(f"Нет папки {cfg.data.resolve()}. Проверьте Parameters.data")
    images, rows, issues, errors = [], [], [], []
    seen = {}
    for label, name in enumerate(cfg.datasets):
        folder = cfg.data / name
        photos = []
        for file in image_files(folder):
            try:
                photo = cache_image(cfg, file, label)
            except (OSError, ValueError, RuntimeError, Image.DecompressionBombError) as err:
                issues.append([f"{name}/{file.name}", "ошибка фото", str(err)])
                continue
            other = seen.setdefault(photo["image_sha"], name)
            if other != name:
                issues.append([f"{name}/{file.name}", "предупреждение", f"то же фото в {other}"])
            photos.append(photo)
        if not photos:
            errors.append(f"{folder}: нет читаемых изображений JPG/JPEG или PNG")
        images.extend(photos)
        if images_only:
            if not cfg.classifier_all_images:
                split_rows(photos, cfg.seed + label)
            print(f"{name:24} {len(photos):4} фото")
            continue

        group = pairs_for_class(cfg, folder, photos, issues)
        if not group:
            errors.append(f"{folder}: нет пар для U-Net в режиме {cfg.model_format}. "
                          "Для одних фотографий выберите action='train_classifier'")
        split_rows(group, cfg.seed + label)
        rows.extend(group)
        nums = [sum(r["split"] == part for r in group) for part in ("train", "val", "test")]
        if group and not nums[2]:
            issues.append([name, "предупреждение", "меньше трёх независимых групп, тест отсутствует"])
        print(f"{name:24} {len(photos):4} фото   {len(group):4} пар   train/val/test {nums}",
              flush=True)

    if not cfg.classifier_all_images:
        # Отложенные снимки и их точные копии не попадут в обучение
        # классификатора даже в том случае, если одна из копий без 3D-пары.
        held = {r["image_sha"]: r["split"] for r in (images if images_only else rows)
                if r["split"] != "train"}
        for photo in images:
            photo["split"] = held.get(photo["image_sha"], "train")
        labels = {r["label"] for r in images if r["split"] == "train"}
        if len(labels) < len(cfg.datasets):
            errors.append("После исключения одинаковых снимков не в каждом классе остались фото для обучения")

    report = cfg.work / ("classifier_issues.json" if images_only else "issues.json")
    write_json(report, {"errors": errors, "issues": issues})
    if issues:
        print(f"Замечаний: {len(issues)}. Подробности в {report}")
    if errors:
        raise ValueError("Проверьте данные.\n" + "\n".join(errors))

    spec = dict(format=FORMAT, grid=cfg.grid, seed=cfg.seed, classes=list(cfg.datasets),
                classifier_all_images=cfg.classifier_all_images, images=images)
    spec["image_id"] = fingerprint(spec)
    spec.update(rows=rows, model_format=None if images_only else cfg.model_format)
    spec["id"] = fingerprint(spec)
    manifest = cfg.work / ("classifier_manifest.json" if images_only else "manifest.json")
    if manifest.exists() and any((cfg.work / "models").glob("*.pt")):
        old = json.loads(manifest.read_text(encoding="utf-8"))
        if old["id"] != spec["id"]:
            raise ValueError("Здесь уже обучались другие сети. Задайте новый каталог Parameters.work")
    write_json(manifest, spec)
    n = sum(r["split"] == "train" for r in images)
    print(f"Классификатор: {n} из {len(images)} изображений для обучения")
    return spec
