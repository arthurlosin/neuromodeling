"""Загрузка настроек из весов, выбор сети, экспорт и оценка."""
import numpy as np
import torch

from config import Config
from parameters import check_name
from .data import read_rgb, write_json
from .learning import class_average, input_tensor, iou, loader
from .models import Classifier, PartUNet
from .train import load_checkpoint


def load_model(work, name, device, dataset_id=None):
    return load_from_folder(work / "models", name, device, dataset_id)


def load_from_folder(folder, name, device="cpu", dataset_id=None):
    check_name(name)
    p = load_checkpoint(folder / f"{name}.pt", name, dataset_id)
    config = Config(**p["config"])
    if name != "classifier" and name not in p["classes"]:
        raise ValueError(f"Категория {name} отсутствует в сохранённых весах")
    model = (Classifier(len(p["classes"]), config) if name == "classifier"
             else PartUNet(p["grid"], config))
    model.load_state_dict(p.pop("state"))
    return model.to(device).eval(), p


def image_tensor(p, meta):
    rgb = read_rgb(p.image, 2 * meta["grid"])
    return input_tensor(rgb).unsqueeze(0).to(p.device)


def route(p):
    model, meta = load_model(p.work, "classifier", p.device)
    x = image_tensor(p, meta)
    probs = model(x).softmax(1)[0].cpu()
    classes = meta["classes"]
    top = probs.topk(min(3, len(classes))).indices.tolist()
    print("Оценки классификатора:", ", ".join(f"{classes[i]} {probs[i]:.1%}" for i in top))
    if float(probs[top[0]]) < 0.5:
        print("Неуверенный выбор. При необходимости задайте Parameters.category.")
    return classes[top[0]], meta, x


@torch.inference_mode()
def classify(p):
    return route(p)[0]


@torch.inference_mode()
def predict(p):
    from .geometry import export_stl
    if p.image.resolve() == p.out.resolve():
        raise ValueError("Нельзя перезаписать входное изображение")
    if p.out.exists() and not p.overwrite:
        raise FileExistsError(f"{p.out} уже существует. Выберите другой путь или overwrite=True")
    if p.category is None:
        name, meta, x = route(p)
        expert, info = load_model(p.work, name, p.device)
        for key in ("image_id", "classes", "grid", "config"):
            if meta[key] != info[key]:
                raise ValueError("Классификатор и U-Net относятся к разным запускам")
    else:
        name = p.category
        expert, info = load_model(p.work, name, p.device)
        x = image_tensor(p, info)
    level = p.threshold if p.threshold is not None else info["threshold"]
    prob = expert(x).sigmoid()[0, 0].cpu().numpy()
    print(f"U-Net: {name}, порог: {level:.2f}, сетка: {info['grid']}³")
    result = export_stl(prob, p.out, level, p.size_mm if p.size_mm is not None else 1.)
    unit = "мм" if p.size_mm is not None else "нормированных единиц"
    extents = " × ".join(f"{v:.4g}" for v in result["extent_xyz"])
    print(f"{p.out}: {result['triangles']} треугольников, XYZ = {extents} {unit}")
    if result["problem_edges"]:
        print("Внимание, найдены проблемные рёбра:", result["problem_edges"])
    return name, result


@torch.inference_mode()
def evaluate(p, spec):
    classes = spec["classes"]
    rows = [r for r in spec["rows"] if r["split"] == "test"]
    if not rows:
        raise ValueError("Нет тестовых пар. Для теста нужны хотя бы три независимые пары в классе")
    if spec["classifier_all_images"]:
        print("Внимание! Классификатор видел эти снимки при обучении. "
              "Оценка каскада не является независимой. Для независимого теста "
              "обучите заново с classifier_all_images=False в другой папке work.")
    model, _ = load_model(p.work, "classifier", p.device, spec["image_id"])
    predictions = []
    for x, _ in loader(p, rows, p.batch, classification=True):
        predictions.extend(model(x.to(p.device)).argmax(1).tolist())
    del model
    records = [dict(image=r["name"], true=classes[r["label"]], predicted=classes[k])
               for r, k in zip(rows, predictions)]
    for label, cls in enumerate(classes):
        indices = [i for i, r in enumerate(rows) if label in (r["label"], predictions[i])]
        if not indices:
            continue
        model, meta = load_model(p.work, cls, p.device, spec["id"])
        subset = [rows[i] for i in indices]
        template = class_average(p.work, spec, label)
        cursor = 0
        for x, y in loader(p, subset, p.batch):
            prob = model(x.to(p.device)).sigmoid()
            scores = iou(prob, y.to(p.device), meta["threshold"]).tolist()
            baseline = iou(template.expand_as(y), y, 0.5).tolist()
            for s, base in zip(scores, baseline):
                k = indices[cursor]
                cursor += 1
                if predictions[k] == label:
                    records[k]["routed_iou"] = s
                if rows[k]["label"] == label:
                    records[k]["known_iou"] = s
                    records[k]["template_iou"] = base
        del model

    def summarize(items):
        if not items:
            return {"n": 0}
        return dict(n=len(items), accuracy=float(np.mean([r["true"] == r["predicted"] for r in items])),
                    template_iou=float(np.mean([r["template_iou"] for r in items])),
                    known_iou=float(np.mean([r["known_iou"] for r in items])),
                    routed_iou=float(np.mean([r["routed_iou"] for r in items])))

    by_class = {cls: summarize([r for r in records if r["true"] == cls]) for cls in classes}
    overall = summarize(records)
    report = dict(dataset_id=spec["id"], classifier_saw_test_images=spec["classifier_all_images"],
                  overall=overall, by_class=by_class, samples=records)
    write_json(p.work / "test.json", report)
    print(f"Пар: {overall['n']}. Accuracy: {overall['accuracy']:.2%}, "
          f"IoU шаблона класса: {overall['template_iou']:.4f}, "
          f"IoU с известным классом: {overall['known_iou']:.4f}, "
          f"IoU всего каскада: {overall['routed_iou']:.4f}")
    print(f"Результаты по классам и примерам: {p.work / 'test.json'}")
    return report
