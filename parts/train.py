"""Обучение классификатора на фото и отдельных U-Net на парах."""
import csv
import math
import os
import random
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from config import Config
from . import FORMAT
from .learning import class_average, loader, validate_3d, validate_classifier, volume_loss
from .models import Classifier, PartUNet


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)


def load_checkpoint(path: Path, name, dataset_id=None):
    if not path.is_file():
        raise FileNotFoundError(f"Не найдены веса {path}. Сначала запустите обучение")
    p = torch.load(path, map_location="cpu", weights_only=True)
    # Для предсказания можно использовать файлы .pt исходной версии.
    # Обучение и оценка выборки требуют новый формат с двумя списками данных.
    legacy = p.get("format") == 1 and dataset_id is None
    if legacy:
        p["config"] = asdict(Config.previous_version())
        p["image_id"] = p["dataset_id"]
    if ((not legacy and p.get("format") != FORMAT) or p["network"] != name
            or (dataset_id is not None and p["dataset_id"] != dataset_id)):
        raise ValueError(f"{path}: несовместимые веса или другое разбиение. Проверьте work")
    if not p["finished"]:
        raise ValueError(f"{path}: обучение прервано. Повторите обучение")
    return p


def save_checkpoint(path, payload):
    temp = path.with_suffix(".tmp")
    torch.save(payload, temp)
    os.replace(temp, path)


def cpu_weights(model):
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}


def run_options(p, classifier):
    names = ["cls_epochs", "cls_batch", "patience", "no_amp"]
    if not classifier:
        names += ["shared_epochs", "epochs", "batch", "no_prior"]
    return {k: getattr(p, k) for k in names}


def fit(model, p, config, spec, name, rows, epochs, lr):
    classification, shared = name == "classifier", name == "shared"
    batch = p.cls_batch if classification else p.batch
    tr = [r for r in rows if r["split"] == "train"]
    va = [r for r in rows if r["split"] == "val"]
    train_batches = loader(p, tr, batch, classification=classification, train=True,
                           balanced=shared)
    val_batches = loader(p, va, batch, classification=classification) if va else None
    model.to(p.device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=config.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, epochs, eta_min=lr * config.min_lr_fraction)
    amp = p.device == "cuda" and not p.no_amp
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    if classification:
        # Перемешиваем без возвращения. Каждое фото участвует в каждой эпохе.
        counts = torch.bincount(torch.tensor([r["label"] for r in tr])).float()
        weights = (counts.sum() / (len(counts) * counts)).to(p.device)
        def loss_fn(output, target):
            return F.cross_entropy(output, target, weight=weights)
    else:
        loss_fn = volume_loss
    metric = "macro_recall" if classification else "IoU"
    path = p.work / "models" / f"{name}.pt"
    best_score, best_loss, best_epoch, best = -1., float("inf"), 0, None
    log_path = p.work / "logs" / f"{name}.csv"
    with log_path.open("w", encoding="utf-8", newline="") as stream:
        log = csv.writer(stream)
        log.writerow(["epoch", "lr", "train_loss", f"val_{metric}", "threshold"])
        for epoch in range(1, epochs + 1):
            model.train()
            loss_sum = torch.zeros((), device=p.device)
            for x, target in train_batches:
                x, target = x.to(p.device), target.to(p.device)
                opt.zero_grad(set_to_none=True)
                with torch.autocast(device_type=p.device, enabled=amp):
                    loss = loss_fn(model(x), target)
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), config.gradient_clip)
                scaler.step(opt)
                scaler.update()
                loss_sum += loss.detach() * x.shape[0]
            train_loss = float(loss_sum) / len(tr)
            if not math.isfinite(train_loss):
                raise RuntimeError("Нечисловая функция потерь, попробуйте no_amp=True")
            if va and classification:
                score, threshold = validate_classifier(model, val_batches, p.device)
            elif va:
                score, threshold = validate_3d(model, val_batches, p.device, config.thresholds)
            else:
                # При обучении на всех фото нет независимой валидации.
                score, threshold = None, None if classification else config.thresholds[0]
            log.writerow([epoch, opt.param_groups[0]["lr"], train_loss, score, threshold])
            stream.flush()
            scheduler.step()
            improved = not va or (score, -train_loss) > (best_score, -best_loss)
            if improved:
                best_epoch, best_score, best_loss = epoch, score, train_loss
                best = dict(format=FORMAT, network=name, classes=spec["classes"], grid=spec["grid"],
                            dataset_id=spec["image_id"] if classification else spec["id"],
                            image_id=spec["image_id"], config=asdict(config),
                            params=run_options(p, classification), epoch=epoch,
                            training_count=len(tr), metric=metric if va else None,
                            score=score, threshold=threshold, state=cpu_weights(model), finished=False)
                if not shared and va:
                    save_checkpoint(path, best)
            msg = f"val_{metric}={score:.4f}" if va else "без валидации"
            print(f"{name:24} {epoch:3}/{epochs} loss={train_loss:.4f} {msg}"
                  + (" *" if va and improved else ""), flush=True)
            if va and p.patience and epoch - best_epoch >= p.patience:
                break
    if best is None:
        raise RuntimeError(f"{name}: не получены валидные веса")
    best["finished"] = True
    if not shared:
        save_checkpoint(path, best)
    return best


def train_all(p, spec, config):
    directory = p.work / "models"
    directory.mkdir(parents=True, exist_ok=True)
    (p.work / "logs").mkdir(exist_ok=True)
    classes = spec["classes"]
    names = ["classifier"] if p.action == "train_classifier" else ["classifier", *classes]
    done = set()
    for name in names:
        path = directory / f"{name}.pt"
        if path.exists():
            saved = torch.load(path, map_location="cpu", weights_only=True)
            cls = name == "classifier"
            dataset_id = spec["image_id"] if cls else spec["id"]
            if (saved.get("format") != FORMAT or saved["dataset_id"] != dataset_id
                    or saved["config"] != asdict(config) or saved["params"] != run_options(p, cls)
                    or saved["network"] != name or saved["classes"] != classes):
                raise ValueError(f"{path} относится к другому запуску. Задайте новый Parameters.work")
            if saved["finished"]:
                done.add(name)
    if done:
        print(f"Пропускаю завершённые сети: {len(done)} из {len(names)}")
    if "classifier" not in done:
        seed_all(p.seed)
        fit(Classifier(len(classes), config), p, config, spec, "classifier", spec["images"],
            p.cls_epochs, config.classifier_lr)
    if p.action == "train_classifier" or all(c in done for c in classes):
        print(f"Готово. Сетей: {len(names)}. Веса в {directory}")
        return
    clf = load_checkpoint(directory / "classifier.pt", "classifier", spec["image_id"])
    seed_all(p.seed + 100)
    base = PartUNet(p.grid, config)
    base.encoder.load_state_dict({k.removeprefix("encoder."): v for k, v in clf["state"].items()
                                  if k.startswith("encoder.")})
    if p.shared_epochs:
        start = fit(base, p, config, spec, "shared", spec["rows"], p.shared_epochs,
                    config.shared_lr)["state"]
    else:
        start = cpu_weights(base)
    del base
    for i, cls in enumerate(classes):
        if cls not in done:
            seed_all(p.seed + 101 + i)
            expert = PartUNet(p.grid, config)
            expert.load_state_dict(start)
            if not p.no_prior:
                mean = class_average(p.work, spec, i)
                expert.prior.copy_(torch.logit(mean, eps=config.prior_epsilon))
            rows = [r for r in spec["rows"] if r["label"] == i]
            fit(expert, p, config, spec, cls, rows, p.epochs, config.unet_lr)
            del expert
    print(f"Готово. Сетей: {len(names)}. Веса в {directory}")
