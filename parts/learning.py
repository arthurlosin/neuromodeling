"""Загрузка размеченных пар, функции потерь и метрики."""
import random
from collections import Counter

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler


def class_average(work, spec, label):
    """Доля заполнения каждого вокселя только на обучающей части класса."""
    mean = np.zeros((spec["grid"],) * 3, dtype=np.float32)
    n = 0
    for row in spec["rows"]:
        if row["label"] == label and row["split"] == "train":
            with np.load(work / row["cache"], allow_pickle=False) as cache:
                mean += cache["vox"]
            n += 1
    return torch.from_numpy(mean / n)[None, None]


def input_tensor(rgb, augment=False):
    x = torch.from_numpy(rgb).permute(2, 0, 1).float() / 127.5 - 1
    if augment:
        # Меняем освещение и положение в кадре. CAD остаётся в канонических осях.
        x = (x * random.uniform(0.9, 1.1) + random.uniform(-0.09, 0.09)).clamp(-1, 1)
        h, w = x.shape[-2:]
        pad = max(1, h // 32)
        y, z = random.randint(0, 2 * pad), random.randint(0, 2 * pad)
        x = F.pad(x, (pad,) * 4, mode="replicate")[:, y:y+h, z:z+w]
    return x.contiguous()


class Images(Dataset):
    """Читает только массив RGB и метку категории, без файлов 3D."""
    def __init__(self, work, rows, augment=False):
        self.work, self.rows, self.augment = work, rows, augment

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        row = self.rows[i]
        rgb = np.load(self.work / row["image_cache"], allow_pickle=False)
        return input_tensor(rgb, self.augment), row["label"]


class Pairs(Images):
    def __getitem__(self, i):
        x, _ = super().__getitem__(i)
        with np.load(self.work / self.rows[i]["cache"], allow_pickle=False) as d:
            return x, torch.from_numpy(d["vox"]).unsqueeze(0).float()


def loader(cfg, rows, batch, *, classification=False, train=False, balanced=False):
    ds = (Images if classification else Pairs)(cfg.work, rows, augment=train)
    sampler = None
    if train and balanced and not classification:
        counts = Counter(r["label"] for r in rows)
        weights = [1 / counts[r["label"]] for r in rows]
        sampler = WeightedRandomSampler(weights, len(rows), replacement=True)
    return DataLoader(ds, batch_size=batch, shuffle=train and sampler is None,
                      sampler=sampler, num_workers=cfg.workers,
                      persistent_workers=cfg.workers > 0, pin_memory=cfg.device == "cuda")


def volume_loss(logits, y):
    z = logits.float()
    bce = F.binary_cross_entropy_with_logits(z, y)
    p = z.sigmoid().flatten(1)
    y = y.flatten(1)
    dice = (2 * (p * y).sum(1) + 1) / (p.sum(1) + y.sum(1) + 1)
    return bce + 1 - dice.mean()


def iou(prob, target, threshold):
    pred = (prob > threshold).flatten(1)
    gt = target.bool().flatten(1)
    return (pred & gt).sum(1).float() / (pred | gt).sum(1).clamp_min(1)


@torch.inference_mode()
def validate_3d(model, batches, device, levels):
    model.eval()
    scores = torch.zeros(len(levels), device=device)
    for x, y in batches:
        p = model(x.to(device)).sigmoid()
        y = y.to(device)
        for i, level in enumerate(levels):
            scores[i] += iou(p, y, level).sum()
    index = int(scores.argmax())
    return float(scores[index]) / len(batches.dataset), levels[index]


@torch.inference_mode()
def validate_classifier(model, batches, device):
    model.eval()
    correct, total = Counter(), Counter()
    for x, y in batches:
        guesses = model(x.to(device)).argmax(1).cpu()
        correct.update(y[guesses == y].tolist())
        total.update(y.tolist())
    macro = np.mean([correct[k] / n for k, n in total.items()])
    return float(macro), None
