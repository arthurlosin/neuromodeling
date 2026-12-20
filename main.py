"""Отредактируйте Parameters и Config, затем выполните python main.py."""
import json
import sys
from dataclasses import replace
import torch
from parts.train import train_all
from parts.inference import classify, evaluate, predict

from config import Config
from parameters import Parameters
from parts import FORMAT


def main(params=None, config=None):
    p = Parameters() if params is None else replace(params)
    if p.action in ("prepare", "train", "train_classifier"):
        from parts.data import prepare
        spec = prepare(p, images_only=p.action == "train_classifier")
        if p.action == "prepare":
            return spec

    if p.device == "auto":
        p.device = "cuda" if torch.cuda.is_available() else "cpu"
    if p.device == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA недоступна. Проверьте PyTorch или задайте device='cpu'")
    if p.threads:
        torch.set_num_threads(p.threads)
    print(f"Устройство: {p.device}", flush=True)
    if p.action in ("train", "train_classifier"):
        return train_all(p, spec, Config() if config is None else replace(config))

    if p.action == "evaluate":
        spec = json.loads((p.work / "manifest.json").read_text(encoding="utf-8"))
        if spec["format"] != FORMAT:
            raise ValueError("Версия описания выборки не совпадает с программой")
        return evaluate(p, spec)
    if p.action == "classify":
        return classify(p)
    return predict(p)


if __name__ == "__main__":
    main()
